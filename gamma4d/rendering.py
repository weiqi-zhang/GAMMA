"""Render GAMMA 4D Gaussians along camera paths, and write the frames / videos."""

import logging
import os
from typing import Dict, List, Sequence

import imageio
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from scipy import interpolate

from gamma4d._vendor.mapanything.renders.tlod_renderer import TLODRenderer
from gamma4d._vendor.mapanything.utils.geometry import quaternion_to_rotation_matrix
from gamma4d.scene import Camera

logger = logging.getLogger(__name__)


def make_renderer(height: int, width: int) -> TLODRenderer:
    """2DGS rasterizer (gsplat) with the 4D motion model; thresholds as in training and evaluation."""
    return TLODRenderer(height=height, width=width, use_2dgs=True, marginal_th=0.05, vis_flow=False,
                        vis_motion=True, motion_mask_th=0.25, opacity_th=0.0001)


@torch.no_grad()
def render(renderer: TLODRenderer, gaussians: Dict[str, torch.Tensor], height: int, width: int,
           cameras: Sequence[Camera], timestamps: Sequence[float], device) -> Dict[str, torch.Tensor]:
    """Render one image per (camera, timestamp). Returns CPU tensors shaped [N, C, H, W]:
    rgb (in [0, 1]), alpha, depth, median_depth, normal / surf_normal (camera frame, unit length),
    motion_mask (in [-1, 1]: Gaussians whose velocity exceeds the motion threshold)."""
    n = len(cameras)
    if n == 0:
        return {}
    rot, trans, intr = [], [], []
    for cam in cameras:
        quat = torch.from_numpy(cam.quat).float().to(device).unsqueeze(0)
        trans.append(torch.from_numpy(cam.trans).float().to(device).unsqueeze(0))
        rot.append(quaternion_to_rotation_matrix(quat))
        fx, fy, cx, cy = cam.intrinsics
        K = torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0)
        K[0, 0, 0], K[0, 1, 1], K[0, 0, 2], K[0, 1, 2] = float(fx), float(fy), float(cx), float(cy)
        intr.append(K)
    rot, trans, intr = torch.stack(rot, dim=1), torch.stack(trans, dim=1), torch.stack(intr, dim=1)
    c2w = torch.eye(4, device=device).unsqueeze(0).unsqueeze(0).repeat(1, n, 1, 1)
    c2w[:, :, :3, :3] = rot
    c2w[:, :, :3, 3] = trans

    # cameras packed as [1, N, 16 + 4] (c2w, fx, fy, cx, cy), as in the training/evaluation code
    params = torch.stack([intr[:, :, 0, 0], intr[:, :, 1, 1], intr[:, :, 0, 2], intr[:, :, 1, 2]], dim=-1)
    packed = torch.cat([c2w.reshape(1, n, 16), params], dim=-1)
    exts = packed[..., :16].clone().reshape(1, n, 4, 4)
    ixts = torch.zeros(1, n, 3, 3)
    ixts[..., 0, 0], ixts[..., 1, 1] = packed[..., 16], packed[..., 17]
    ixts[..., 0, 2], ixts[..., 1, 2] = packed[..., 18], packed[..., 19]
    ixts[..., 2, 2] = 1

    ts = torch.as_tensor(np.asarray(timestamps, dtype=np.float32), dtype=torch.float32, device=device).flatten()
    if ts.shape[0] != n:
        raise ValueError(f"{ts.shape[0]} timestamps for {n} cameras")
    ts = ts.view(1, n)[..., None]

    torch.cuda.synchronize()
    with torch.amp.autocast("cuda", dtype=torch.float32, enabled=True):
        out = renderer(gaussians, ts.to(device), ixts.to(device), exts.to(device), skip_render=False,
                       render_mode="RGB+ED", monochrome=None, ratios=None, height=height, width=width)
    torch.cuda.synchronize()

    result = {
        "rgb": ((out["rgb"][0] + 1) / 2.0).cpu(),
        "alpha": out["mask"][0].cpu(),
        "depth": out["depth"][0].cpu(),
        "median_depth": out["median_depth"][0].cpu(),
        # normalized one view at a time, exactly like the evaluation code
        "normal": torch.cat([F.normalize(out["normal"][:, i].to(device), dim=1).cpu() for i in range(n)]),
        "surf_normal": torch.cat([F.normalize(out["surf_normal"][:, i].to(device), dim=1).cpu() for i in range(n)]),
    }
    if "motion_mask" in out:
        result["motion_mask"] = out["motion_mask"][0].cpu()
    return result


def spiral_cameras(cameras: Sequence[Camera], center: int, num_views: int = 60,
                   radii: Sequence[float] = (0.1, 0.1, 0.01), n_rots: int = 2, zrate: float = 0.5) -> List[Camera]:
    """Forward-facing spiral around camera ``center`` (adapted from RegNeRF / TensoRF ``generate_spiral_path``).

    ``radii`` are the x / y / z amplitudes in the scene units of the predicted cameras. The camera looks at a
    point on the optical axis of the center camera; intrinsics are interpolated linearly over the input cameras.
    """
    c2ws = np.array([c.c2w for c in cameras], dtype=np.float32)[..., :3, :4]
    c2w_avg = c2ws[center]
    v_up = -_normalize(c2ws[:, :3, 1].sum(0))
    dist_to_origin = np.linalg.norm(c2w_avg[..., 3])
    focal = max(dist_to_origin * 0.5, 1.0) if dist_to_origin > 0 else 1.0
    focal = max(0.5, 0.0 + focal)
    amp = np.concatenate([np.asarray(radii), [1.0]])

    poses = []
    for theta in np.linspace(0.0, 2.0 * np.pi * n_rots, num_views, endpoint=False):
        t = amp * [np.cos(theta), np.sin(theta), np.sin(theta * zrate), 1.0] + np.concatenate([(0.0, 0.0, 0.0), [0.0]])
        position = (c2w_avg @ t).astype(c2ws.dtype)
        lookat = c2w_avg @ np.array([0, 0, focal, 1.0], dtype=c2ws.dtype)
        v_front = -_normalize(position - lookat)
        v_right = _normalize(np.cross(v_front, v_up))
        v_down = np.cross(v_front, v_right)
        poses.append(np.stack([v_right, v_down, v_front, position], axis=-1))
    poses = np.stack(poses, axis=0)
    poses = np.concatenate([poses, np.broadcast_to(np.array([0, 0, 0, 1], dtype=np.float32).reshape(1, 1, 4),
                                                   (poses.shape[0], 1, 4))], axis=1)

    intrinsics = np.array([c.intrinsics for c in cameras], dtype=np.float32)
    if len(intrinsics) > 1:
        f = interpolate.interp1d(np.linspace(0, 1, len(intrinsics), dtype=np.float32), intrinsics, axis=-2,
                                 kind="linear")
        intrinsics = f(np.linspace(0, 1, num_views, dtype=intrinsics.dtype))
    else:
        intrinsics = np.broadcast_to(intrinsics[:1], (num_views, 4))
    return [Camera.from_c2w(c2w, k) for c2w, k in zip(poses.astype(np.float32), intrinsics.astype(np.float32))]


def _normalize(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-13)


# ----------------------------------------------------------------------------------------- visualization

def to_uint8_frames(out: Dict[str, torch.Tensor]) -> Dict[str, List[np.ndarray]]:
    """Visualize rendered buffers as uint8 RGB frames: rgb, depth (turbo, 1st-99th percentile of the whole
    sequence), normal (camera frame, mapped from [-1, 1]), motion (gray)."""
    n = out["rgb"].shape[0]
    frames = {"rgb": [], "depth": [], "normal": [], "motion": []}
    depths = [out["depth"][i].numpy().squeeze() for i in range(n)]
    values = np.concatenate([d.flatten() for d in depths])
    lo, hi = float(np.percentile(values, 1)), float(np.percentile(values, 99))
    cmap = matplotlib.colormaps["turbo"]
    for i in range(n):
        rgb = np.transpose(out["rgb"][i].numpy(), (1, 2, 0))
        frames["rgb"].append(np.clip(rgb * 255.0, 0, 255).astype(np.uint8))
        d = np.clip((depths[i] - lo) / (hi - lo), 0.0, 1.0) if hi - lo > 1e-12 else np.zeros_like(depths[i])
        frames["depth"].append((cmap(d)[..., :3] * 255.0).astype(np.uint8))
        normal = (np.transpose(out["normal"][i].numpy(), (1, 2, 0)) + 1) / 2.0
        frames["normal"].append((np.clip(normal, 0.0, 1.0) * 255.0).astype(np.uint8))
        if "motion_mask" in out:
            m = np.clip((np.transpose(out["motion_mask"][i].numpy(), (1, 2, 0)) + 1) / 2.0, 0.0, 1.0)[..., 0]
            frames["motion"].append((m * 255.0).astype(np.uint8))
    if not frames["motion"]:
        del frames["motion"]
    return frames


def write_video(path: str, frames: List[np.ndarray], fps: int = 10) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    imageio.mimsave(path, frames, format="FFMPEG", fps=fps, codec="libx264", quality=8,
                    pixelformat="yuv420p", macro_block_size=1)


def write_frames(folder: str, frames: List[np.ndarray], start: int = 0) -> None:
    os.makedirs(folder, exist_ok=True)
    for i, f in enumerate(frames):
        imageio.imwrite(os.path.join(folder, f"{start + i:05d}.png"), f)


def insert_sequence(original: List[np.ndarray], inserted: List[np.ndarray], at: int) -> List[np.ndarray]:
    """Original frames [0, at), then ``inserted`` (e.g. a spiral at frozen time ``at``), then (at, end]."""
    at = int(np.clip(at, 0, len(original) - 1))
    return list(original[:at]) + list(inserted) + list(original[at + 1:])


def psnr(rendered_rgb: torch.Tensor, frames: List[np.ndarray]) -> List[float]:
    """Per-frame PSNR (dB) of the rendered input viewpoints against the input frames (both in [0, 1])."""
    out = []
    for i, frame in enumerate(frames):
        pred = rendered_rgb[i].permute(1, 2, 0).clamp(0, 1).numpy()
        mse = float(((pred - frame.astype(np.float32) / 255.0) ** 2).mean())
        out.append(10 * np.log10(1.0 / max(mse, 1e-12)))
    return out
