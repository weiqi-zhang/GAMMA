"""Input scenes: video frames with per-frame pinhole intrinsics and camera-to-world poses.

A scene is a JSON file in the WAI / nerfstudio style (``scene_meta.json``) with a ``frames`` list. Each frame has

    file_path            image path, absolute or relative to the folder of the JSON file (or ``data_root``)
    fl_x, fl_y, cx, cy   pinhole intrinsics, in pixels of that image
    transform_matrix     4x4 camera-to-world matrix, OpenCV axes (x right, y down, z forward)

Frames are used in list order. ``scripts/estimate_cameras_pi3.py`` writes this file for an ordinary video.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from gamma4d._vendor.mapanything.utils.geometry import get_absolute_pointmaps_and_rays_info

logger = logging.getLogger(__name__)

PATCH_SIZE = 14  # DINOv2 patch size: the network input height and width must be multiples of it
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class Camera:
    """A pinhole camera. ``c2w`` is camera-to-world with OpenCV axes; ``quat`` is its rotation as (x, y, z, w)."""

    quat: np.ndarray  # (4,) float32
    trans: np.ndarray  # (3,) float32
    intrinsics: np.ndarray  # (4,) float32: fx, fy, cx, cy
    c2w: np.ndarray  # (4, 4) float32

    @classmethod
    def from_c2w(cls, c2w: np.ndarray, intrinsics: Sequence[float]) -> "Camera":
        c2w = np.asarray(c2w, dtype=np.float32)
        quat = Rotation.from_matrix(c2w[:3, :3]).as_quat()  # (x, y, z, w)
        return cls(quat.astype(np.float32), c2w[:3, 3].astype(np.float32),
                   np.asarray(intrinsics, dtype=np.float32), c2w)

    def to_json(self) -> dict:
        fx, fy, cx, cy = (float(v) for v in self.intrinsics)
        return {"fl_x": fx, "fl_y": fy, "cx": cx, "cy": cy, "transform_matrix": self.c2w.astype(float).tolist()}


@dataclass
class Scene:
    name: str
    image_paths: List[Path]
    cameras: List[Camera]
    frame_ids: List[int]  # indices into the scene's frame list


def load_scene(path, data_root=None, start: int = 0, num_frames: Optional[int] = 24, stride: int = 1) -> Scene:
    """Read ``num_frames`` frames (every ``stride``-th, from ``start``) of a scene JSON file."""
    path = Path(path)
    if path.is_dir():
        path = path / "scene_meta.json"
    if not path.is_file():
        raise FileNotFoundError(f"Scene file not found: {path}")
    meta = json.loads(path.read_text())
    frames = meta.get("frames")
    if not frames:
        raise ValueError(f"{path}: no 'frames' list")
    root = Path(data_root) if data_root is not None else path.parent

    if start < 0 or start >= len(frames):
        raise ValueError(f"--start {start} is outside the {len(frames)} frames of {path}")
    if stride < 1:
        raise ValueError("--stride must be >= 1")
    ids = list(range(start, len(frames), stride))
    if num_frames is not None:
        if num_frames < 2:
            raise ValueError("GAMMA needs at least 2 frames")
        ids = ids[:num_frames]
        if len(ids) < num_frames:
            logger.warning(f"Only {len(ids)} frames available from frame {start} with stride {stride}.")
    if len(ids) < 2:
        raise ValueError(f"GAMMA needs at least 2 frames; {path} has {len(ids)} from frame {start} with stride {stride}")

    image_paths, cameras = [], []
    for i in ids:
        f = frames[i]
        missing = [k for k in ("fl_x", "fl_y", "cx", "cy", "transform_matrix") if k not in f]
        img = f.get("file_path") or f.get("image")
        if missing or img is None:
            raise ValueError(f"{path}: frame {i} lacks {missing or ['file_path']}")
        img = Path(img)
        image_paths.append(img if img.is_absolute() else root / img)
        cameras.append(Camera.from_c2w(np.array(f["transform_matrix"], dtype=np.float32),
                                       [f["fl_x"], f["fl_y"], f["cx"], f["cy"]]))
    name = meta.get("scene_name") or path.parent.name
    return Scene(name=str(name), image_paths=image_paths, cameras=cameras, frame_ids=ids)


def network_size(height: int, width: int, long_side: int = 518) -> Tuple[int, int]:
    """Network input size for an image: long side ``long_side``, short side from the aspect ratio, both rounded
    to multiples of 14 (e.g. 4:3 -> 392 x 518, 16:9 -> 294 x 518, the training resolutions)."""
    if long_side % PATCH_SIZE:
        raise ValueError(f"long side must be a multiple of {PATCH_SIZE}")
    if width >= height:
        return max(PATCH_SIZE, round(long_side * height / width / PATCH_SIZE) * PATCH_SIZE), long_side
    return long_side, max(PATCH_SIZE, round(long_side * width / height / PATCH_SIZE) * PATCH_SIZE)


def load_frames(scene: Scene, size: Optional[Tuple[int, int]] = None, long_side: int = 518):
    """Load the scene's images (RGB uint8) resized to the network input size, with intrinsics rescaled to match.

    ``size`` = (height, width), both multiples of 14; by default it is derived from the first image with
    :func:`network_size`. Returns (frames, cameras) where cameras carry the rescaled intrinsics.
    """
    frames, cameras = [], []
    for img_path, cam in zip(scene.image_paths, scene.cameras):
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = img.shape[:2]
        if size is None:
            size = network_size(orig_h, orig_w, long_side)
        target_h, target_w = size
        if target_h % PATCH_SIZE or target_w % PATCH_SIZE:
            raise ValueError(f"size {target_h}x{target_w}: height and width must be multiples of {PATCH_SIZE}")
        img = cv2.resize(img, (target_w, target_h))
        scale_x, scale_y = target_w / orig_w, target_h / orig_h
        fx, fy, cx, cy = cam.intrinsics
        intrinsics = np.array([fx * scale_x, fy * scale_y, cx * scale_x, cy * scale_y], dtype=np.float32)
        frames.append(img)
        cameras.append(Camera(cam.quat, cam.trans, intrinsics, cam.c2w))
    return frames, cameras


def make_views(frames: List[np.ndarray], cameras: List[Camera], device) -> List[dict]:
    """Network inputs, one dict per frame: normalized image, ray directions from the intrinsics, input pose."""
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    views = []
    for frame, cam in zip(frames, cameras):
        h, w = frame.shape[:2]
        img = torch.from_numpy(frame).float().to(device)
        img = img.permute(2, 0, 1).unsqueeze(0) / 255.0
        img = (img - mean) / std

        fx, fy, cx, cy = cam.intrinsics
        K = np.eye(3, dtype=np.float32)
        K[0, 0], K[1, 1], K[0, 2], K[1, 2] = fx, fy, cx, cy
        # Ray directions in the camera frame (the depth map is a dummy: only the rays are used)
        ray_directions_cam = get_absolute_pointmaps_and_rays_info(
            depthmap=np.zeros((h, w), dtype=np.float32), camera_intrinsics=K, camera_pose=cam.c2w
        )[5]
        views.append({
            "img": img,
            "data_norm_type": ["dinov2"],
            "ray_directions_cam": torch.from_numpy(ray_directions_cam).float().to(device).unsqueeze(0),
            "camera_pose_quats": torch.from_numpy(cam.quat).float().to(device).unsqueeze(0),  # (x, y, z, w)
            "camera_pose_trans": torch.from_numpy(cam.trans).float().to(device).unsqueeze(0),
        })
    return views
