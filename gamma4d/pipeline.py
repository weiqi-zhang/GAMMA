"""GAMMA inference: posed video frames -> per-pixel 4D Gaussians and refined cameras, in one forward pass."""

import logging
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from gamma4d.scene import Camera

logger = logging.getLogger(__name__)

FRAME_RATE = 24.0  # Gaussian time unit: frame i of the clip is at time i / 24 (as in training)

AMP_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}


@dataclass
class Reconstruction:
    """Output of :func:`reconstruct`.

    gaussians: dict of tensors shaped [1, T, Hg, Wg, C] (one set per input frame, Hg x Wg pixels kept):
        xyz (3, world position at its own time ``t``), t (1), feature (4; first 3 = RGB in [0, 1]), opacity (1),
        scaling (3), rotation (4, quaternion w x y z), ms3 (3*4, velocity polynomial), omega (3*2, angular
        velocity polynomial), cov_t (1, temporal variance), dxyzt (4, offsets already applied to xyz and t).
    cameras: per-frame cameras predicted by the network (world = first camera), with the input intrinsics.
    timestamps: frame times (index / 24) used to render the input viewpoints.
    """

    gaussians: Dict[str, torch.Tensor]
    cameras: List[Camera]
    timestamps: np.ndarray
    height: int
    width: int


def resolve_amp_dtype(name: str):
    dtype = AMP_DTYPES[name]
    if dtype is torch.bfloat16 and not torch.cuda.is_bf16_supported():
        logger.warning("bf16 is not supported on this GPU, using fp16")
        dtype = torch.float16
    return dtype


@torch.no_grad()
def reconstruct(model, views: List[dict], input_cameras: List[Camera], amp: str = "bf16") -> Reconstruction:
    """Run GAMMA on the prepared views (see :func:`gamma4d.scene.make_views`).

    The Gaussians are placed with the cameras the network predicts (refining the input poses); they are
    expressed in the frame of the first camera. Rendering the input viewpoints uses these cameras together
    with the input intrinsics.
    """
    dtype = resolve_amp_dtype(amp)
    with torch.autocast("cuda", enabled=dtype is not None, dtype=dtype or torch.float32):
        preds, gaussians = model(views, use_gt_camera=False)
    _, _, height, width = views[0]["img"].shape

    cameras = []
    for pred, cam in zip(preds, input_cameras):
        quat = pred["cam_quats"].detach().cpu().numpy()[0]  # (x, y, z, w)
        trans = pred["cam_trans"].detach().cpu().numpy()[0]
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :3] = Rotation.from_quat(quat).as_matrix().astype(np.float32)
        c2w[:3, 3] = trans
        cameras.append(Camera(quat.astype(np.float32), trans.astype(np.float32), cam.intrinsics.copy(), c2w))
    timestamps = np.arange(len(views), dtype=np.float32) / FRAME_RATE
    return Reconstruction(gaussians, cameras, timestamps, int(height), int(width))
