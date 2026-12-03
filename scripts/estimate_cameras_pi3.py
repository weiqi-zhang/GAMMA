"""Estimate camera intrinsics and poses for an ordinary video with Pi3, and write a GAMMA scene.

GAMMA takes posed frames as input. For a video without camera calibration, this script runs Pi3
(https://github.com/yyfz/Pi3, BSD-3-Clause) on the frames and writes

    <output>/images/00000.png ...    the selected frames at their original resolution
    <output>/scene_meta.json         per-frame pinhole intrinsics and camera-to-world poses (OpenCV axes)

which ``gamma-reconstruct --scene <output>`` reads directly.

    pip install git+https://github.com/yyfz/Pi3.git plyfile   # plus the torchvision build that matches your torch
    python scripts/estimate_cameras_pi3.py --video input.mp4 --output scenes/my_video --stride 2

Intrinsics: Pi3 predicts per-pixel camera-space points. Assuming a centered principal point, the focal lengths
of each frame are fitted to those points by least squares over confident pixels; by default one focal length
(the median over the frames) is shared by the whole video. Poses are expressed relative to the first frame.
"""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch

IMAGE_EXTS = (".png", ".jpg", ".jpeg")


def read_frames(args):
    """Selected frames as RGB uint8 arrays."""
    frames = []
    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise SystemExit(f"Cannot open video: {args.video}")
        idx = 0
        while len(frames) < args.max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if idx >= args.start and (idx - args.start) % args.stride == 0:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            idx += 1
        cap.release()
    else:
        names = sorted(n for n in os.listdir(args.images) if n.lower().endswith(IMAGE_EXTS))
        for n in names[args.start::args.stride][: args.max_frames]:
            img = cv2.imread(os.path.join(args.images, n))
            if img is None:
                raise SystemExit(f"Cannot read image: {n}")
            frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if len(frames) < 2:
        raise SystemExit("Need at least 2 frames.")
    sizes = {f.shape[:2] for f in frames}
    if len(sizes) > 1:
        raise SystemExit(f"All frames must have the same size, got {sorted(sizes)}")
    return frames


def load_pi3(ckpt, device):
    try:
        from pi3.models.pi3 import Pi3
    except ImportError:
        raise SystemExit("Pi3 is not installed: pip install git+https://github.com/yyfz/Pi3.git plyfile "
                         "(and torchvision, see README.md)") from None
    if ckpt.endswith(".safetensors"):
        from safetensors.torch import load_file
        model = Pi3()
        model.load_state_dict(load_file(ckpt))
    else:
        model = Pi3.from_pretrained(ckpt)  # Hugging Face repo id or a local folder
    return model.to(device).eval()


def fit_focals(local_points, mask):
    """Per-frame fx, fy (Pi3 image pixels) with the principal point at the image center.

    Pixel (u, v) at integer coordinates sees the camera-space point (X, Y, Z): u - cx = fx * X / Z.
    """
    n, h, w, _ = local_points.shape
    v, u = torch.meshgrid(torch.arange(h, dtype=torch.float64), torch.arange(w, dtype=torch.float64), indexing="ij")
    u, v = u - (w - 1) / 2.0, v - (h - 1) / 2.0
    pts = local_points.double().cpu()
    z = pts[..., 2].clamp(min=1e-6)
    x, y = pts[..., 0] / z, pts[..., 1] / z
    m = mask.double().cpu()
    fx = (m * x * u).sum(dim=(1, 2)) / (m * x * x).sum(dim=(1, 2)).clamp(min=1e-12)
    fy = (m * y * v).sum(dim=(1, 2)) / (m * y * y).sum(dim=(1, 2)).clamp(min=1e-12)
    return fx.numpy(), fy.numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="input video file")
    src.add_argument("--images", help="folder of frames (sorted by file name)")
    ap.add_argument("--output", required=True, help="scene folder to write")
    ap.add_argument("--start", type=int, default=0, help="first frame")
    ap.add_argument("--stride", type=int, default=1, help="keep every stride-th frame")
    ap.add_argument("--max_frames", type=int, default=24,
                    help="maximum number of frames to keep (GAMMA uses 24-frame clips)")
    ap.add_argument("--ckpt", default="yyfz233/Pi3",
                    help="Pi3 weights: Hugging Face repo id, local folder, or model.safetensors path")
    ap.add_argument("--pixel_limit", type=int, default=255000, help="Pi3 input resolution (pixels per frame)")
    ap.add_argument("--conf_threshold", type=float, default=0.1, help="Pi3 confidence used for the focal fit")
    ap.add_argument("--per_frame_focal", action="store_true",
                    help="keep one focal length per frame (zooming videos); default: one shared focal length")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    frames = read_frames(args)
    h0, w0 = frames[0].shape[:2]
    out = Path(args.output)
    img_dir = out / "images"
    # Pi3 reads every image in img_dir, so it must hold exactly the frames written below
    names = [f"{i:05d}.png" for i in range(len(frames))]
    if args.images and Path(args.images).resolve() == img_dir.resolve():
        raise SystemExit("--output must not contain the --images folder: its frames would be overwritten")
    if img_dir.is_dir():
        other = sorted(n.name for n in img_dir.iterdir() if n.suffix.lower() in IMAGE_EXTS and n.name not in names)
        if other:
            raise SystemExit(f"{img_dir} already holds other images ({other[0]}, ...), which Pi3 would also read. "
                             "Use a new --output folder or empty this one.")
    img_dir.mkdir(parents=True, exist_ok=True)
    for name, f in zip(names, frames):
        cv2.imwrite(str(img_dir / name), cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    print(f"{len(frames)} frames ({w0}x{h0}) written to {img_dir}")

    device = torch.device(args.device)
    model = load_pi3(args.ckpt, device)
    # Pi3 input: the frames resized to about `pixel_limit` pixels, sides multiples of 14 (as in Pi3's loader)
    try:
        from pi3.utils.basic import load_images_as_tensor
    except ImportError as e:  # Pi3's package does not declare torchvision and plyfile
        raise SystemExit(f"Pi3 needs {e.name}: pip install plyfile, and the torchvision build that matches your "
                         "torch (see README.md)") from None

    imgs = load_images_as_tensor(str(img_dir), interval=1, PIXEL_LIMIT=args.pixel_limit).to(device)
    if imgs.shape[0] != len(frames):
        raise SystemExit(f"Pi3 read {imgs.shape[0]} images from {img_dir}, expected {len(frames)}")
    _, _, hp, wp = imgs.shape
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
        res = model(imgs[None])
    local_points = res["local_points"][0].float()  # (N, hp, wp, 3)
    mask = torch.sigmoid(res["conf"][0, ..., 0].float()) > args.conf_threshold
    if mask.float().mean() < 0.05:
        mask = torch.ones_like(mask)
    poses = res["camera_poses"][0].double().cpu().numpy()  # (N, 4, 4) camera-to-world, OpenCV axes

    fx, fy = fit_focals(local_points, mask)
    fx, fy = fx * w0 / wp, fy * h0 / hp  # to the original image resolution
    if not args.per_frame_focal:
        fx, fy = np.full_like(fx, np.median(fx)), np.full_like(fy, np.median(fy))
    cx, cy = (w0 - 1) / 2.0, (h0 - 1) / 2.0
    poses = np.linalg.inv(poses[0]) @ poses  # first camera = identity

    meta = {
        "scene_name": out.name, "dataset_name": "pi3", "camera_model": "PINHOLE", "camera_convention": "opencv",
        "frames": [{
            "frame_name": f"{i:05d}", "file_path": f"images/{i:05d}.png", "w": w0, "h": h0,
            "fl_x": float(fx[i]), "fl_y": float(fy[i]), "cx": cx, "cy": cy, "transform_matrix": poses[i].tolist(),
        } for i in range(len(frames))],
        "pi3": {"ckpt": args.ckpt, "input_size": [hp, wp], "conf_threshold": args.conf_threshold,
                "shared_focal": not args.per_frame_focal},
    }
    (out / "scene_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"focal length fx={np.median(fx):.1f} fy={np.median(fy):.1f} px ({w0}x{h0}); "
          f"scene written to {out / 'scene_meta.json'}")


if __name__ == "__main__":
    main()
