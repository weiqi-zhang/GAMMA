"""Command line: reconstruct 4D Gaussians from posed video frames and render them.

    gamma-reconstruct --scene path/to/scene_meta.json --output outputs/ [--spiral] [--save_gaussians]

See README.md for the input format and the outputs.
"""

import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch

from gamma4d.model import DEFAULT_WEIGHTS, load_model
from gamma4d.pipeline import reconstruct
from gamma4d.rendering import (insert_sequence, make_renderer, psnr, render, spiral_cameras, to_uint8_frames,
                               write_frames, write_video)
from gamma4d.scene import PATCH_SIZE, load_frames, load_scene, make_views

logger = logging.getLogger("gamma4d")


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="gamma-reconstruct", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", nargs="+", required=True,
                   help="scene_meta.json file(s), or folder(s) containing one (see README for the format)")
    p.add_argument("--output", default="outputs", help="output folder; one subfolder per scene")
    p.add_argument("--weights", default=os.environ.get("GAMMA_WEIGHTS", DEFAULT_WEIGHTS),
                   help="gamma.safetensors (default: $GAMMA_WEIGHTS or weights/gamma.safetensors)")
    p.add_argument("--data_root", default=None, help="folder that relative image paths refer to "
                                                     "(default: the folder of the scene file)")
    g = p.add_argument_group("frames")
    g.add_argument("--start", type=int, default=0, help="first frame index")
    g.add_argument("--num_frames", type=int, default=24, help="number of frames (the model is trained with 24)")
    g.add_argument("--stride", type=int, default=1, help="use every stride-th frame")
    g.add_argument("--size", type=int, nargs=2, metavar=("H", "W"), default=None,
                   help=f"network input size, multiples of {PATCH_SIZE} (default: long side --long_side, "
                        "aspect ratio kept)")
    g.add_argument("--long_side", type=int, default=518, help="long side of the default input size")
    g = p.add_argument_group("rendering")
    g.add_argument("--spiral", action="store_true",
                   help="also render a spiral around one frame with time frozen (bullet time)")
    g.add_argument("--spiral_frames", type=int, default=60)
    g.add_argument("--spiral_center", type=int, default=None, help="frame index (within the clip) to circle "
                                                                   "around; default: the middle frame")
    g.add_argument("--spiral_radii", type=float, nargs=3, default=(0.1, 0.1, 0.01), metavar=("X", "Y", "Z"),
                   help="spiral amplitudes in scene units (the reconstruction is normalized to about unit scale)")
    g.add_argument("--spiral_rots", type=int, default=2)
    g.add_argument("--spiral_zrate", type=float, default=0.5)
    g.add_argument("--fps", type=int, default=10, help="frame rate of the output videos")
    g = p.add_argument_group("outputs")
    g.add_argument("--save_gaussians", action="store_true", help="write gaussians.pt (all 4D Gaussian parameters)")
    g.add_argument("--save_frames", action="store_true", help="also write every video as PNG frames")
    g.add_argument("--no_normals", action="store_true", help="do not write the normal-map videos")
    g = p.add_argument_group("runtime")
    g.add_argument("--device", default="cuda")
    g.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "fp32"], help="network precision")
    g.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


def run_scene(model, scene_path, args, device):
    scene = load_scene(scene_path, data_root=args.data_root, start=args.start, num_frames=args.num_frames,
                       stride=args.stride)
    out_dir = Path(args.output) / scene.name
    out_dir.mkdir(parents=True, exist_ok=True)
    if len(scene.frame_ids) > 24:
        logger.warning(f"{len(scene.frame_ids)} frames: GAMMA was trained with up to 24 frames per clip.")
    frames, cameras = load_frames(scene, size=tuple(args.size) if args.size else None, long_side=args.long_side)
    height, width = frames[0].shape[:2]
    logger.info(f"[{scene.name}] {len(frames)} frames {scene.frame_ids[0]}..{scene.frame_ids[-1]} "
                f"(stride {args.stride}) at {height}x{width}")

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    views = make_views(frames, cameras, device)
    rec = reconstruct(model, views, cameras, amp=args.amp)
    torch.cuda.synchronize()
    t_model = time.time() - t0
    del views

    renderer = make_renderer(height, width)
    out = render(renderer, rec.gaussians, height, width, rec.cameras, rec.timestamps, device)
    scores = psnr(out["rgb"], frames)
    vis = to_uint8_frames(out)
    videos = {"input": list(frames), "render_rgb": vis["rgb"], "render_depth": vis["depth"]}
    if not args.no_normals:
        videos["render_normal"] = vis["normal"]
    if "motion" in vis:
        videos["render_motion"] = vis["motion"]

    if args.spiral:
        center = len(frames) // 2 if args.spiral_center is None else args.spiral_center
        if not 0 <= center < len(frames):
            raise ValueError(f"--spiral_center {center} is outside the clip (0..{len(frames) - 1})")
        spiral = spiral_cameras(rec.cameras, center, args.spiral_frames, args.spiral_radii, args.spiral_rots,
                                args.spiral_zrate)
        frozen = np.full(len(spiral), float(rec.timestamps[center]), dtype=np.float32)
        svis = to_uint8_frames(render(renderer, rec.gaussians, height, width, spiral, frozen, device))
        videos["spiral_rgb"], videos["spiral_depth"] = svis["rgb"], svis["depth"]
        if not args.no_normals:
            videos["spiral_normal"] = svis["normal"]
        videos["bullet_time_rgb"] = insert_sequence(vis["rgb"], svis["rgb"], center)

    for name, seq in videos.items():
        write_video(str(out_dir / f"{name}.mp4"), seq, fps=args.fps)
        if args.save_frames:
            write_frames(str(out_dir / "frames" / name), seq)

    cams_json = {
        "scene_name": scene.name, "camera_convention": "opencv", "coordinate_frame": "first camera",
        "image_size": [height, width],  # the intrinsics below are for this (network input) size
        "time": "t = index of the frame in the clip / 24",
        "frames": [{"frame_id": fid, "file_path": str(path), "t": float(t), "w": width, "h": height,
                    **cam.to_json()}
                   for fid, path, t, cam in zip(scene.frame_ids, scene.image_paths, rec.timestamps, rec.cameras)],
    }
    (out_dir / "cameras.json").write_text(json.dumps(cams_json, indent=1))
    n_gauss = int(np.prod(rec.gaussians["xyz"].shape[:-1]))
    summary = {
        "scene": str(scene_path), "frames": scene.frame_ids, "size": [height, width], "num_gaussians": n_gauss,
        "input_view_psnr": float(np.mean(scores)), "input_view_psnr_per_frame": [round(s, 3) for s in scores],
        "model_seconds": round(t_model, 3),
        "peak_gpu_memory_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    if args.save_gaussians:
        torch.save({"gaussians": {k: v.detach().cpu() for k, v in rec.gaussians.items()},
                    "cameras": cams_json, "note": "see README.md, 'Outputs'"}, out_dir / "gaussians.pt")
    logger.info(f"[{scene.name}] {n_gauss:,} Gaussians, input-view PSNR {np.mean(scores):.2f} dB, "
                f"network {t_model:.1f}s -> {out_dir}")
    return summary


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
    if not torch.cuda.is_available():
        raise SystemExit("GAMMA needs a CUDA GPU (gsplat rasterization).")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise SystemExit("--device must be a CUDA device, e.g. cuda or cuda:1")
    if device.index is not None:
        torch.cuda.set_device(device)
    if args.size and (args.size[0] % PATCH_SIZE or args.size[1] % PATCH_SIZE):
        raise SystemExit(f"--size {args.size[0]} {args.size[1]}: both must be multiples of {PATCH_SIZE}")

    model = load_model(args.weights, device=device, verbose=args.verbose)
    for scene_path in args.scene:
        run_scene(model, scene_path, args, device)


if __name__ == "__main__":
    main()
