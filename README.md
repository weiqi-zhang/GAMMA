<div align="center">

# GAMMA: A Feed-Forward 4D Gaussian Reconstruction Model for Novel View Synthesis of Monocular Videos

### NeurIPS 2026

[Weiqi Zhang](https://weiqi-zhang.github.io/)<sup>1*</sup>, [Junsheng Zhou](https://junshengzhou.github.io/)<sup>1*</sup>, Xuancheng Zhang<sup>1,2</sup>, [Juntong Fang](https://github.com/HellexF)<sup>1</sup>, [Zequn Chen](https://github.com/Svithjod)<sup>2</sup>, Donglin Di<sup>2</sup>, [Yu-Shen Liu](https://yushen-liu.github.io/)<sup>1†</sup>

<sup>1</sup>School of Software, Tsinghua University &nbsp;&nbsp; <sup>2</sup>Li Auto

<sup>*</sup> Equal contribution &nbsp;&nbsp; <sup>†</sup> Corresponding author

[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://weiqi-zhang.github.io/GAMMA/)
![Weights: coming soon](https://img.shields.io/badge/Weights-Coming%20Soon-yellow)

</div>

<img src="assets/teaser.webp" width="100%" alt="GAMMA reconstructs 4D Gaussian Splatting from a monocular video. The 4D Gaussians render RGB, motion, normal and depth maps, frames from a fixed camera across time, and one timestep from several viewpoints.">

GAMMA is a feed-forward model that reconstructs **4D Gaussian Splatting (4DGS)** from a monocular video with known
cameras. It predicts the 4D Gaussians of a clip in a single forward pass, within seconds and without per-scene
optimization, and the result can be rendered in real time across timesteps and local viewpoints. See the
[project page](https://weiqi-zhang.github.io/GAMMA/) for more details.

This repository contains the inference code. The pretrained checkpoint is coming soon.

## Method

<img src="assets/method.webp" width="100%" alt="Overview of GAMMA: five input frames, each encoded by DINOv2 and a camera and timestep encoder, pass through aggregated attention blocks; a depth decoder and a Gaussian decoder then produce 4D Gaussians that render RGB, motion, normal and depth maps.">

At inference time:

1. Every frame is encoded by DINOv2. Its camera, given as the ray directions of the intrinsics and the pose relative
   to the first frame, is encoded and added to the image features, and the frame index enters through a sinusoidal
   positional encoding. A 24-layer transformer then alternates attention within each frame and across all frames.
2. A depth head predicts the depth of every pixel and a pose head the camera of every frame; the Gaussians are placed
   along the camera rays at the predicted depth. Separate heads predict the remaining parameters of every Gaussian:
   scale, rotation, opacity, color, timestep, lifespan and motion.
3. Each Gaussian is a 2D Gaussian surfel that moves and rotates over time and fades in and out around its timestep.
   The Gaussians are rasterized with the 2DGS rasterizer of [gsplat](https://github.com/nerfstudio-project/gsplat), at
   any time and from new viewpoints.

## Results

All results are produced by GAMMA from monocular videos, without per-scene optimization. More results, with videos,
are on the [project page](https://weiqi-zhang.github.io/GAMMA/#results).

### Novel views on DAVIS

None of the DAVIS videos is in the training set. In each row, the left video is GAMMA's rendered RGB, and the right
one renders the same reconstruction from a moving novel viewpoint.

<img src="assets/results/novel_views.webp" width="80%" alt="Four DAVIS videos (breakdance, car, toy train, ball), each shown as rendered RGB next to a rendering from a moving novel viewpoint">

### Bullet time

The input on the left is held at one moment, and GAMMA renders that moment from a moving camera on the right.

<img src="assets/results/bullet_time.webp" width="80%" alt="A person on a mat: the input frame held at one moment, and GAMMA rendering that moment from a moving camera">

### Depth and normals on DynamicReplica

From left to right: input, rendered RGB, normal and depth.

<img src="assets/results/geometry.webp" width="100%" alt="Two DynamicReplica scenes, a dog in an office and a man in a living room: input, rendered RGB, normal map and depth map">

## Installation

Requirements:

- Python 3.10 or newer, and a CUDA GPU.
- PyTorch built for your CUDA version. Tested with torch 2.13 + CUDA 13.0 on Python 3.12.
- The CUDA toolkit (`nvcc`) and `ninja` on `PATH`: gsplat compiles its CUDA kernels the first time it runs.

Use a dedicated virtual environment, and install PyTorch for your CUDA version first. Then:

```bash
git clone https://github.com/weiqi-zhang/GAMMA.git && cd GAMMA
pip install torch --index-url https://download.pytorch.org/whl/cu130   # pick the build for your CUDA
pip install -e .            # installs the `gamma4d` package and the `gamma-reconstruct` command
```

## Weights

**The pretrained GAMMA checkpoint is coming soon.**

Once released, put `gamma.safetensors` (2.8 GB) into `weights/` in the repository, where `gamma-reconstruct` looks for
it by default, or keep it elsewhere and pass it with `--weights` or the `GAMMA_WEIGHTS` environment variable.

## Usage

GAMMA takes video frames together with their camera intrinsics and poses.

**Frames with known cameras.** Describe them in a `scene_meta.json` file (format below) and run

```bash
gamma-reconstruct --scene path/to/scene_meta.json --output outputs --spiral
```

**An ordinary video.** Estimate the cameras with [Pi3](https://github.com/yyfz/Pi3) first. Pi3's package does not
declare all of its dependencies, so install `plyfile` and the torchvision build that matches your PyTorch with it:

```bash
pip install git+https://github.com/yyfz/Pi3.git plyfile
pip install torchvision --index-url https://download.pytorch.org/whl/cu130   # the build that matches your torch
python scripts/estimate_cameras_pi3.py --video my_video.mp4 --output scenes/my_video --stride 2
gamma-reconstruct --scene scenes/my_video --output outputs --spiral
```

The Pi3 script keeps every `--stride`-th frame, up to `--max_frames` (default 24), writes them to
`scenes/my_video/images/` and their cameras to `scenes/my_video/scene_meta.json`. It fits one focal length for the
whole video by default; use `--per_frame_focal` for videos that zoom.

`python -m gamma4d ...` is equivalent to `gamma-reconstruct`. Several scenes can be passed to one `--scene` call; the
model is loaded once.

### Input format

`scene_meta.json` lists the frames in temporal order:

```json
{
  "scene_name": "my_scene",
  "frames": [
    {
      "file_path": "images/00000.png",
      "fl_x": 576.0, "fl_y": 576.0, "cx": 511.5, "cy": 217.5,
      "transform_matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    }
  ]
}
```

- `file_path`: absolute, or relative to the folder of `scene_meta.json` (or to `--data_root`).
- `fl_x`, `fl_y`, `cx`, `cy`: pinhole intrinsics in pixels of that image.
- `transform_matrix`: the 4 x 4 camera-to-world matrix with OpenCV axes (x right, y down, z forward). Any world
  frame and scale work: GAMMA expresses its output in the frame of the first camera, at the normalized scale of the
  reconstruction (roughly unit scale), not at the scale of the input poses.

### Options

The table below lists the most useful options; run `gamma-reconstruct -h` for all of them.

| Option | Default | Meaning |
|---|---|---|
| `--start`, `--num_frames`, `--stride` | 0, 24, 1 | which frames to use. GAMMA was trained with up to 24 frames per clip. |
| `--size H W` | | network input size, both multiples of 14 |
| `--long_side` | 518 | without `--size`: long side of the input; the short side keeps the aspect ratio, rounded to a multiple of 14 (4:3 gives 392 x 518) |
| `--spiral_center`, `--spiral_frames` | middle frame, 60 | the frame to circle around and the number of spiral views |
| `--spiral_radii X Y Z` | 0.1 0.1 0.01 | spiral amplitudes in scene units; the reconstruction has roughly unit scale |
| `--fps` | 10 | frame rate of the output videos |
| `--save_gaussians`, `--save_frames` | off | also write `gaussians.pt`, and every video as PNG frames |
| `--amp` | bf16 | network precision (`bf16`, `fp16`, `fp32`) |
| `--device` | cuda | e.g. `cuda:1` |

### Outputs

`gamma-reconstruct` writes one folder per scene, `outputs/<scene_name>/`:

| File | Content |
|---|---|
| `input.mp4` | the input frames at the network resolution |
| `render_rgb.mp4`, `render_depth.mp4`, `render_normal.mp4` | the 4D Gaussians rendered at the input viewpoints and times |
| `render_motion.mp4` | Gaussians whose speed exceeds a threshold, rendered at the input viewpoints |
| `spiral_rgb.mp4`, `spiral_depth.mp4`, `spiral_normal.mp4` | with `--spiral`: a spiral around one frame with time frozen |
| `bullet_time_rgb.mp4` | with `--spiral`: the input-view rendering with the spiral inserted at that frame |
| `cameras.json` | the camera of every frame as predicted by the network (camera-to-world, OpenCV axes, in the frame of the first camera, at the scale of the reconstruction), with the intrinsics at the network resolution and the time `t` of the frame |
| `summary.json` | frames used, resolution, number of Gaussians, input-view PSNR, runtime, GPU memory |
| `gaussians.pt` | with `--save_gaussians`: all 4D Gaussian parameters (below) |
| `frames/<video>/*.png` | with `--save_frames`: every video as lossless frames |

`gaussians.pt` holds `{"gaussians": {...}, "cameras": {...}}`. Every Gaussian tensor has the shape
`[1, T, Hg, Wg, C]`, one set of Gaussians per input frame. GAMMA keeps one Gaussian for every 2 x 2 pixels (49 per
14 x 14 patch), stored as `Hg = 49 * H / 14` rows and `Wg = W / 14` columns for an `H x W` input, so a frame has
`H * W / 4` Gaussians.

| Key | C | Meaning |
|---|---|---|
| `xyz` | 3 | position at the Gaussian's own time `t` (frame of the first camera) |
| `t` | 1 | time of the Gaussian; frame `i` of the clip is at `i / 24` |
| `cov_t` | 1 | temporal variance: opacity at time `s` is `opacity * exp(-(s - t)^2 / (2 cov_t))` |
| `ms3` | 12 | velocity polynomial: the position at time `s` is `xyz + sum_k ms3[3k:3k+3] * (s - t)^(k+1)`, k = 0..3 |
| `omega` | 6 | angular-velocity polynomial (axis-angle), same form with k = 0..1, composed with `rotation` |
| `rotation` | 4 | orientation quaternion (w, x, y, z) at time `t` |
| `scaling` | 3 | surfel scales (2DGS rasterization uses the first two) |
| `opacity` | 1 | peak opacity |
| `feature` | 4 | the first three channels are the RGB color in [0, 1] |
| `dxyzt` | 4 | position / time offsets predicted by the network (already included in `xyz` and `t`) |

`gamma4d/_vendor/mapanything/renders/tlod_renderer.py` (`fourdgs_rasterizer`) is the reference implementation of
this motion model.

## Python API

```python
from gamma4d.model import load_model
from gamma4d.pipeline import reconstruct
from gamma4d.rendering import make_renderer, render, spiral_cameras, to_uint8_frames, write_video
from gamma4d.scene import load_frames, load_scene, make_views

model = load_model("weights/gamma.safetensors", device="cuda")
scene = load_scene("scenes/my_video", num_frames=24)
frames, cameras = load_frames(scene)                     # resized to the network input size
rec = reconstruct(model, make_views(frames, cameras, "cuda"), cameras)
renderer = make_renderer(rec.height, rec.width)

# The input viewpoints at their own times: rgb in [0, 1], depth and normal, shaped [T, C, H, W]
out = render(renderer, rec.gaussians, rec.height, rec.width, rec.cameras, rec.timestamps, "cuda")

# Bullet time: a spiral around the middle frame, with time frozen at that frame
center = len(rec.cameras) // 2
spiral = spiral_cameras(rec.cameras, center, num_views=60)
out = render(renderer, rec.gaussians, rec.height, rec.width, spiral, [rec.timestamps[center]] * len(spiral), "cuda")
write_video("bullet_time.mp4", to_uint8_frames(out)["rgb"], fps=10)
```

See `gamma4d/cli.py` for the complete flow, including saving the outputs.

## Code layout

| Path | Content |
|---|---|
| `gamma4d/cli.py` | the `gamma-reconstruct` command |
| `gamma4d/scene.py` | reading `scene_meta.json`, resizing frames, network inputs |
| `gamma4d/pipeline.py` | running the network: 4D Gaussians and predicted cameras |
| `gamma4d/rendering.py` | rendering along camera paths, spiral path, videos |
| `gamma4d/model.py` | building the network from `gamma4d/configs/gamma.yaml` and loading the weights |
| `gamma4d/_vendor/mapanything/models/mapanything_gs/model.py` | the GAMMA network: MapAnything backbone with the 4D Gaussian heads |
| `gamma4d/_vendor/mapanything/renders/tlod_renderer.py` | the 4D motion model and 2D Gaussian rasterization (gsplat) |
| `scripts/estimate_cameras_pi3.py` | cameras for an ordinary video with Pi3 |

## Resource usage

- **GPU memory:** about 9 GB for a 24-frame clip at 224 x 518, and about 13 GB at 392 x 518.
- **First run:** gsplat compiles its CUDA kernels, which takes about a minute; the result is cached under
  `TORCH_EXTENSIONS_DIR`.

## Citation

If you find GAMMA useful in your research, please cite:

```bibtex
@inproceedings{zhang2026gamma,
  title={{GAMMA}: A Feed-Forward {4D} Gaussian Reconstruction Model for Novel View Synthesis of Monocular Videos},
  author={Zhang, Weiqi and Zhou, Junsheng and Zhang, Xuancheng and Fang, Juntong and Chen, Zequn and Di, Donglin and Liu, Yu-Shen},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2026}
}
```

## Acknowledgements

GAMMA builds on [MapAnything](https://github.com/facebookresearch/map-anything),
[UniCeption](https://github.com/castacks/UniCeption), [DINOv2](https://github.com/facebookresearch/dinov2),
[VGGT](https://github.com/facebookresearch/vggt), [4DGT](https://github.com/facebookresearch/4DGT),
[FreeTimeGS](https://zju3dv.github.io/freetimegs/),
[2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting) and
[gsplat](https://github.com/nerfstudio-project/gsplat). Camera estimation for ordinary videos uses
[Pi3](https://github.com/yyfz/Pi3). We thank their authors for their excellent work.

## License

The GAMMA code is released under the [MIT License](LICENSE). Code adapted from third-party projects keeps its
original license, listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). In particular, the Gaussian decoding
and the renderer adapted from 4DGT are licensed for **non-commercial use only** (CC BY-NC 4.0), so the package as a
whole cannot be used commercially. The Pi3 weights used by `scripts/estimate_cameras_pi3.py` are not included and
come with their own license (CC BY-NC 4.0).
