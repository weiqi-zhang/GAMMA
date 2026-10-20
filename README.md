<p align="center">
<h1 align="center">GAMMA: A Feed-Forward 4D Gaussian Reconstruction Model for Novel View Synthesis of Monocular Videos <br>
(NeurIPS 2026)</h1>
<p align="center">
    <a href="https://weiqi-zhang.github.io/"><strong>Weiqi Zhang</strong></a><sup>1*</sup>
    &middot;
    <a href="https://junshengzhou.github.io/"><strong>Junsheng Zhou</strong></a><sup>1*</sup>
    &middot;
    <strong>Xuancheng Zhang</strong><sup>1,2</sup>
    &middot;
    <a href="https://github.com/HellexF"><strong>Juntong Fang</strong></a><sup>1</sup>
    &middot;
    <a href="https://github.com/Svithjod"><strong>Zequn Chen</strong></a><sup>2</sup>
    &middot;
    <strong>Donglin Di</strong><sup>2</sup>
    &middot;
    <a href="https://yushen-liu.github.io/"><strong>Yu-Shen Liu</strong></a><sup>1&dagger;</sup>
</p>
<p align="center"><strong>(* Equal Contribution &dagger; Corresponding Author)</strong></p>
<p align="center">
    <sup>1</sup>School of Software, Tsinghua University &nbsp;&nbsp;
    <sup>2</sup>Li Auto
</p>
<h3 align="center"><a href="https://weiqi-zhang.github.io/GAMMA">Project Page</a> | Paper (coming soon)</h3>
<div align="center"></div>
</p>
<p align="center">
    <img src="figs/teaser.jpg" width="780" />
</p>

GAMMA is a feed-forward model that reconstructs a monocular video with known cameras as 4D Gaussian Splatting (4DGS) in a single forward pass, without per-scene optimization. The result can be rendered in real time across timesteps and local viewpoints.

## News

- **[2026.10]** GAMMA is accepted to NeurIPS 2026.
- **[2026.10]** The [project page](https://weiqi-zhang.github.io/GAMMA) is online.
- The code is being cleaned up and will be released soon.

## Overview

<p align="center">
    <img src="figs/method.jpg" width="900" />
</p>

Each input frame is encoded by DINOv2, and a camera encoder adds its camera parameters and timestep. A transformer backbone, pretrained on large-scale 3D reconstruction data, alternates attention within each frame and across all frames. Two heads then decode the shared features. A depth head inherited from MapAnything predicts per-frame depth, whose unprojection places the Gaussians, and a Gaussian head predicts the remaining attributes, including each Gaussian's timestep, lifespan, and linear and angular velocity. Each primitive is a 2D Gaussian disk whose opacity fades in and out around its timestep. Training runs in two stages. Stage 1 penalizes short lifespans for all Gaussians, so motion is explained by moving Gaussians rather than by Gaussians flickering in and out. Stage 2 keeps this penalty only on the 90% longest-lived Gaussians, so the remaining 10% can end early at motion discontinuities.

## Results

### Novel Views on DAVIS

None of the DAVIS videos is in the training set. In each pair, the left video is GAMMA's rendered RGB, and the right one renders the same reconstruction from a moving novel viewpoint.

<p align="center">
    <img src="figs/novel_views.gif" width="600" />
</p>

### Bullet Time

The input on the left is held at one moment, and GAMMA renders that moment from a moving camera on the right.

<p align="center">
    <img src="figs/bullet_time.gif" width="640" />
</p>

### Depth and Normals on DynamicReplica

From left to right: input, RGB, normal and depth.

<p align="center">
    <img src="figs/geometry.gif" width="796" />
</p>

More results are on the [project page](https://weiqi-zhang.github.io/GAMMA).

## Code

The code is being cleaned up and will be released in this repository soon. Star or watch the repository to get notified when it is available.

## Citation

If you find our work useful, please consider citing:

```bibtex
@inproceedings{zhang2026gamma,
  title={{GAMMA}: A Feed-Forward {4D} Gaussian Reconstruction Model for Novel View Synthesis of Monocular Videos},
  author={Zhang, Weiqi and Zhou, Junsheng and Zhang, Xuancheng and Fang, Juntong and Chen, Zequn and Di, Donglin and Liu, Yu-Shen},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2026}
}
```

## Acknowledgements

GAMMA builds on [MapAnything](https://github.com/facebookresearch/map-anything), [VGGT](https://github.com/facebookresearch/vggt), [2DGS](https://github.com/hbb1/2d-gaussian-splatting) and [FreeTimeGS](https://zju3dv.github.io/freetimegs/). We thank their authors for their excellent work.
