"""Release tests. CPU tests always run; tests that need the weights or a GPU are skipped without them.

    pytest tests/                                  # set GAMMA_WEIGHTS=/path/to/gamma.safetensors if not in weights/
"""

import importlib
import json
import os
import pkgutil
from pathlib import Path

import numpy as np
import pytest
import torch

import gamma4d
from gamma4d.rendering import spiral_cameras
from gamma4d.scene import Camera, load_frames, load_scene, make_views, network_size

WEIGHTS = os.environ.get("GAMMA_WEIGHTS", str(Path(__file__).resolve().parents[1] / "weights" / "gamma.safetensors"))
needs_weights = pytest.mark.skipif(not os.path.isfile(WEIGHTS), reason="GAMMA weights not found")
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def test_all_modules_import():
    names = [m.name for m in pkgutil.walk_packages(gamma4d.__path__, "gamma4d.")]
    assert "gamma4d._vendor.mapanything.models.mapanything_gs.model" in names
    for name in names:
        importlib.import_module(name)


def test_network_size():
    assert network_size(360, 480) == (392, 518)      # 4:3
    assert network_size(1080, 1920) == (294, 518)    # 16:9
    assert network_size(1920, 1080) == (518, 294)    # portrait
    assert network_size(436, 1024) == (224, 518)     # Sintel


def test_build_model_matches_release_config():
    from gamma4d.model import build_model
    model = build_model()
    assert len(model.state_dict()) == 1999
    assert sum(p.numel() for p in model.parameters()) == 746_183_499


def _write_scene(tmp_path, n=3, h=48, w=64):
    import cv2
    rng = np.random.default_rng(0)
    frames = []
    for i in range(n):
        img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        cv2.imwrite(str(tmp_path / f"{i:05d}.png"), img)
        c2w = np.eye(4)
        c2w[0, 3] = 0.1 * i
        frames.append({"file_path": f"{i:05d}.png", "fl_x": 50.0, "fl_y": 50.0, "cx": (w - 1) / 2, "cy": (h - 1) / 2,
                       "transform_matrix": c2w.tolist()})
    (tmp_path / "scene_meta.json").write_text(json.dumps({"scene_name": "toy", "frames": frames}))
    return tmp_path


def test_scene_loading(tmp_path):
    scene = load_scene(_write_scene(tmp_path), num_frames=3)
    assert scene.name == "toy" and scene.frame_ids == [0, 1, 2]
    np.testing.assert_allclose(scene.cameras[0].quat, [0, 0, 0, 1])
    frames, cams = load_frames(scene, size=(28, 42))
    assert frames[0].shape == (28, 42, 3)
    np.testing.assert_allclose(cams[0].intrinsics, [50 * 42 / 64, 50 * 28 / 48, 31.5 * 42 / 64, 23.5 * 28 / 48],
                               rtol=1e-6)
    views = make_views(frames, cams, "cpu")
    assert views[0]["img"].shape == (1, 3, 28, 42)
    assert views[0]["ray_directions_cam"].shape == (1, 28, 42, 3)
    np.testing.assert_allclose(views[2]["camera_pose_trans"].numpy(), [[0.2, 0, 0]], atol=1e-7)
    with pytest.raises(ValueError):
        load_frames(scene, size=(30, 42))  # not a multiple of 14


def test_scene_needs_two_frames(tmp_path):
    scene_dir = _write_scene(tmp_path, n=3)
    with pytest.raises(ValueError):
        load_scene(scene_dir, start=2)  # a single frame left


def test_spiral_cameras():
    cams = [Camera.from_c2w(np.eye(4), [100, 100, 50, 40]) for _ in range(5)]
    sp = spiral_cameras(cams, center=2, num_views=8, radii=(0.1, 0.2, 0.01))
    assert len(sp) == 8
    pos = np.stack([c.c2w[:3, 3] for c in sp])
    assert np.all(np.abs(pos[:, 0]) <= 0.1 + 1e-6) and np.all(np.abs(pos[:, 1]) <= 0.2 + 1e-6)
    for c in sp:
        np.testing.assert_allclose(c.c2w[:3, :3] @ c.c2w[:3, :3].T, np.eye(3), atol=1e-5)
        np.testing.assert_allclose(c.intrinsics, [100, 100, 50, 40])


@needs_weights
def test_weights_load_strict():
    from gamma4d.model import load_model
    model = load_model(WEIGHTS, device="cpu")
    assert sum(p.numel() for p in model.parameters()) == 746_183_499


@needs_weights
@needs_gpu
def test_end_to_end(tmp_path):
    from gamma4d.cli import main
    (tmp_path / "scene").mkdir()
    scene = _write_scene(tmp_path / "scene", n=4)
    main(["--scene", str(scene), "--output", str(tmp_path / "out"), "--weights", WEIGHTS, "--size", "28", "42",
          "--spiral", "--spiral_frames", "4", "--save_gaussians"])
    out = tmp_path / "out" / "toy"
    for name in ("render_rgb.mp4", "spiral_rgb.mp4", "bullet_time_rgb.mp4", "cameras.json", "gaussians.pt"):
        assert (out / name).is_file(), name
    summary = json.loads((out / "summary.json").read_text())
    assert summary["size"] == [28, 42] and np.isfinite(summary["input_view_psnr"])
    g = torch.load(out / "gaussians.pt", weights_only=False)["gaussians"]
    assert g["xyz"].shape[:2] == (1, 4) and torch.isfinite(g["xyz"]).all()
