"""Build the GAMMA network and load the released weights."""

import contextlib
import copy
import io
import logging
import os
import warnings
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "gamma.yaml"
DEFAULT_WEIGHTS = os.path.join("weights", "gamma.safetensors")


def load_config(path=None) -> dict:
    with open(path or CONFIG_PATH) as f:
        return yaml.safe_load(f)


def build_model(config: Optional[dict] = None, verbose: bool = False):
    """Build the (randomly initialized) GAMMA network described by ``config`` (default: configs/gamma.yaml)."""
    with warnings.catch_warnings():
        # The vendored DINOv2 layers announce whether xFormers is importable; GAMMA does not use it
        # (attention runs through PyTorch SDPA).
        warnings.filterwarnings("ignore", message="xFormers is")
        from gamma4d._vendor.mapanything.models.mapanything_gs.model import MapAnythingGS

    config = config or load_config()
    kwargs = copy.deepcopy(config["model"])  # the constructor modifies the nested config dicts
    log = io.StringIO()
    with contextlib.nullcontext() if verbose else contextlib.redirect_stdout(log):
        model = MapAnythingGS(**kwargs)
    if log.getvalue():
        logger.debug(log.getvalue())
    return model


def load_model(weights_path=DEFAULT_WEIGHTS, config: Optional[dict] = None, device="cuda", verbose: bool = False):
    """Build GAMMA and load the released weights (safetensors, strict)."""
    from safetensors.torch import load_model as load_safetensors

    if not os.path.isfile(weights_path):
        raise FileNotFoundError(
            f"GAMMA weights not found: {weights_path}. Put gamma.safetensors into weights/ "
            "(see README.md, 'Weights') or pass --weights.")
    model = build_model(config, verbose=verbose)
    logger.info(f"Loading GAMMA weights from {weights_path}")
    missing, unexpected = load_safetensors(model, weights_path, strict=True)
    if missing or unexpected:  # load_model(strict=True) raises before this; kept as a guard
        raise RuntimeError(f"weights do not match the model: missing={missing[:5]} unexpected={unexpected[:5]}")
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
