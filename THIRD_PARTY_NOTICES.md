# Third-party code

GAMMA's own code is released under the MIT License (`LICENSE`). The third-party code listed below keeps its
original license. **Some of it is licensed for non-commercial use only (CC BY-NC 4.0, see below), so the
package as a whole cannot be used commercially.**

`gamma4d/_vendor/` contains the third-party code that GAMMA inference executes. Each copy is kept close to its
original source; the changes are listed below so the copies can be compared with upstream.

| Path | Origin | License |
|---|---|---|
| `_vendor/mapanything/` (except the parts listed in the next two rows) | MapAnything (Meta Platforms, https://github.com/facebookresearch/map-anything), extended for GAMMA in `models/mapanything_gs/` | Apache-2.0 (`_vendor/mapanything/LICENSE`, file headers) |
| `_vendor/mapanything/renders/` and, in `_vendor/mapanything/models/mapanything_gs/model.py`, the Gaussian parameter decoding (`rescale_predictions`, `magic_filter`) | 4DGT (Meta Platforms, https://github.com/facebookresearch/4DGT) | CC BY-NC 4.0 (`_vendor/mapanything/LICENSE-4DGT`) |
| `_vendor/mapanything/utils/easyvolcap_compat.py` | EasyVolcap helpers (https://github.com/zju3dv/EasyVolcap) as shipped with 4DGT: `utils/{chunk,base,math,quat,flow}_utils.py` | MIT according to 4DGT's notice; see the upstream repository for the current terms |
| `_vendor/uniception/` | UniCeption (AirLab, https://github.com/castacks/UniCeption) | BSD-3-Clause (`_vendor/uniception/LICENSE`) |
| `_vendor/dinov2/` | DINOv2 (Meta, https://github.com/facebookresearch/dinov2): `models/vision_transformer.py`, `layers/` | Apache-2.0 (`_vendor/dinov2/LICENSE`) |
| `gamma4d/rendering.py`: `spiral_cameras` | Spiral camera path of RegNeRF (https://github.com/google-research/google-research, Apache-2.0) and TensoRF (https://github.com/apchenstu/TensoRF, MIT), in the form used by EasyVolcap | Apache-2.0 / MIT |

`scripts/estimate_cameras_pi3.py` calls Pi3 (https://github.com/yyfz/Pi3, BSD-3-Clause). Pi3 is not included;
it is installed separately and its weights are downloaded from Hugging Face (`yyfz233/Pi3`) under their own terms.

## Modifications

- **All copies:** imports rewritten to `gamma4d._vendor.*`.
- **`mapanything/models/mapanything_gs/model.py`:** reduced to the code paths that the GAMMA configuration runs; the outputs are unchanged.
  - Removed: the high-level `infer()` API, an unused first version of the Gaussian decoder, pretrained-weight loading, the unused depth and time inputs, memory-efficient mini-batching, and the configuration alternatives GAMMA does not use (other multi-view transformers and scene representations, linear or shared Gaussian heads, a shared image-adapter input, high-resolution output, recomputed sampling patterns in `magic_filter`); the constructor rejects those configuration values.
  - Commented-out code, debug prints and unused imports are removed (the plotting imports also switched the global matplotlib backend); comments are in English.
- **`mapanything/models/mapanything_gs/adaptors.py`:** removed (unused).
- **`mapanything/utils/geometry.py`:** reduced to the functions used at inference and their dependencies. The function bodies are unchanged.
- **`mapanything/utils/easyvolcap_compat.py`:** the helper functions the renderer uses, collected into one module. The function bodies are unchanged.
- **`mapanything/renders/`:** the EasyVolcap helpers are imported from `utils/easyvolcap_compat.py`. `TLODRenderer` keeps only the 2DGS rasterizer (the 3DGS path and its visibility output are removed). Commented-out code, debug variables and unused imports are removed; comments are in English.
- **`uniception/`:** only the modules GAMMA imports are included. `models/encoders/__init__.py`: the encoder registry is reduced to `dinov2`, `dense_rep_encoder` and `global_rep_encoder`.
- **`uniception/models/encoders/dinov2.py`:**
  - The ViT is built from `_vendor/dinov2` with the same arguments as the `torch.hub` entry points.
  - No pretrained weights are downloaded; all encoder weights come from the GAMMA checkpoint.
