# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
GAMMA network (``MapAnythingGS``): the MapAnything model defined using UniCeption modules (DINOv2 image encoder,
encoders for the input ray directions, camera poses and RGB, alternating-attention multi-view transformer, DPT
head for ray directions and depth, pose and scale heads), extended with one DPT head per 4D Gaussian parameter,
an image adapter for the Gaussian colors and the decoding of per-pixel 4D Gaussians.

The Gaussian decoding (``rescale_predictions``, ``magic_filter``) and the renderer (``mapanything/renders``) are
adapted from 4DGT (https://github.com/facebookresearch/4DGT), licensed under CC BY-NC 4.0 (see LICENSE-4DGT).

Only the code paths used by the GAMMA configuration (``gamma4d/configs/gamma.yaml``) are included.
"""

from functools import partial
from typing import Callable, Dict, List, Tuple, Type, Union

import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin
import numpy as np
from einops import rearrange

from gamma4d._vendor.mapanything.utils.geometry import (
    convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap,
    normalize_pose_translations,
    transform_pose_using_quats_and_trans_2_to_1,
    radius_to_sigma,
    dt_to_cov_t,
)
from gamma4d._vendor.uniception.models.encoders import (
    encoder_factory,
    EncoderGlobalRepInput,
    ViTEncoderInput,
    ViTEncoderNonImageInput,
)
from gamma4d._vendor.uniception.models.info_sharing.alternating_attention_transformer import (
    MultiViewAlternatingAttentionTransformerIFR,
)
from gamma4d._vendor.uniception.models.info_sharing.base import MultiViewTransformerInput
from gamma4d._vendor.uniception.models.prediction_heads.adaptors import (
    CamTranslationPlusQuatsAdaptor,
    RayDirectionsPlusDepthAdaptor,
    RayDirectionsPlusDepthWithConfidenceAdaptor,
    RayDirectionsPlusDepthWithConfidenceAndMaskAdaptor,
    RayDirectionsPlusDepthWithMaskAdaptor,
    ScaleAdaptor,
)
from gamma4d._vendor.uniception.models.prediction_heads.base import (
    AdaptorInput,
    PredictionHeadInput,
    PredictionHeadLayeredInput,
    PredictionHeadTokenInput,
)
from gamma4d._vendor.uniception.models.prediction_heads.dpt import DPTFeature, DPTRegressionProcessor
from gamma4d._vendor.uniception.models.prediction_heads.mlp_head import MLPHead
from gamma4d._vendor.uniception.models.prediction_heads.pose_head import PoseHead

# Enable TF32 precision if supported (for GPU >= Ampere and PyTorch >= 1.12)
if hasattr(torch.backends.cuda, "matmul") and hasattr(
    torch.backends.cuda.matmul, "allow_tf32"
):
    torch.backends.cuda.matmul.allow_tf32 = True


def normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Normalize ``x`` along the last dimension. ``eps`` is added to the sum of squares inside the square root:
    it prevents both a division by zero and an unbounded gradient of the square root at zero."""
    norm = torch.sqrt(torch.sum(x * x, dim=-1, keepdim=True) + eps)
    return x / norm


def _check_supported_config(info_sharing_config, pred_head_config, geometric_input_config, pretrained_checkpoint_path):
    """Reject values of the options whose code paths are not included in this release (instead of ignoring them)."""
    image_adapter_config = pred_head_config.get("image_adapter_config", {})
    supported = [
        ("info_sharing_config.model_type", info_sharing_config["model_type"], "alternating_attention"),
        ("info_sharing_config.model_return_type", info_sharing_config["model_return_type"], "intermediate_features"),
        ("info_sharing_config.custom_positional_encoding", info_sharing_config["custom_positional_encoding"], None),
        ("pred_head_config.type", pred_head_config["type"], "dpt+pose"),
        ("pred_head_config.use_separate_dpt_heads", pred_head_config.get("use_separate_dpt_heads", False), True),
        ("pred_head_config.use_high_resolution", pred_head_config["use_high_resolution"], False),
        ("pred_head_config.recalc_magic_pattern", pred_head_config["recalc_magic_pattern"], False),
        ("pred_head_config.use_image_adapter", pred_head_config.get("use_image_adapter", False), True),
        ("pred_head_config.image_adapter_config.share_input_merger",
         image_adapter_config.get("share_input_merger", True), False),
        # all weights come from the GAMMA checkpoint (gamma4d.model.load_model)
        ("pretrained_checkpoint_path", pretrained_checkpoint_path, None),
    ]
    for name, value, expected in supported:
        if value != expected:
            raise ValueError(f"{name}={value!r} is not supported in this release (expected {expected!r})")
    if "time_encoder_config" in geometric_input_config:
        raise ValueError("geometric_input_config.time_encoder_config is not supported in this release")


class ImageInputMerger(nn.Module):
    """
    Simple convolutional network for processing input images.

    Structure:
        input image (B, C, H, W)
        -> Conv2d layers with GELU (spatial size unchanged)
        -> optional residual connection, LayerNorm over channels
        -> output features (B, out_dim, H, W)
    """
    def __init__(
        self,
        in_chans: int = 3,
        hidden_dim: int = 64,
        out_dim: int = 256,
        num_layers: int = 4,
        use_residual: bool = True,
    ):
        """
        Args:
            in_chans: Number of input channels (default: 3 for RGB)
            hidden_dim: Hidden dimension for intermediate layers
            out_dim: Output feature dimension
            num_layers: Number of convolutional layers
            use_residual: Whether to use residual connections
        """
        super().__init__()
        self.use_residual = use_residual
        self.out_dim = out_dim

        layers = []

        # First layer: in_chans -> hidden_dim
        layers.append(nn.Conv2d(in_chans, hidden_dim, kernel_size=3, stride=1, padding=1))
        layers.append(nn.GELU())

        # Middle layers: hidden_dim -> hidden_dim
        for _ in range(num_layers - 2):
            layers.append(nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=1))
            layers.append(nn.GELU())

        # Last layer: hidden_dim -> out_dim
        layers.append(nn.Conv2d(hidden_dim, out_dim, kernel_size=3, stride=1, padding=1))

        self.conv_layers = nn.Sequential(*layers)

        # Optional: residual projection if in_chans != out_dim
        if use_residual and in_chans != out_dim:
            self.residual_proj = nn.Conv2d(in_chans, out_dim, kernel_size=1, stride=1, padding=0)
        else:
            self.residual_proj = None

        # Layer norm at the end
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (B, C, H, W)
        Returns:
            Output tensor of shape (B, out_dim, H, W)
        """
        out = self.conv_layers(x)

        # Apply residual connection if enabled
        if self.use_residual:
            if self.residual_proj is not None:
                out = out + self.residual_proj(x)
            elif x.shape[1] == self.out_dim:
                out = out + x

        # Apply layer norm: (B, C, H, W) -> (B, H, W, C) -> norm -> (B, C, H, W)
        out = out.permute(0, 2, 3, 1)  # (B, H, W, C)
        out = self.norm(out)
        out = out.permute(0, 3, 1, 2)  # (B, C, H, W)

        return out


class ImageAdapterOutputConv(nn.Module):
    """
    Output convolution module for image adapter.

    Takes merged image features and produces final output through conv layers.
    """
    def __init__(self, input_dim: int, head_features_1: int, head_features_2: int, output_dim: int):
        """
        Args:
            input_dim: Input feature dimension
            head_features_1: First hidden layer dimension
            head_features_2: Second hidden layer dimension
            output_dim: Output feature dimension
        """
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(input_dim, head_features_1, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_features_1, head_features_2, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_features_2, output_dim, kernel_size=1, stride=1, padding=0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (B, C, H, W)
        Returns:
            Output tensor of shape (B, output_dim, H, W)
        """
        return self.conv(x)


class MapAnythingGS(nn.Module, PyTorchModelHubMixin):
    """MapAnything with per-pixel 4D Gaussian prediction heads (the GAMMA network): posed images in, cameras and
    4D Gaussians out."""

    def __init__(
        self,
        name: str,
        encoder_config: Dict,
        info_sharing_config: Dict,
        pred_head_config: Dict,
        geometric_input_config: Dict,
        fusion_norm_layer: Union[Type[nn.Module], Callable[..., nn.Module]] = partial(
            nn.LayerNorm, eps=1e-6
        ),
        pretrained_checkpoint_path: str = None,
        load_specific_pretrained_submodules: bool = False,
        specific_pretrained_submodules: list = None,
        torch_hub_force_reload: bool = False,
    ):
        """
        Multi-view model containing an image encoder fused with geometric inputs (ray directions, camera poses, RGB)
        followed by a multi-view attention transformer and respective downstream heads.
        The goal is to output the scene representation (ray directions, depth and camera pose per view) and per-pixel
        4D Gaussians.
        The multi-view attention transformer also takes as input a scale token to predict the metric scaling factor for the predicted scene representation.

        Args:
            name (str): Name of the model.
            encoder_config (Dict): Configuration for the encoder.
            info_sharing_config (Dict): Configuration for the multi-view attention transformer.
            pred_head_config (Dict): Configuration for the prediction heads, the image adapters and the Gaussian
                decoding.
            geometric_input_config (Dict): Configuration for the encoders of the geometric inputs.
            fusion_norm_layer (Union[Type[nn.Module], Callable[..., nn.Module]]): Normalization layer to use after fusion (addition) of encoder and geometric modalities. (default: partial(nn.LayerNorm, eps=1e-6))
            pretrained_checkpoint_path (str): Must be None; all weights are loaded from the GAMMA checkpoint
                (gamma4d.model.load_model). (default: None)
            load_specific_pretrained_submodules (bool), specific_pretrained_submodules (list),
            torch_hub_force_reload (bool): Accepted for compatibility with the training configuration; unused.
        """
        super().__init__()
        _check_supported_config(info_sharing_config, pred_head_config, geometric_input_config, pretrained_checkpoint_path)

        # Initalize the attributes
        self.name = name
        self.encoder_config = encoder_config
        self.info_sharing_config = info_sharing_config
        self.pred_head_config = pred_head_config
        self.geometric_input_config = geometric_input_config
        self.pretrained_checkpoint_path = pretrained_checkpoint_path
        self.load_specific_pretrained_submodules = load_specific_pretrained_submodules
        self.specific_pretrained_submodules = specific_pretrained_submodules
        self.torch_hub_force_reload = torch_hub_force_reload
        self.class_init_args = {
            "name": self.name,
            "encoder_config": self.encoder_config,
            "info_sharing_config": self.info_sharing_config,
            "pred_head_config": self.pred_head_config,
            "geometric_input_config": self.geometric_input_config,
            "pretrained_checkpoint_path": self.pretrained_checkpoint_path,
            "load_specific_pretrained_submodules": self.load_specific_pretrained_submodules,
            "specific_pretrained_submodules": self.specific_pretrained_submodules,
            "torch_hub_force_reload": self.torch_hub_force_reload,
        }

        # Initialize image encoder
        # Create a copy of the config before deleting the key to preserve it for serialization
        encoder_config_copy = self.encoder_config.copy()
        del encoder_config_copy["uses_torch_hub"]
        self.encoder = encoder_factory(**encoder_config_copy)

        # Initialize the encoder for ray directions
        ray_dirs_encoder_config = self.geometric_input_config["ray_dirs_encoder_config"]
        ray_dirs_encoder_config["enc_embed_dim"] = self.encoder.enc_embed_dim
        ray_dirs_encoder_config["patch_size"] = self.encoder.patch_size
        self.ray_dirs_encoder = encoder_factory(**ray_dirs_encoder_config)

        # Initialize the encoder for depth. GAMMA takes no depth input; the encoder is kept because its weights
        # are part of the checkpoint.
        depth_encoder_config = self.geometric_input_config["depth_encoder_config"]
        depth_encoder_config["enc_embed_dim"] = self.encoder.enc_embed_dim
        depth_encoder_config["patch_size"] = self.encoder.patch_size
        self.depth_encoder = encoder_factory(**depth_encoder_config)

        # Initialize the encoder for camera rotation
        cam_rot_encoder_config = self.geometric_input_config["cam_rot_encoder_config"]
        cam_rot_encoder_config["enc_embed_dim"] = self.encoder.enc_embed_dim
        self.cam_rot_encoder = encoder_factory(**cam_rot_encoder_config)

        # Initialize the encoder for camera translation (normalized across all provided camera translations)
        cam_trans_encoder_config = self.geometric_input_config[
            "cam_trans_encoder_config"
        ]
        cam_trans_encoder_config["enc_embed_dim"] = self.encoder.enc_embed_dim
        self.cam_trans_encoder = encoder_factory(**cam_trans_encoder_config)

        # Initialize the encoder for log scale factor of camera translation
        cam_trans_scale_encoder_config = self.geometric_input_config[
            "scale_encoder_config"
        ]
        cam_trans_scale_encoder_config["enc_embed_dim"] = self.encoder.enc_embed_dim
        self.cam_trans_scale_encoder = encoder_factory(**cam_trans_scale_encoder_config)

        # Initialize the encoder for RGB
        rgb_encoder_config = self.geometric_input_config["rgb_encoder_config"].copy()
        rgb_encoder_config["enc_embed_dim"] = self.encoder.enc_embed_dim
        rgb_encoder_config["patch_size"] = self.encoder.patch_size
        self.rgb_encoder = encoder_factory(**rgb_encoder_config)

        # Initialize the fusion norm layer
        self.fusion_norm_layer = fusion_norm_layer(self.encoder.enc_embed_dim)

        # Initialize the Scale Token
        # Used to scale the final scene predictions to metric scale
        # During inference extended to (B, C, T), where T is the number of tokens (i.e., 1)
        self.scale_token = nn.Parameter(torch.zeros(self.encoder.enc_embed_dim))
        torch.nn.init.trunc_normal_(self.scale_token, std=0.02)

        # Initialize the info sharing module (multi-view transformer)
        self._initialize_info_sharing(info_sharing_config)

        # Initialize the prediction heads
        self._initialize_prediction_heads(pred_head_config)

        # Initialize the final adaptors
        self._initialize_adaptors(pred_head_config)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def _initialize_info_sharing(self, info_sharing_config):
        """
        Initialize the information sharing module (alternating-attention multi-view transformer that also
        returns intermediate features).

        Args:
            info_sharing_config (Dict): Configuration for the multi-view attention transformer.

        Returns:
            None

        Raises:
            ValueError: If invalid configuration options are provided.
        """
        # Add dependecies to info_sharing_config
        info_sharing_config["module_args"]["input_embed_dim"] = (
            self.encoder.enc_embed_dim
        )
        info_sharing_config["module_args"]["custom_positional_encoding"] = None

        # Initialize Multi-View Transformer
        # Returns intermediate features and normalized last layer features
        self.info_sharing = MultiViewAlternatingAttentionTransformerIFR(
            **info_sharing_config["module_args"]
        )
        # The DPT heads use the encoder features, the two intermediate features and the last layer features
        if len(self.info_sharing.indices) != 2:
            raise ValueError(
                "Invalid number of indices provided for info sharing feature returner. Please provide 2 indices."
            )

    def _initialize_prediction_heads(self, pred_head_config):
        """
        Initialize the prediction heads: the DPT head for ray directions + depth, one DPT head per Gaussian
        parameter, the pose head, the image adapters and the scale head.

        Args:
            pred_head_config (Dict): Configuration for the prediction heads.

        Returns:
            None
        """
        # Add dependencies to prediction head config
        pred_head_config["feature_head"]["patch_size"] = self.encoder.patch_size
        # Add dependencies for DPT & Regressor head (inputs: encoder features + 3 transformer layers)
        pred_head_config["feature_head"]["input_feature_dims"] = [
            self.encoder.enc_embed_dim
        ] + [self.info_sharing.dim] * 3
        pred_head_config["regressor_head"]["input_feature_dim"] = pred_head_config[
            "feature_head"
        ]["feature_dim"]
        # Add dependencies for Pose head
        pred_head_config["pose_head"]["patch_size"] = self.encoder.patch_size
        pred_head_config["pose_head"]["input_feature_dim"] = (
            self.info_sharing.dim
        )
        pred_head_config["scale_head"]["input_feature_dim"] = self.info_sharing.dim

        # Initialze Dense Predction Head for all views
        self.dpt_feature_head = DPTFeature(**pred_head_config["feature_head"])
        self.dpt_regressor_head = DPTRegressionProcessor(
            **pred_head_config["regressor_head"]
        )
        self.dense_head = nn.Sequential(
            self.dpt_feature_head, self.dpt_regressor_head
        )

        self.omega_deg = pred_head_config["omega_deg"]
        self.ms3_deg = pred_head_config["ms3_deg"]
        self.color_dim = pred_head_config["color_dim"]
        self.gs_params = [
            "opacity",   # Alpha/transparency value for blending
            "scale",     # 3D scale factors (sx, sy, sz) for Gaussian size
            "rotation",  # Quaternion (qw, qx, qy, qz) for 3D orientation
            "dxyzt",     # Position residuals (dx, dy, dz, dt) for fine adjustments
            "ms3",       # Marginal scale for 4D motion (velocity components)
            "cov_t",     # Temporal covariance for time extent
            "omega",     # Angular velocity for rotation over time
            "rgb",       # Color features (RGB or RGBM depending on color_space)
        ]
        self.gs_params_split = [
            1,                    # opacity: 1 channel
            3,                    # scale: 3 channels (x, y, z)
            4,                    # rotation: 4 channels (quaternion)
            4,                    # dxyzt: 4 channels (3 spatial + 1 temporal)
            4 * self.ms3_deg,     # ms3: 4 channels per degree (3 direction + 1 magnitude)
            1,                    # cov_t: 1 channel
            4 * self.omega_deg,   # omega: 4 channels per degree (3 axis + 1 magnitude)
            self.color_dim,       # rgb: 3 for RGB or 4 for RGBM
        ]

        # Image adapter configuration
        image_adapter_config = pred_head_config.get("image_adapter_config", {})
        adapter_hidden_dim = image_adapter_config.get("adapter_hidden_dim", 256)
        enabled_adapter_params = image_adapter_config.get("enabled_params", {})

        # Separate DPT feature head and regressor head for every Gaussian parameter
        self.dpt_feature_heads_gs = nn.ModuleDict()
        self.dpt_regressor_heads_gs = nn.ModuleDict()
        self.dense_heads_gs = nn.ModuleDict()

        for param_name, param_dim in zip(self.gs_params, self.gs_params_split):
            # Feature head of this parameter
            self.dpt_feature_heads_gs[param_name] = DPTFeature(**pred_head_config["feature_head_gs"])

            # With an image adapter the DPT head outputs adapter_hidden_dim channels, otherwise the final dimension
            if enabled_adapter_params.get(param_name, False):
                dpt_output_dim = adapter_hidden_dim
            else:
                dpt_output_dim = param_dim

            # Regressor head of this parameter
            regressor_config = pred_head_config["regressor_head_gs"].copy()
            regressor_config["output_dim"] = dpt_output_dim
            self.dpt_regressor_heads_gs[param_name] = DPTRegressionProcessor(**regressor_config)

            # Feature head + regressor head
            self.dense_heads_gs[param_name] = nn.Sequential(
                self.dpt_feature_heads_gs[param_name],
                self.dpt_regressor_heads_gs[param_name]
            )

        # Initialize Pose Head for all views
        self.pose_head = PoseHead(**pred_head_config["pose_head"])

        # Initialize Image Adapters for Gaussian parameters
        self._initialize_image_adapters(pred_head_config)

        self.scale_head = MLPHead(**pred_head_config["scale_head"])

        self.perturb_xyz = pred_head_config.get("perturb_xyz", False)
        self.perturb_t = pred_head_config.get("perturb_t", False)

    def _initialize_adaptors(self, pred_head_config):
        """
        Initialize the adaptors (ray directions + depth (+ confidence / mask), camera pose, scale) and the
        constants of the Gaussian parameter decoding.

        Args:
            pred_head_config (Dict): Configuration for the prediction heads including adaptor type.

        Returns:
            None

        Raises:
            ValueError: If an invalid adaptor_type is provided.
        """
        dense_adaptors = {
            "raydirs+depth+pose": RayDirectionsPlusDepthAdaptor,
            "raydirs+depth+pose+confidence": RayDirectionsPlusDepthWithConfidenceAdaptor,
            "raydirs+depth+pose+mask": RayDirectionsPlusDepthWithMaskAdaptor,
            "raydirs+depth+pose+confidence+mask": RayDirectionsPlusDepthWithConfidenceAndMaskAdaptor,
        }
        adaptor_type = pred_head_config["adaptor_type"]
        if adaptor_type not in dense_adaptors:
            raise ValueError(
                f"Invalid adaptor_type: {adaptor_type}. Valid options: {list(dense_adaptors)}"
            )
        self.dense_adaptor = dense_adaptors[adaptor_type](
            **pred_head_config["dpt_adaptor"]
        )
        self.pose_adaptor = CamTranslationPlusQuatsAdaptor(
            **pred_head_config["pose_adaptor"]
        )
        self.scene_rep_type = adaptor_type
        self.scale_adaptor = ScaleAdaptor(**pred_head_config["scale_adaptor"])

        # Ranges and offsets of the Gaussian parameter decoding (rescale_predictions, magic_filter)
        self.opacity_min = pred_head_config["opacity_min"]
        self.opacity_max = pred_head_config["opacity_max"]
        self.opacity_bias = pred_head_config["opacity_bias"]
        self.scale_min = pred_head_config["scale_min"]
        self.scale_max = pred_head_config["scale_max"]
        self.scale_bias = pred_head_config["scale_bias"]
        self.dxyzt_min = pred_head_config["dxyzt_min"]
        self.dxyzt_max = pred_head_config["dxyzt_max"]
        self.dxyzt_bias = pred_head_config["dxyzt_bias"]
        self.dxyzt_mult = pred_head_config["dxyzt_mult"]
        self.sigmoid_ms3_min = pred_head_config["sigmoid_ms3_min"]
        self.sigmoid_ms3_max = pred_head_config["sigmoid_ms3_max"]
        self.sigmoid_ms3_bias = pred_head_config["sigmoid_ms3_bias"]
        self.ms3_clamp = pred_head_config["ms3_clamp"]
        self.cov_t_min = pred_head_config["cov_t_min"]
        self.cov_t_max = pred_head_config["cov_t_max"]
        self.cov_t_bias = pred_head_config["cov_t_bias"]
        self.sigmoid_omega_min = pred_head_config["sigmoid_omega_min"]
        self.sigmoid_omega_max = pred_head_config["sigmoid_omega_max"]
        self.sigmoid_omega_bias = pred_head_config["sigmoid_omega_bias"]
        self.omega_clamp = pred_head_config["omega_clamp"]
        self.rgb_min = pred_head_config["rgb_min"]
        self.rgb_max = pred_head_config["rgb_max"]
        self.rgb_bias = pred_head_config["rgb_bias"]

        self.magic_num = pred_head_config["magic_num"]
        self.magic_pattern = pred_head_config["magic_pattern"]
        self.patch_size = pred_head_config["patch_size"]
        self.ms3_deg_downmax_mult = pred_head_config["ms3_deg_downmax_mult"]
        self.omega_deg_downmax_mult = pred_head_config["omega_deg_downmax_mult"]

    def _initialize_image_adapters(self, pred_head_config):
        """
        Initialize image adapters for Gaussian parameters.

        Image adapters enhance specific Gaussian parameters (opacity, scale, rotation, rgb; rgb only in GAMMA)
        with direct image features. Every enabled parameter has its own input merger (simple conv network on the
        input images) and output conv:

            img_feat = per_param_input_mergers[param](imgs)
            combined = gs_param_output + img_feat
            out = output_conv(combined)

        Args:
            pred_head_config: Configuration dictionary for prediction heads
        """
        image_adapter_config = pred_head_config.get("image_adapter_config", {})
        enabled_params = image_adapter_config.get("enabled_params", {})
        input_merger_config = image_adapter_config.get("input_merger", {})
        output_conv_config = image_adapter_config.get("output_conv", {})
        adapter_hidden_dim = image_adapter_config.get("adapter_hidden_dim", 256)

        # Get final output dimensions for each parameter
        param_final_output_dims = {
            "opacity": 1,
            "scale": 3,
            "rotation": 4,
            "rgb": self.color_dim,
        }

        # Build one input merger per enabled parameter
        self.per_param_input_mergers = nn.ModuleDict()

        for param_name, is_enabled in enabled_params.items():
            if is_enabled and param_name in param_final_output_dims:
                input_merger = ImageInputMerger(
                    in_chans=input_merger_config.get("in_chans", 3),
                    hidden_dim=input_merger_config.get("hidden_dim", 64),
                    out_dim=adapter_hidden_dim,
                    num_layers=input_merger_config.get("num_layers", 4),
                    use_residual=input_merger_config.get("use_residual", True),
                )
                self.per_param_input_mergers[param_name] = input_merger

        # Build one output conv per enabled parameter
        self.image_adapter_output_convs = nn.ModuleDict()

        for param_name, is_enabled in enabled_params.items():
            if is_enabled and param_name in param_final_output_dims:
                final_output_dim = param_final_output_dims[param_name]

                output_conv = ImageAdapterOutputConv(
                    input_dim=adapter_hidden_dim,
                    head_features_1=output_conv_config["head_features_1"],
                    head_features_2=output_conv_config["head_features_2"],
                    output_dim=final_output_dim,
                )
                self.image_adapter_output_convs[param_name] = output_conv

        # Second name of the output convs (both names are in the checkpoint)
        self.image_adapters = self.image_adapter_output_convs

    def _encode_n_views(self, views):
        """
        Encode all the input views (batch of images) in a single forward pass.
        Assumes all the input views have the same image shape, batch size, and data normalization type.

        Args:
            views (List[dict]): List of dictionaries containing the input views' images and instance information.

        Returns:
            List[torch.Tensor]: A list containing the encoded features for all N views.
        """
        num_views = len(views)
        data_norm_type = views[0]["data_norm_type"][0]
        imgs_list = [view["img"] for view in views]
        all_imgs_across_views = torch.cat(imgs_list, dim=0)
        encoder_input = ViTEncoderInput(
            image=all_imgs_across_views, data_norm_type=data_norm_type
        )
        encoder_output = self.encoder(encoder_input)
        all_encoder_features_across_views = encoder_output.features.chunk(
            num_views, dim=0
        )

        return all_encoder_features_across_views

    def _compute_pose_quats_and_trans_for_across_views_in_ref_view(
        self,
        views,
        num_views,
        device,
        dtype,
        batch_size_per_view,
        per_sample_cam_input_mask,
    ):
        """
        Compute the pose quats and trans for all the views in the frame of the reference view 0.
        Returns identity pose for views where the camera input mask is False or the pose is not provided.

        Args:
            views (List[dict]): List of dictionaries containing the input views' images and instance information.
            num_views (int): Number of views.
            device (torch.device): Device to use for the computation.
            dtype (torch.dtype): Data type to use for the computation.
            per_sample_cam_input_mask (torch.Tensor): Tensor containing the per sample camera input mask.

        Returns:
            torch.Tensor: A tensor containing the pose quats for all the views in the frame of the reference view 0. (batch_size_per_view * view, 4)
            torch.Tensor: A tensor containing the pose trans for all the views in the frame of the reference view 0. (batch_size_per_view * view, 3)
            torch.Tensor: A tensor containing the per sample camera input mask.
        """
        # Compute the pose quats and trans for all the non-reference views in the frame of the reference view 0
        pose_quats_non_ref_views = []
        pose_trans_non_ref_views = []
        pose_quats_ref_view_0 = []
        pose_trans_ref_view_0 = []
        for view_idx in range(num_views):
            per_sample_cam_input_mask_for_curr_view = per_sample_cam_input_mask[
                view_idx * batch_size_per_view : (view_idx + 1) * batch_size_per_view
            ]
            if (
                "camera_pose_quats" in views[view_idx]
                and "camera_pose_trans" in views[view_idx]
                and per_sample_cam_input_mask_for_curr_view.any()
            ):
                # Get the camera pose quats and trans for the current view
                cam_pose_quats = views[view_idx]["camera_pose_quats"][
                    per_sample_cam_input_mask_for_curr_view
                ]
                cam_pose_trans = views[view_idx]["camera_pose_trans"][
                    per_sample_cam_input_mask_for_curr_view
                ]
                # Append to the list
                pose_quats_non_ref_views.append(cam_pose_quats)
                pose_trans_non_ref_views.append(cam_pose_trans)
                # Get the camera pose quats and trans for the reference view 0
                cam_pose_quats = views[0]["camera_pose_quats"][
                    per_sample_cam_input_mask_for_curr_view
                ]
                cam_pose_trans = views[0]["camera_pose_trans"][
                    per_sample_cam_input_mask_for_curr_view
                ]
                # Append to the list
                pose_quats_ref_view_0.append(cam_pose_quats)
                pose_trans_ref_view_0.append(cam_pose_trans)
            else:
                per_sample_cam_input_mask[
                    view_idx * batch_size_per_view : (view_idx + 1)
                    * batch_size_per_view
                ] = False

        # Initialize the pose quats and trans for all views as identity
        pose_quats_across_views = torch.tensor(
            [0.0, 0.0, 0.0, 1.0], dtype=dtype, device=device
        ).repeat(batch_size_per_view * num_views, 1)  # (q_x, q_y, q_z, q_w)
        pose_trans_across_views = torch.zeros(
            (batch_size_per_view * num_views, 3), dtype=dtype, device=device
        )

        # Compute the pose quats and trans for all the non-reference views in the frame of the reference view 0
        if len(pose_quats_non_ref_views) > 0:
            # Stack the pose quats and trans for all the non-reference views and reference view 0
            pose_quats_non_ref_views = torch.cat(pose_quats_non_ref_views, dim=0)
            pose_trans_non_ref_views = torch.cat(pose_trans_non_ref_views, dim=0)
            pose_quats_ref_view_0 = torch.cat(pose_quats_ref_view_0, dim=0)
            pose_trans_ref_view_0 = torch.cat(pose_trans_ref_view_0, dim=0)

            # Compute the pose quats and trans for all the non-reference views in the frame of the reference view 0
            (
                pose_quats_non_ref_views_in_ref_view_0,
                pose_trans_non_ref_views_in_ref_view_0,
            ) = transform_pose_using_quats_and_trans_2_to_1(
                pose_quats_ref_view_0,
                pose_trans_ref_view_0,
                pose_quats_non_ref_views,
                pose_trans_non_ref_views,
            )

            # Update the pose quats and trans for all the non-reference views
            pose_quats_across_views[per_sample_cam_input_mask] = (
                pose_quats_non_ref_views_in_ref_view_0.to(dtype=dtype)
            )
            pose_trans_across_views[per_sample_cam_input_mask] = (
                pose_trans_non_ref_views_in_ref_view_0.to(dtype=dtype)
            )

        return (
            pose_quats_across_views,
            pose_trans_across_views,
            per_sample_cam_input_mask,
        )

    def _encode_and_fuse_ray_dirs(
        self,
        views,
        num_views,
        batch_size_per_view,
        all_encoder_features_across_views,
        per_sample_ray_dirs_input_mask,
    ):
        """
        Encode the ray directions for all the views and fuse it with the other encoder features in a single forward pass.

        Args:
            views (List[dict]): List of dictionaries containing the input views' images and instance information.
            num_views (int): Number of views.
            batch_size_per_view (int): Batch size per view.
            all_encoder_features_across_views (torch.Tensor): Tensor containing the encoded features for all N views.
            per_sample_ray_dirs_input_mask (torch.Tensor): Tensor containing the per sample ray direction input mask.

        Returns:
            torch.Tensor: A tensor containing the encoded features for all the views.
        """
        # Get the height and width of the images
        _, _, height, width = views[0]["img"].shape

        # Get the ray directions for all the views where info is provided and the ray direction input mask is True
        ray_dirs_list = []
        for view_idx in range(num_views):
            per_sample_ray_dirs_input_mask_for_curr_view = (
                per_sample_ray_dirs_input_mask[
                    view_idx * batch_size_per_view : (view_idx + 1)
                    * batch_size_per_view
                ]
            )
            ray_dirs_for_curr_view = torch.zeros(
                (batch_size_per_view, height, width, 3),
                dtype=all_encoder_features_across_views.dtype,
                device=all_encoder_features_across_views.device,
            )
            if (
                "ray_directions_cam" in views[view_idx]
                and per_sample_ray_dirs_input_mask_for_curr_view.any()
            ):
                ray_dirs_for_curr_view[per_sample_ray_dirs_input_mask_for_curr_view] = (
                    views[view_idx]["ray_directions_cam"][
                        per_sample_ray_dirs_input_mask_for_curr_view
                    ]
                )
            else:
                per_sample_ray_dirs_input_mask[
                    view_idx * batch_size_per_view : (view_idx + 1)
                    * batch_size_per_view
                ] = False
            ray_dirs_list.append(ray_dirs_for_curr_view)

        # Stack the ray directions for all the views and permute to (B * V, C, H, W)
        ray_dirs = torch.cat(ray_dirs_list, dim=0)  # (B * V, H, W, 3)
        ray_dirs = ray_dirs.permute(0, 3, 1, 2).contiguous()  # (B * V, 3, H, W)

        # Encode the ray directions
        ray_dirs_features_across_views = self.ray_dirs_encoder(
            ViTEncoderNonImageInput(data=ray_dirs)
        ).features

        # Fuse the ray direction features with the other encoder features (zero out the features where the ray direction input mask is False)
        ray_dirs_features_across_views = (
            ray_dirs_features_across_views
            * per_sample_ray_dirs_input_mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        )
        all_encoder_features_across_views = (
            all_encoder_features_across_views + ray_dirs_features_across_views
        )

        return all_encoder_features_across_views

    def _encode_and_fuse_cam_quats_and_trans(
        self,
        views,
        num_views,
        batch_size_per_view,
        all_encoder_features_across_views,
        pose_quats_across_views,
        pose_trans_across_views,
        per_sample_cam_input_mask,
    ):
        """
        Encode the camera quats and trans for all the views and fuse it with the other encoder features in a single forward pass.

        Args:
            views (List[dict]): List of dictionaries containing the input views' images and instance information.
            num_views (int): Number of views.
            batch_size_per_view (int): Batch size per view.
            all_encoder_features_across_views (torch.Tensor): Tensor containing the encoded features for all N views.
            pose_quats_across_views (torch.Tensor): Tensor containing the pose quats for all the views in the frame of the reference view 0. (batch_size_per_view * view, 4)
            pose_trans_across_views (torch.Tensor): Tensor containing the pose trans for all the views in the frame of the reference view 0. (batch_size_per_view * view, 3)
            per_sample_cam_input_mask (torch.Tensor): Tensor containing the per sample camera input mask.

        Returns:
            torch.Tensor: A tensor containing the encoded features for all the views.
        """
        # Encode the pose quats
        pose_quats_features_across_views = self.cam_rot_encoder(
            EncoderGlobalRepInput(data=pose_quats_across_views)
        ).features
        # Zero out the pose quat features where the camera input mask is False
        pose_quats_features_across_views = (
            pose_quats_features_across_views * per_sample_cam_input_mask.unsqueeze(-1)
        )

        # Get the metric scale mask for all samples
        # (the input poses are never treated as metric, so the translation scale features are zeroed below)
        device = all_encoder_features_across_views.device
        metric_scale_pose_trans_mask = torch.ones(
            (batch_size_per_view * num_views), dtype=torch.bool, device=device
        )
        for view_idx in range(num_views):
            metric_scale_mask = torch.zeros(
                batch_size_per_view, dtype=torch.bool, device=device
            )
            metric_scale_pose_trans_mask[
                view_idx * batch_size_per_view : (view_idx + 1) * batch_size_per_view
            ] = metric_scale_mask

        # Get the scale norm factor for all the samples and scale the pose translations
        pose_trans_across_views = torch.split(
            pose_trans_across_views, batch_size_per_view, dim=0
        )  # Split into num_views chunks
        pose_trans_across_views = torch.stack(
            pose_trans_across_views, dim=1
        )  # Stack the views along a new dimension (batch_size_per_view, num_views, 3)
        scaled_pose_trans_across_views, pose_trans_norm_factors = (
            normalize_pose_translations(
                pose_trans_across_views, return_norm_factor=True
            )
        )

        # Resize the pose translation back to (batch_size_per_view * num_views, 3) and extend the norm factor to (batch_size_per_view * num_views, 1)
        scaled_pose_trans_across_views = scaled_pose_trans_across_views.unbind(
            dim=1
        )  # Convert back to list of views, where each view has batch_size_per_view tensor
        scaled_pose_trans_across_views = torch.cat(
            scaled_pose_trans_across_views, dim=0
        )  # Concatenate back to (batch_size_per_view * num_views, 3)
        pose_trans_norm_factors_across_views = pose_trans_norm_factors.unsqueeze(
            -1
        ).repeat(num_views, 1)  # (B, ) -> (B * V, 1)

        # Encode the pose trans
        pose_trans_features_across_views = self.cam_trans_encoder(
            EncoderGlobalRepInput(data=scaled_pose_trans_across_views)
        ).features
        # Zero out the pose trans features where the camera input mask is False
        pose_trans_features_across_views = (
            pose_trans_features_across_views * per_sample_cam_input_mask.unsqueeze(-1)
        )

        # Encode the pose translation norm factors using the log scale encoder for pose trans
        log_pose_trans_norm_factors_across_views = torch.log(
            pose_trans_norm_factors_across_views + 1e-8
        )
        pose_trans_scale_features_across_views = self.cam_trans_scale_encoder(
            EncoderGlobalRepInput(data=log_pose_trans_norm_factors_across_views)
        ).features
        # Zero out the pose trans scale features where the camera input mask is False
        pose_trans_scale_features_across_views = (
            pose_trans_scale_features_across_views
            * per_sample_cam_input_mask.unsqueeze(-1)
        )
        # Zero out the pose trans scale features where the metric scale mask is False
        # Scale encoding is only provided for metric scale samples
        pose_trans_scale_features_across_views = (
            pose_trans_scale_features_across_views
            * metric_scale_pose_trans_mask.unsqueeze(-1)
        )

        # Fuse the pose quat features, pose trans features, pose trans scale features and pose trans type PE features with the other encoder features
        all_encoder_features_across_views = (
            all_encoder_features_across_views
            + pose_quats_features_across_views.unsqueeze(-1).unsqueeze(-1)
            + pose_trans_features_across_views.unsqueeze(-1).unsqueeze(-1)
            + pose_trans_scale_features_across_views.unsqueeze(-1).unsqueeze(-1)
        )

        return all_encoder_features_across_views

    def _encode_and_fuse_rgb(
        self,
        views,
        num_views,
        batch_size_per_view,
        all_encoder_features_across_views,
        per_sample_rgb_input_mask,
    ):
        """
        Encode the RGB values for all the views and fuse it with the other encoder features in a single forward pass.

        Args:
            views (List[dict]): List of dictionaries containing the input views' images and instance information.
            num_views (int): Number of views.
            batch_size_per_view (int): Batch size per view.
            all_encoder_features_across_views (torch.Tensor): Tensor containing the encoded features for all N views.
            per_sample_rgb_input_mask (torch.Tensor): Tensor containing the per sample RGB input mask.

        Returns:
            torch.Tensor: A tensor containing the encoded features for all the views.
        """
        # Get the height and width of the images
        _, _, height, width = views[0]["img"].shape

        # Get the RGB values for all the views where info is provided and the RGB input mask is True
        rgb_list = []
        for view_idx in range(num_views):
            per_sample_rgb_input_mask_for_curr_view = (
                per_sample_rgb_input_mask[
                    view_idx * batch_size_per_view : (view_idx + 1)
                    * batch_size_per_view
                ]
            )
            # img is already in [B, C, H, W] format, so we initialize rgb_for_curr_view in the same format
            rgb_for_curr_view = torch.zeros(
                (batch_size_per_view, 3, height, width),  # [B, C, H, W]
                dtype=all_encoder_features_across_views.dtype,
                device=all_encoder_features_across_views.device,
            )
            if (
                "img" in views[view_idx]
                and per_sample_rgb_input_mask_for_curr_view.any()
            ):
                # Use the image directly as RGB input (already in [B, C, H, W] format)
                # No permute needed unlike ray_directions_cam which is [B, H, W, C]
                rgb_for_curr_view[per_sample_rgb_input_mask_for_curr_view] = (
                    views[view_idx]["img"][
                        per_sample_rgb_input_mask_for_curr_view
                    ]
                )
            else:
                per_sample_rgb_input_mask[
                    view_idx * batch_size_per_view : (view_idx + 1)
                    * batch_size_per_view
                ] = False
            rgb_list.append(rgb_for_curr_view)

        # Stack the RGB values for all the views: (B * V, C, H, W)
        # Note: Unlike ray_dirs which needs permute, img is already in [B, C, H, W] format
        rgb = torch.cat(rgb_list, dim=0)  # (B * V, 3, H, W)

        # Encode the RGB values
        rgb_features_across_views = self.rgb_encoder(
            ViTEncoderNonImageInput(data=rgb)
        ).features

        # Fuse the RGB features with the other encoder features (zero out the features where the RGB input mask is False)
        rgb_features_across_views = (
            rgb_features_across_views
            * per_sample_rgb_input_mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        )
        all_encoder_features_across_views = (
            all_encoder_features_across_views + rgb_features_across_views
        )

        return all_encoder_features_across_views

    def _encode_and_fuse_optional_geometric_inputs(
        self, views, all_encoder_features_across_views_list
    ):
        """
        Encode the geometric inputs (ray directions, camera poses) and the RGB input, and fuse them with the image encoder features in a single forward pass.
        Assumes all the input views have the same shape and batch size.

        Args:
            views (List[dict]): List of dictionaries containing the input views' images and instance information.
            all_encoder_features_across_views (List[torch.Tensor]): List of tensors containing the encoded image features for all N views.

        Returns:
            List[torch.Tensor]: A list containing the encoded features for all N views.
        """
        num_views = len(views)
        batch_size_per_view, _, _, _ = views[0]["img"].shape
        device = all_encoder_features_across_views_list[0].device
        dtype = all_encoder_features_across_views_list[0].dtype
        all_encoder_features_across_views = torch.cat(
            all_encoder_features_across_views_list, dim=0
        )

        # Get the overall input mask for all the views (every input is used for every sample)
        overall_geometric_input_mask = torch.ones(
            batch_size_per_view, device=device, dtype=torch.bool
        )
        overall_geometric_input_mask = overall_geometric_input_mask.repeat(num_views)

        # Get the per sample input mask
        # Per sample input mask is in view-major order so that index v*B + b in each mask corresponds to sample b of view v: (B * V)
        per_sample_geometric_input_mask = torch.ones(
            batch_size_per_view * num_views, device=device, dtype=torch.bool
        )
        per_sample_geometric_input_mask = (
            per_sample_geometric_input_mask & overall_geometric_input_mask
        )

        # Get the ray direction input mask
        per_sample_ray_dirs_input_mask = torch.ones(
            batch_size_per_view, device=device, dtype=torch.bool
        )
        per_sample_ray_dirs_input_mask = per_sample_ray_dirs_input_mask.repeat(
            num_views
        )
        per_sample_ray_dirs_input_mask = (
            per_sample_ray_dirs_input_mask & per_sample_geometric_input_mask
        )

        # Get the camera input mask
        per_sample_cam_input_mask = torch.ones(
            batch_size_per_view, device=device, dtype=torch.bool
        )
        per_sample_cam_input_mask = per_sample_cam_input_mask.repeat(num_views)
        per_sample_cam_input_mask = (
            per_sample_cam_input_mask & per_sample_geometric_input_mask
        )

        # Get the RGB input mask
        per_sample_rgb_input_mask = torch.ones(
            batch_size_per_view, device=device, dtype=torch.bool
        )
        per_sample_rgb_input_mask = per_sample_rgb_input_mask.repeat(num_views)
        per_sample_rgb_input_mask = (
            per_sample_rgb_input_mask & per_sample_geometric_input_mask
        )

        # Compute the pose quats and trans for all the non-reference views in the frame of the reference view 0
        # Returned pose quats and trans represent identity pose for views/samples where the camera input mask is False
        pose_quats_across_views, pose_trans_across_views, per_sample_cam_input_mask = (
            self._compute_pose_quats_and_trans_for_across_views_in_ref_view(
                views,
                num_views,
                device,
                dtype,
                batch_size_per_view,
                per_sample_cam_input_mask,
            )
        )

        # Encode the ray directions and fuse with the image encoder features
        all_encoder_features_across_views = self._encode_and_fuse_ray_dirs(
            views,
            num_views,
            batch_size_per_view,
            all_encoder_features_across_views,
            per_sample_ray_dirs_input_mask,
        )

        # Encode the cam quat and trans and fuse with the image encoder features
        all_encoder_features_across_views = self._encode_and_fuse_cam_quats_and_trans(
            views,
            num_views,
            batch_size_per_view,
            all_encoder_features_across_views,
            pose_quats_across_views,
            pose_trans_across_views,
            per_sample_cam_input_mask,
        )

        # Encode the RGB values and fuse with the image encoder features
        all_encoder_features_across_views = self._encode_and_fuse_rgb(
            views,
            num_views,
            batch_size_per_view,
            all_encoder_features_across_views,
            per_sample_rgb_input_mask,
        )

        # Normalize the fused features (permute -> normalize -> permute)
        all_encoder_features_across_views = all_encoder_features_across_views.permute(
            0, 2, 3, 1
        ).contiguous()
        all_encoder_features_across_views = self.fusion_norm_layer(
            all_encoder_features_across_views
        )
        all_encoder_features_across_views = all_encoder_features_across_views.permute(
            0, 3, 1, 2
        ).contiguous()

        # Split the batched views into individual views
        fused_all_encoder_features_across_views = (
            all_encoder_features_across_views.chunk(num_views, dim=0)
        )

        return fused_all_encoder_features_across_views

    def downstream_dense_head(
        self,
        dense_head_inputs: List[torch.Tensor],
        img_shape: Tuple[int, int],
        imgs_for_adapter: torch.Tensor,
    ):
        """
        Run the downstream dense prediction heads

        Args:
            dense_head_inputs: Input features for the DPT heads
            img_shape: Output image shape (H, W)
            imgs_for_adapter: Input images for the image adapters, shape (B*T, C, H, W)

        Returns:
            The dense adaptor output (ray directions, depth, confidence, mask) and the outputs of the Gaussian
            parameter heads after the image adapters, {param_name: tensor (B*T, C, H, W)}.
        """
        dense_head_outputs = self.dense_head(
            PredictionHeadLayeredInput(
                list_features=dense_head_inputs,
                target_output_shape=img_shape,
            )
        )
        dense_final_outputs = self.dense_adaptor(
            AdaptorInput(
                adaptor_feature=dense_head_outputs.decoded_channels,
                output_shape_hw=img_shape,
            )
        )

        # Run the DPT head of every Gaussian parameter
        gs_param_outputs = {}
        for param_name in self.gs_params:
            param_output = self.dense_heads_gs[param_name](
                PredictionHeadLayeredInput(
                    list_features=dense_head_inputs,
                    target_output_shape=img_shape,
                )
            )
            gs_param_outputs[param_name] = param_output.decoded_channels

        # Apply image adapters
        gs_param_outputs = self._apply_image_adapters(
            gs_param_outputs, imgs_for_adapter
        )

        return dense_final_outputs, gs_param_outputs

    def _apply_image_adapters(
        self,
        gs_param_outputs: dict,
        imgs: torch.Tensor,
    ) -> dict:
        """
        Apply image adapters to enhance Gaussian parameters with direct image features.

        Structure:
            for each enabled param:
                img_feat = per_param_input_merger[param](imgs)
                out = output_conv(gs_param_output + img_feat)

        Args:
            gs_param_outputs: Dictionary of Gaussian parameter outputs {param_name: tensor (B*T, C, H, W)}
            imgs: Input images of shape (B*T, C, H, W)

        Returns:
            Enhanced gs_param_outputs dictionary
        """
        for param_name, output_conv in self.image_adapter_output_convs.items():
            input_merger = self.per_param_input_mergers[param_name]

            # Image features of this parameter's input merger
            img_feat = input_merger(imgs)  # (B*T, adapter_hidden_dim, H, W)

            # Get current gs_param output (shape: B*T, adapter_hidden_dim, H, W)
            gs_param_output = gs_param_outputs[param_name]

            # Fuse: gs_param_output + img_feat
            combined_feat = gs_param_output + img_feat

            # Apply output_conv to get final dimension
            enhanced_output = output_conv(combined_feat)

            # Replace with enhanced output
            gs_param_outputs[param_name] = enhanced_output

        return gs_param_outputs

    def downstream_head(
        self,
        dense_head_inputs: List[torch.Tensor],
        scale_head_inputs: torch.Tensor,
        img_shape: Tuple[int, int],
        imgs_for_adapter: torch.Tensor,
    ):
        """
        Run Prediction Heads & Post-Process Outputs

        Args:
            dense_head_inputs: Input features for the dense heads
            scale_head_inputs: Input features for the scale head
            img_shape: Output image shape (H, W)
            imgs_for_adapter: Input images for the image adapters, shape (B*T, C, H, W)
        """
        # Run prediction for all (batch_size * num_views) in one go
        # Dense prediction
        dense_final_outputs, gs_param_outputs = self.downstream_dense_head(
            dense_head_inputs, img_shape, imgs_for_adapter=imgs_for_adapter
        )

        # Pose prediction
        pose_head_outputs = self.pose_head(
            PredictionHeadInput(last_feature=dense_head_inputs[-1])
        )
        pose_final_outputs = self.pose_adaptor(
            AdaptorInput(
                adaptor_feature=pose_head_outputs.decoded_channels,
                output_shape_hw=img_shape,
            )
        )

        # Scale prediction is lightweight, so we can run it in one go
        scale_head_output = self.scale_head(
            PredictionHeadTokenInput(last_feature=scale_head_inputs)
        )
        scale_final_output = self.scale_adaptor(
            AdaptorInput(
                adaptor_feature=scale_head_output.decoded_channels,
                output_shape_hw=img_shape,
            )
        )
        scale_final_output = scale_final_output.value.squeeze(-1)  # (B, 1, 1) -> (B, 1)

        return dense_final_outputs, gs_param_outputs, pose_final_outputs, scale_final_output

    def forward(self, views, use_gt_camera=False):
        """
        Forward pass performing the following operations:
        1. Encodes the N input views (images).
        2. Encodes the geometric inputs (ray directions, camera rotations, camera translations) and the RGB input.
        3. Fuses the encoded features from the N input views and the geometric inputs using addition and normalization.
        4. Information sharing across the encoded features and a scale token using a multi-view attention transformer.
        5. Passes the final features from transformer through the prediction heads.
        6. Decodes the per-pixel 4D Gaussians and returns the processed final outputs for N views.

        Assumption:
        - All the input views and dense geometric inputs have the same image shape.

        Args:
            views (List[dict]): List of dictionaries containing the input views' images and instance information.
                                Each dictionary should contain the following keys:
                                    "img" (tensor): Image tensor of shape (B, C, H, W). Input images must be normalized based on the data norm type of image encoder.
                                    "data_norm_type" (list): [model.encoder.data_norm_type]
                                    "ray_directions_cam" (tensor): Ray directions in the local camera frame. Tensor of shape (B, H, W, 3). Also used to place the Gaussians.
                                Optionally (identity pose and no pose features when missing):
                                    "camera_pose_quats" (tensor): Camera pose quaternions. Tensor of shape (B, 4). Camera pose is opencv (RDF) cam2world transformation.
                                    "camera_pose_trans" (tensor): Camera pose translations. Tensor of shape (B, 3). Camera pose is opencv (RDF) cam2world transformation.
                                With use_gt_camera=True, the cameras that place the Gaussians (in the frame of view 0):
                                    "camera_pose_in_view0_quats" (tensor): Tensor of shape (B, 4).
                                    "camera_pose_in_view0_trans_norm" (tensor): Tensor of shape (B, 3).
            use_gt_camera (bool): Place the Gaussians with the cameras given in the views instead of the predicted
                                  cameras. Default is False.

        Returns:
            List[dict]: A list containing the final outputs for all N views: "pts3d", "pts3d_cam", "ray_directions",
                "depth_along_ray", "cam_trans", "cam_quats", and "conf" / "non_ambiguous_mask" /
                "non_ambiguous_mask_logits" depending on the adaptor type.
            dict: The 4D Gaussians (see decoded_gs_params_v2).
        """
        # Get input shape of the images, number of views, and batch size per view
        batch_size_per_view, _, height, width = views[0]["img"].shape
        img_shape = (int(height), int(width))
        num_views = len(views)

        # Run the image encoder on all the input views
        all_encoder_features_across_views = self._encode_n_views(views)

        # Encode the optional geometric inputs and fuse with the encoded features from the N input views
        # Use high precision to prevent NaN values after layer norm in dense representation encoder (due to high variance in last dim of features)
        with torch.autocast("cuda", enabled=False):
            all_encoder_features_across_views = (
                self._encode_and_fuse_optional_geometric_inputs(
                    views, all_encoder_features_across_views
                )
            )

        # Expand the scale token to match the batch size
        input_scale_token = (
            self.scale_token.unsqueeze(0)
            .unsqueeze(-1)
            .repeat(batch_size_per_view, 1, 1)
        )  # (B, C, 1)

        # Combine all images into view-centric representation
        # Output is a list containing the encoded features for all N views after information sharing.
        info_sharing_input = MultiViewTransformerInput(
            features=all_encoder_features_across_views,
            additional_input_tokens=input_scale_token,
        )
        (
            final_info_sharing_multi_view_feat,
            intermediate_info_sharing_multi_view_feat,
        ) = self.info_sharing(info_sharing_input)

        # Get the list of features for all views (DPT inputs)
        dense_head_inputs = []
        # Stack all the image encoder features for all views
        stacked_encoder_features = torch.cat(
            all_encoder_features_across_views, dim=0
        )
        dense_head_inputs.append(stacked_encoder_features)
        # Stack the first intermediate features for all views
        stacked_intermediate_features_1 = torch.cat(
            intermediate_info_sharing_multi_view_feat[0].features, dim=0
        )
        dense_head_inputs.append(stacked_intermediate_features_1)
        # Stack the second intermediate features for all views
        stacked_intermediate_features_2 = torch.cat(
            intermediate_info_sharing_multi_view_feat[1].features, dim=0
        )
        dense_head_inputs.append(stacked_intermediate_features_2)
        # Stack the last layer features for all views
        stacked_final_features = torch.cat(
            final_info_sharing_multi_view_feat.features, dim=0
        )
        dense_head_inputs.append(stacked_final_features)

        with torch.autocast("cuda", enabled=False):
            # Prepare inputs for the downstream heads
            scale_head_inputs = (
                final_info_sharing_multi_view_feat.additional_token_features
            )

            # Prepare images for the image adapters: stack images from all views (B*T, C, H, W)
            imgs_list = [view["img"] for view in views]
            imgs_for_adapter = torch.cat(imgs_list, dim=0)

            # Run the downstream heads (GAMMA does not use the predicted metric scale)
            dense_final_outputs, gs_param_outputs, pose_final_outputs, scale_final_output = (
                self.downstream_head(
                    dense_head_inputs=dense_head_inputs,
                    scale_head_inputs=scale_head_inputs,
                    img_shape=img_shape,
                    imgs_for_adapter=imgs_for_adapter,
                )
            )

            # Prepare the final scene representation for all views
            # Reshape output dense rep to (B * V, H, W, C)
            output_dense_rep = dense_final_outputs.value.permute(
                0, 2, 3, 1
            ).contiguous()
            # Get the predicted ray directions and depths along rays
            output_ray_directions, output_depth_along_ray = output_dense_rep.split(
                [3, 1], dim=-1
            )
            # Get the predicted camera translations and quaternions
            output_cam_translations, output_cam_quats = (
                pose_final_outputs.value.split([3, 4], dim=-1)
            )
            # Get the predicted pointmaps in world frame and camera frame
            output_pts3d = (
                convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap(
                    output_ray_directions,
                    output_depth_along_ray,
                    output_cam_translations,
                    output_cam_quats,
                )
            )
            output_pts3d_cam = output_ray_directions * output_depth_along_ray
            # Split the predicted quantities back to their respective views
            output_ray_directions_per_view = output_ray_directions.chunk(
                num_views, dim=0
            )
            output_depth_along_ray_per_view = output_depth_along_ray.chunk(
                num_views, dim=0
            )
            output_cam_translations_per_view = output_cam_translations.chunk(
                num_views, dim=0
            )
            output_cam_quats_per_view = output_cam_quats.chunk(num_views, dim=0)
            output_pts3d_per_view = output_pts3d.chunk(num_views, dim=0)
            output_pts3d_cam_per_view = output_pts3d_cam.chunk(num_views, dim=0)
            # Pack the output as a list of dictionaries (not multiplied by the predicted metric scale)
            res = []
            for i in range(num_views):
                res.append(
                    {
                        "pts3d": output_pts3d_per_view[i],
                        "pts3d_cam": output_pts3d_cam_per_view[i],
                        "ray_directions": output_ray_directions_per_view[i],
                        "depth_along_ray": output_depth_along_ray_per_view[i],
                        "cam_trans": output_cam_translations_per_view[i],
                        "cam_quats": output_cam_quats_per_view[i],
                    }
                )

            gs_params = self.decoded_gs_params_v2(gs_param_outputs, views, res, batch_size_per_view, num_views, height, width, use_gt_camera)

            # Get the output confidences for all views (if available) and add them to the result
            if "confidence" in self.scene_rep_type:
                output_confidences = dense_final_outputs.confidence
                # Reshape confidences to (B * V, H, W)
                output_confidences = (
                    output_confidences.permute(0, 2, 3, 1).squeeze(-1).contiguous()
                )
                # Split the predicted confidences back to their respective views
                output_confidences_per_view = output_confidences.chunk(num_views, dim=0)
                # Add the confidences to the result
                for i in range(num_views):
                    res[i]["conf"] = output_confidences_per_view[i]

            # Get the output masks (and logits) for all views (if available) and add them to the result
            if "mask" in self.scene_rep_type:
                # Get the output masks
                output_masks = dense_final_outputs.mask
                # Reshape masks to (B * V, H, W)
                output_masks = output_masks.permute(0, 2, 3, 1).squeeze(-1).contiguous()
                # Threshold the masks at 0.5 to get binary masks (0: ambiguous, 1: non-ambiguous)
                output_masks = output_masks > 0.5
                # Split the predicted masks back to their respective views
                output_masks_per_view = output_masks.chunk(num_views, dim=0)
                # Get the output mask logits (for loss)
                output_mask_logits = dense_final_outputs.logits
                # Reshape mask logits to (B * V, H, W)
                output_mask_logits = (
                    output_mask_logits.permute(0, 2, 3, 1).squeeze(-1).contiguous()
                )
                # Split the predicted mask logits back to their respective views
                output_mask_logits_per_view = output_mask_logits.chunk(num_views, dim=0)
                # Add the masks and logits to the result
                for i in range(num_views):
                    res[i]["non_ambiguous_mask"] = output_masks_per_view[i]
                    res[i]["non_ambiguous_mask_logits"] = output_mask_logits_per_view[i]

        return res, gs_params

    def rescale_predictions(  # noqa: C901
        self,
        opacity=None,
        scale=None,
        rotation=None,
        dxyzt=None,
        ms3=None,
        cov_t=None,
        omega=None,
        rgb=None,
    ):
        """
        Apply activation functions and rescale raw predictions to valid ranges.

        This function transforms raw network outputs into physically meaningful
        parameters for 4D Gaussian splatting. Each parameter is rescaled using
        sigmoid activation and learned biases to ensure valid ranges.

        Args:
            opacity: Raw opacity/alpha predictions
                Shape: [B, T, H, W, 1]
            scale: Raw 3D scale factors for Gaussians
                Shape: [B, T, H, W, 3]
            rotation: Raw rotation quaternions
                Shape: [B, T, H, W, 4]
            dxyzt: Raw spatial-temporal position residuals
                Shape: [B, T, H, W, 4] - (dx, dy, dz, dt)
            ms3: Raw marginal scale parameters for multi-scale modeling
                Shape: [B, T, H, W, 4*ms3_deg] - includes speed components
            cov_t: Raw temporal covariance
                Shape: [B, T, H, W, 1]
            omega: Raw angular velocity
                Shape: [B, T, H, W, 4*omega_deg]
            rgb: Raw RGB color values (optional)
                Shape: [B, T, H, W, 3]

        Returns:
            Tuple of rescaled parameters in same order as inputs,
            with physically valid ranges applied
        """
        # Rescale opacity to valid range [min, max] for transparency control
        if opacity is not None:
            opacity = (opacity + self.opacity_bias).sigmoid() * (
                self.opacity_max - self.opacity_min
            ) + self.opacity_min  # Map to [opacity_min, opacity_max] range

        # Rescale 3D scale factors and convert from radius to standard deviation
        if scale is not None:
            scale = (scale + self.scale_bias).sigmoid() * (
                self.scale_max - self.scale_min
            ) + self.scale_min  # Map to [scale_min, scale_max] range
            scale = radius_to_sigma(scale)  # Convert radius to Gaussian sigma

        # Normalize rotation quaternions to unit length
        if rotation is not None:
            rotation = normalize(rotation)  # Ensure valid unit quaternion

        # Rescale spatial-temporal position residuals
        if dxyzt is not None:
            dxyzt = ((dxyzt + self.dxyzt_bias) * self.dxyzt_mult).sigmoid() * (
                self.dxyzt_max - self.dxyzt_min
            ) + self.dxyzt_min  # Map to small displacement range (e.g., 0.05m)

        # Process marginal scale parameters for multi-scale representation
        if ms3 is not None:
            # Extract degree of marginal scale (number of scale components)
            ms3_deg = ms3.shape[-1] // 4
            # Extract speed components (every 4th element starting from index 3)
            speed = ms3[..., 3::4, None]  # [B, T, H, W, ms3_deg, 1]
            # Reshape spatial components (first 3 of every 4 elements)
            ms3 = torch.cat(
                [ms3[..., None, i * 4 : i * 4 + 3] for i in range(ms3_deg)], dim=-2
            )  # [B, T, H, W, ms3_deg, 3]

            # Rescale speed with sigmoid and apply clamping threshold
            speed = (speed + self.sigmoid_ms3_bias).sigmoid() * (
                self.sigmoid_ms3_max - self.sigmoid_ms3_min
            ) + self.sigmoid_ms3_min
            speed = (speed - self.ms3_clamp).clamp(0)  # Zero out speeds below threshold

            # Apply decay factor to speed based on scale level
            # Higher scale levels get progressively smaller speeds
            speed = torch.cat(
                [speed[..., i : i + 1, :] / self.ms3_deg_downmax_mult**i
                 for i in range(ms3_deg)], dim=-2
            )  # [B, T, H, W, ms3_deg, 1]

            # Apply speed-modulated normalized marginal scales
            ms3 = speed * normalize(ms3[..., :3])  # Normalize and modulate by speed
            ms3 = ms3.reshape(ms3.shape[:-2] + (-1,))  # Flatten to [B, T, H, W, ms3_deg*3]

        # Process temporal covariance for time-varying Gaussians
        if cov_t is not None:
            # Rescale temporal covariance using sigmoid activation
            cov_t = (cov_t + self.cov_t_bias).sigmoid() * (
                self.cov_t_max - self.cov_t_min
            ) + self.cov_t_min  # Map to [cov_t_min, cov_t_max] range
            cov_t = dt_to_cov_t(cov_t)  # Convert temporal difference to covariance

        # Process angular velocity for rotating Gaussians
        if omega is not None:
            # Extract degree of angular velocity (number of rotation components)
            omega_deg = omega.shape[-1] // 4
            # Extract angular speed components (every 4th element)
            speed = omega[..., 3::4, None]  # [B, T, H, W, omega_deg, 1]
            # Reshape angular direction components (first 3 of every 4)
            omega = torch.cat(
                [omega[..., None, i * 4 : i * 4 + 3] for i in range(omega_deg)], dim=-2
            )  # [B, T, H, W, omega_deg, 3]

            # Rescale angular speed with sigmoid activation
            speed = (speed + self.sigmoid_omega_bias).sigmoid() * (
                self.sigmoid_omega_max - self.sigmoid_omega_min
            ) + self.sigmoid_omega_min
            speed = (speed - self.omega_clamp).clamp(0)  # Zero out small angular velocities

            # Apply decay factor to angular speed based on degree
            # Higher degrees get progressively smaller angular velocities
            speed = torch.cat(
                [speed[..., i : i + 1, :] / self.omega_deg_downmax_mult**i
                 for i in range(omega_deg)], dim=-2
            )  # [B, T, H, W, omega_deg, 1]

            # Apply speed-modulated normalized angular velocity
            omega = speed * normalize(omega[..., :3])  # Normalize axis and modulate by speed
            omega = omega.reshape(omega.shape[:-2] + (-1,))  # Flatten to [B, T, H, W, omega_deg*3]

        # Process RGB color values with learned bias and range
        if rgb is not None:
            # Rescale RGB values to valid color range
            rgb = (rgb + self.rgb_bias).sigmoid() * (
                self.rgb_max - self.rgb_min
            ) + self.rgb_min  # Map to [rgb_min, rgb_max] range (typically [0, 1])

        return opacity, scale, rotation, dxyzt, ms3, cov_t, omega, rgb

    def decoded_gs_params_v2(self, gs_param_outputs, views, res, batch_size_per_view, num_views, height, width, use_gt_camera):
        """
        Decode the 4D Gaussians: positions from the predicted depth along the input rays and the cameras
        (predicted, or given in the views if use_gt_camera), other parameters from the Gaussian heads.

        Args:
            gs_param_outputs: Outputs of the Gaussian parameter heads, {param_name: tensor (B*T, C, H, W)}
            views: Input views ("ray_directions_cam"; "camera_pose_in_view0_*" if use_gt_camera)
            res: List of per-view predictions, each a dictionary containing:
                - depth_along_ray: predicted depth
                - cam_trans: predicted camera translation
                - cam_quats: predicted camera quaternion
            batch_size_per_view: Batch size per view
            num_views: Number of views
            height: Image height
            width: Image width
            use_gt_camera: Place the Gaussians with the cameras given in the views

        Returns:
            dict of float32 tensors shaped [B, T, Hg, Wg, C] (magic_num Gaussians kept per patch):
                feature, opacity, scaling, rotation, xyz, t, ms3, cov_t, omega, dxyzt
        """
        # Reshape every Gaussian parameter output from [B*T, C, H, W] to [B, T, H, W, C]
        gs_outputs = {}
        for param_name in self.gs_params:
            param_output = gs_param_outputs[param_name]  # [B*T, C, H, W]
            param_output = param_output.permute(0, 2, 3, 1).contiguous()  # [B*T, H, W, C]
            param_output = param_output.view(num_views, batch_size_per_view, int(height), int(width), -1)
            param_output = param_output.permute(1, 0, 2, 3, 4)  # [B, T, H, W, C]
            gs_outputs[param_name] = param_output

        opacity = gs_outputs["opacity"]
        scale = gs_outputs["scale"]
        rotation = gs_outputs["rotation"]
        dxyzt = gs_outputs["dxyzt"]
        ms3 = gs_outputs["ms3"]
        cov_t = gs_outputs["cov_t"]
        omega = gs_outputs["omega"]
        feat = gs_outputs["rgb"]

        gs_params = {}
        gs_params["feature"] = feat  # [B, T, H, W, C_feat] appearance features
        gs_params["opacity"] = opacity  # [B, T, H, W, 1] opacity/alpha
        gs_params["scaling"] = scale  # [B, T, H, W, 3] 3D scale factors
        gs_params["rotation"] = rotation  # [B, T, H, W, 4] rotation quaternion
        gs_params["ms3"] = ms3  # [B, T, H, W, 4*ms3_deg] marginal scale
        gs_params["cov_t"] = cov_t  # [B, T, H, W, 1] temporal covariance
        gs_params["omega"] = omega  # [B, T, H, W, 4*omega_deg] angular velocity
        gs_params["dxyzt"] = dxyzt  # [B, T, H, W, 4] position residuals

        # Predicted depth along the rays
        depth_list = []
        for view_idx in range(num_views):
            depth_list.append(res[view_idx]["depth_along_ray"])
        output_depth_along_ray = torch.cat(depth_list, dim=0)  # [B*T, H, W, 1]
        output_depth_along_ray = output_depth_along_ray.reshape(num_views, batch_size_per_view, int(height), int(width), 1)
        output_depth_along_ray = output_depth_along_ray.permute(1, 0, 2, 3, 4)  # [B, T, H, W, 1]
        gs_params["depth"] = output_depth_along_ray

        # Input ray directions
        ray_d_list = []
        for view_idx in range(num_views):
            ray_d_list.append(views[view_idx]["ray_directions_cam"])
        ray_d = torch.stack(ray_d_list, dim=1) # [B, T, H, W, 3]
        ray_d = ray_d.view(batch_size_per_view, num_views, int(height), int(width), 3)
        gs_params["ray_d"] = ray_d

        # Timestamps: frame i of the clip is at time i / 24
        device = ray_d.device
        dtype = ray_d.dtype
        ts_values = torch.arange(num_views, device=device, dtype=dtype) / 24.0
        ts = ts_values.view(1, num_views, 1, 1, 1)
        ts = ts.expand(batch_size_per_view, num_views, int(height), int(width), 1)
        gs_params["t"] = ts

        # Keep magic_num Gaussians per patch
        gs_params = self.magic_filter(gs_params)

        depth, opacity, scale, rotation, dxyzt, ms3, cov_t, omega, feat = (
            gs_params["depth"],  # [B, T, H, W, 1] depth along ray
            gs_params["opacity"],  # [B, T, H, W, 1] opacity
            gs_params["scaling"],  # [B, T, H, W, 3] 3D scales
            gs_params["rotation"],  # [B, T, H, W, 4] quaternions
            gs_params["dxyzt"],  # [B, T, H, W, 4] position residuals
            gs_params["ms3"],  # [B, T, H, W, 1] marginal scale
            gs_params["cov_t"],  # [B, T, H, W, 1] temporal covariance
            gs_params["omega"],  # [B, T, H, W, 3] angular velocity
            gs_params["feature"],  # [B, T, H, W, C_feat] appearance
        )
        ray_d = gs_params["ray_d"]

        # Cameras that place the Gaussians: given in the views (use_gt_camera) or predicted
        device = ray_d.device
        dtype = ray_d.dtype

        if use_gt_camera:
            # Cameras given in the views
            cam_trans_list = []
            cam_quats_list = []
            for view_idx in range(num_views):
                missing = [k for k in ("camera_pose_in_view0_trans_norm", "camera_pose_in_view0_quats")
                           if k not in views[view_idx]]
                if missing:
                    raise KeyError(f"use_gt_camera=True needs {missing} in every view (camera of the view in the "
                                   "frame of view 0, translation normalized as in training)")
                cam_trans_list.append(views[view_idx]["camera_pose_in_view0_trans_norm"])
                cam_quats_list.append(views[view_idx]["camera_pose_in_view0_quats"])

            # Stack all camera parameters: [B, T, 3] and [B, T, 4]
            cam_trans = torch.stack(cam_trans_list, dim=1)  # [B, T, 3]
            cam_quats = torch.stack(cam_quats_list, dim=1)  # [B, T, 4]
            cam_trans = cam_trans.reshape(-1, 3)  # [B*T, 3]
            cam_quats = cam_quats.reshape(-1, 4)  # [B*T, 4]
        else:
            # Predicted cameras
            cam_trans_list = []
            cam_quats_list = []
            for view_idx in range(num_views):
                cam_trans_list.append(res[view_idx]["cam_trans"].detach())  # [B, 3]
                cam_quats_list.append(res[view_idx]["cam_quats"].detach())  # [B, 4]

            # Stack to [B, T, 3] and [B, T, 4], then reshape to [B*T, 3] and [B*T, 4]
            cam_trans = torch.stack(cam_trans_list, dim=1)  # [B, T, 3]
            cam_quats = torch.stack(cam_quats_list, dim=1)  # [B, T, 4]
            cam_trans = cam_trans.reshape(-1, 3)  # [B*T, 3]
            cam_quats = cam_quats.reshape(-1, 4)  # [B*T, 4]

        opacity, scale, rotation, dxyzt, ms3, cov_t, omega, feat = self.rescale_predictions(
            opacity=opacity,
            scale=scale,
            rotation=rotation,
            dxyzt=dxyzt,
            ms3=ms3,
            cov_t=cov_t,
            omega=omega,
            rgb=feat,
        )

        B, T, H, W = depth.shape[:4]
        ray_d_flat = ray_d.reshape(B * T, H, W, 3)
        depth_flat = depth.squeeze(-1).reshape(B * T, H, W, 1)

        # Gaussian positions in the world frame from the depth along the rays and the cameras
        gs_xyz = convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap(
            ray_d_flat,
            depth_flat,
            cam_trans,  # [B*T, 3]
            cam_quats,  # [B*T, 4]
        )

        B, H, W, _ = gs_xyz.shape
        ts = gs_params["t"]

        gs_params = {}
        gs_params["feature"] = feat  # [B, T, H, W, C_feat]
        gs_params["opacity"] = opacity  # [B, T, H, W, 1]
        gs_params["scaling"] = scale  # [B, T, H, W, 3]
        gs_params["rotation"] = rotation  # [B, T, H, W, 4]

        # World positions from the depth along the rays
        gs_params["xyz"] = gs_xyz.reshape(batch_size_per_view, num_views, H, W, 3)  # [B, T, H, W, 3] world positions
        gs_params["t"] = ts

        # 4D Gaussian temporal parameters
        gs_params["ms3"] = ms3  # [B, T, H, W, 1] marginal scale
        gs_params["cov_t"] = cov_t  # [B, T, H, W, 1] temporal covariance
        gs_params["omega"] = omega  # [B, T, H, W, 3] angular velocity

        # Apply the spatial-temporal position residuals
        gs_params["dxyzt"] = dxyzt  # [B, T, H, W, 4] position residuals

        if self.perturb_xyz:
            gs_params["xyz"] = gs_params["xyz"] + gs_params["dxyzt"][..., :3]  # [B, T, H, W, 3] perturbed positions
        if self.perturb_t:
            gs_params["t"] = gs_params["t"] + gs_params["dxyzt"][..., 3:]  # [B, T, H, W, 1] perturbed time

        for k in gs_params:
            gs_params[k] = gs_params[k].float()  # Convert to float32

        return gs_params

    def magic_filter(self, gs_params: dict, magic_pattern=None):
        """
        Keep the first ``magic_num`` pixels of ``magic_pattern`` (row offsets, column offsets) in every
        ``patch_size`` patch: each value of ``gs_params`` goes from [B, T, H, W, C] to
        [B, T, (H / Hp) * magic_num, W / Wp, C].
        """
        magic_pattern = (
            magic_pattern if magic_pattern is not None else self.magic_pattern
        )
        Mn = self.magic_num
        magic_pattern = [magic_pattern[0][:Mn], magic_pattern[1][:Mn]]

        Hp, Wp = self.patch_size
        # Downsample gs_params to get the number of points smaller for rendering
        if np.prod([len(m) for m in magic_pattern]) > 1:
            for key in list(gs_params.keys()):
                # Perform magic pattern sampling on the values
                val = gs_params[key]
                val = rearrange(
                    val, "B T (Nh Hp) (Nw Wp) C -> B T Nh Nw Hp Wp C", Hp=Hp, Wp=Wp
                )
                val = val[
                    :, :, :, :, magic_pattern[0], magic_pattern[1], :
                ]  # sample the magic_num pixels of every patch
                val = rearrange(val, "B T Nh Nw X C -> B T (Nh X) Nw C")
                gs_params[key] = val

        return gs_params
