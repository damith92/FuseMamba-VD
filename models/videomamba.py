"""VideoMamba and FuseMamba-VD models.

This module keeps the original VideoMamba single-branch builders and adds
FuseMamba-VD, a dual-branch VideoMamba model with gated class-token fusion.
The state-dict attribute names ``model_1``, ``model_2`` and ``balance_layers``
are intentionally retained for compatibility with checkpoints trained with the
research code.
"""

import math
import os
import inspect
from functools import partial
from typing import Iterable, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
from einops import rearrange
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from timm.models.registry import register_model
from timm.models.vision_transformer import _cfg, _load_weights
from torch import Tensor

try:
    from mamba_ssm.modules.mamba_simple import Mamba
except ImportError as exc:  # pragma: no cover - dependency is installed separately
    raise ImportError(
        "FuseMamba-VD requires the OpenGVLab/VideoMamba mamba fork. "
        "Install it with: bash scripts/install_videomamba_mamba.sh"
    ) from exc

if "bimamba" not in inspect.signature(Mamba.__init__).parameters:
    raise ImportError(
        "The installed mamba_ssm package does not support Mamba(..., bimamba=...). "
        "Do not use the PyPI mamba-ssm package for FuseMamba-VD; install the "
        "OpenGVLab/VideoMamba fork with: bash scripts/install_videomamba_mamba.sh"
    )

try:  # VideoMamba mamba releases have used both module paths.
    from mamba_ssm.ops.triton.layernorm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:  # pragma: no cover - version compatibility path
    try:
        from mamba_ssm.ops.triton.layer_norm import RMSNorm, layer_norm_fn, rms_norm_fn
    except ImportError:  # pragma: no cover
        RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None


MODEL_PATH = os.environ.get("VIDEO_MAMBA_MODEL_DIR", "pretrained")
_MODELS = {
    "videomamba_t16_in1k": os.path.join(MODEL_PATH, "videomamba_t16_in1k_res224.pth"),
    "videomamba_s16_in1k": os.path.join(MODEL_PATH, "videomamba_s16_in1k_res224.pth"),
    "videomamba_m16_in1k": os.path.join(MODEL_PATH, "videomamba_m16_in1k_res224.pth"),
}


class MambaEncoderBlock(nn.Module):
    """A bidirectional Mamba block with residual connection and normalization."""

    def __init__(
        self,
        dim: int,
        mixer_cls,
        norm_cls=nn.LayerNorm,
        fused_add_norm: bool = False,
        residual_in_fp32: bool = False,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.mixer = mixer_cls(dim)
        self.norm = norm_cls(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        if self.fused_add_norm:
            if RMSNorm is None:
                raise ImportError("RMSNorm import failed; install the OpenGVLab/VideoMamba mamba fork or set fused_add_norm=False.")
            if not isinstance(self.norm, (nn.LayerNorm, RMSNorm)):
                raise TypeError("Only LayerNorm and RMSNorm support fused_add_norm.")

    def forward(
        self,
        hidden_states: Tensor,
        residual: Optional[Tensor] = None,
        inference_params=None,
        use_checkpoint: bool = False,
    ):
        if not self.fused_add_norm:
            residual = residual + self.drop_path(hidden_states) if residual is not None else hidden_states
            hidden_states = self.norm(residual.to(dtype=self.norm.weight.dtype))
            if self.residual_in_fp32:
                residual = residual.to(torch.float32)
        else:
            fused_add_norm_fn = rms_norm_fn if isinstance(self.norm, RMSNorm) else layer_norm_fn
            hidden_states, residual = fused_add_norm_fn(
                hidden_states if residual is None else self.drop_path(hidden_states),
                self.norm.weight,
                self.norm.bias,
                residual=residual,
                prenorm=True,
                residual_in_fp32=self.residual_in_fp32,
                eps=self.norm.eps,
            )
        if use_checkpoint:
            hidden_states = checkpoint.checkpoint(self.mixer, hidden_states, inference_params, use_reentrant=False)
        else:
            hidden_states = self.mixer(hidden_states, inference_params=inference_params)
        return hidden_states, residual

    def allocate_inference_cache(self, batch_size: int, max_seqlen: int, dtype=None, **kwargs):
        return self.mixer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)


def create_mamba_block(
    d_model: int,
    ssm_cfg=None,
    norm_epsilon: float = 1e-5,
    drop_path: float = 0.0,
    rms_norm: bool = True,
    residual_in_fp32: bool = True,
    fused_add_norm: bool = True,
    layer_idx: Optional[int] = None,
    bimamba: bool = True,
    device=None,
    dtype=None,
):
    factory_kwargs = {"device": device, "dtype": dtype}
    ssm_cfg = {} if ssm_cfg is None else ssm_cfg
    mixer_cls = partial(Mamba, layer_idx=layer_idx, bimamba=bimamba, **ssm_cfg, **factory_kwargs)
    norm_cls = partial(nn.LayerNorm if not rms_norm else RMSNorm, eps=norm_epsilon)
    block = MambaEncoderBlock(
        d_model,
        mixer_cls,
        norm_cls=norm_cls,
        drop_path=drop_path,
        fused_add_norm=fused_add_norm,
        residual_in_fp32=residual_in_fp32,
    )
    block.layer_idx = layer_idx
    return block


# Backward-compatible alias for older import paths.
Block = MambaEncoderBlock
create_block = create_mamba_block


def _init_weights(
    module,
    n_layer: int,
    initializer_range: float = 0.02,
    rescale_prenorm_residual: bool = True,
    n_residuals_per_layer: int = 1,
):
    if isinstance(module, nn.Linear):
        if module.bias is not None and not getattr(module.bias, "_no_reinit", False):
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=initializer_range)

    if rescale_prenorm_residual:
        for name, param in module.named_parameters():
            if name in ["out_proj.weight", "fc2.weight"]:
                nn.init.kaiming_uniform_(param, a=math.sqrt(5))
                with torch.no_grad():
                    param /= math.sqrt(n_residuals_per_layer * n_layer)


def segm_init_weights(module):
    if isinstance(module, nn.Linear):
        trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)
    elif isinstance(module, (nn.LayerNorm,)):
        nn.init.constant_(module.bias, 0)
        nn.init.constant_(module.weight, 1.0)


class PatchEmbed(nn.Module):
    """Video to patch embedding using a 3D convolution."""

    def __init__(self, img_size=224, patch_size=16, kernel_size=1, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.tubelet_size = kernel_size
        self.proj = nn.Conv3d(
            in_chans,
            embed_dim,
            kernel_size=(kernel_size, patch_size[0], patch_size[1]),
            stride=(kernel_size, patch_size[0], patch_size[1]),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x)


class VisionMamba(nn.Module):
    """Single-branch VideoMamba classifier/backbone.

    Args:
        return_cls_sequence: if True, ``forward`` returns the CLS token after
            every Mamba block. FuseMamba-VD uses this for the spatial branch.
    """

    def __init__(
        self,
        img_size=224,
        patch_size=16,
        depth=24,
        embed_dim=192,
        channels=3,
        num_classes=1000,
        drop_rate=0.0,
        drop_path_rate=0.1,
        ssm_cfg=None,
        norm_epsilon=1e-5,
        initializer_cfg=None,
        fused_add_norm=True,
        rms_norm=True,
        residual_in_fp32=True,
        bimamba=True,
        kernel_size=1,
        num_frames=8,
        fc_drop_rate=0.0,
        device=None,
        dtype=None,
        use_checkpoint=False,
        checkpoint_num=0,
        return_cls_sequence=False,
        verbose=False,
    ):
        super().__init__()
        if fused_add_norm and RMSNorm is None:
            raise ImportError("fused_add_norm=True requires the OpenGVLab/VideoMamba mamba Triton RMSNorm. Install it with scripts/install_videomamba_mamba.sh or set fused_add_norm=False.")
        factory_kwargs = {"device": device, "dtype": dtype}
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.use_checkpoint = use_checkpoint
        self.checkpoint_num = checkpoint_num
        self.return_cls_sequence = return_cls_sequence
        if verbose:
            print(f"Use checkpoint: {use_checkpoint}")
            print(f"Checkpoint number: {checkpoint_num}")

        self.num_classes = num_classes
        self.d_model = self.num_features = self.embed_dim = embed_dim
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            kernel_size=kernel_size,
            in_chans=channels,
            embed_dim=embed_dim,
        )
        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, self.embed_dim))
        self.temporal_pos_embedding = nn.Parameter(torch.zeros(1, num_frames // kernel_size, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)
        self.head_drop = nn.Dropout(fc_drop_rate) if fc_drop_rate > 0 else nn.Identity()
        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        inter_dpr = [0.0] + dpr
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity()
        self.layers = nn.ModuleList(
            [
                create_mamba_block(
                    embed_dim,
                    ssm_cfg=ssm_cfg,
                    norm_epsilon=norm_epsilon,
                    rms_norm=rms_norm,
                    residual_in_fp32=residual_in_fp32,
                    fused_add_norm=fused_add_norm,
                    layer_idx=i,
                    bimamba=bimamba,
                    drop_path=inter_dpr[i],
                    **factory_kwargs,
                )
                for i in range(depth)
            ]
        )
        self.norm_f = (nn.LayerNorm if not rms_norm else RMSNorm)(embed_dim, eps=norm_epsilon, **factory_kwargs)

        self.apply(segm_init_weights)
        self.head.apply(segm_init_weights)
        trunc_normal_(self.pos_embed, std=0.02)
        self.apply(partial(_init_weights, n_layer=depth, **(initializer_cfg if initializer_cfg is not None else {})))

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return {i: layer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs) for i, layer in enumerate(self.layers)}

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"pos_embed", "cls_token", "temporal_pos_embedding"}

    def get_num_layers(self):
        return len(self.layers)

    @torch.jit.ignore()
    def load_pretrained(self, checkpoint_path, prefix=""):
        _load_weights(self, checkpoint_path, prefix)

    def _tokens_from_video(self, x: Tensor, temporal_first_scan: bool) -> Tensor:
        x = self.patch_embed(x)
        batch_size, channels, frames, height, width = x.shape
        x = x.permute(0, 2, 3, 4, 1).reshape(batch_size * frames, height * width, channels)

        cls_token = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = x + self.pos_embed

        cls_tokens = x[:batch_size, :1, :]
        x = x[:, 1:]
        x = rearrange(x, "(b t) n c -> (b n) t c", b=batch_size, t=frames)
        x = x + self.temporal_pos_embedding
        if temporal_first_scan:
            x = rearrange(x, "(b n) t c -> b (n t) c", b=batch_size, t=frames)
        else:
            x = rearrange(x, "(b n) t c -> b (t n) c", b=batch_size, t=frames)
        x = torch.cat((cls_tokens, x), dim=1)
        return self.pos_drop(x)

    def extract_features(
        self,
        x: Tensor,
        temporal_first_scan: bool = False,
        fusion_cls_tokens: Optional[Sequence[Tensor]] = None,
        fusion_gates: Optional[Sequence[Tensor]] = None,
        inference_params=None,
        return_all_cls_tokens: Optional[bool] = None,
    ):
        if return_all_cls_tokens is None:
            return_all_cls_tokens = self.return_cls_sequence

        hidden_states = self._tokens_from_video(x, temporal_first_scan=temporal_first_scan)
        residual = None
        cls_tokens_per_layer: List[Tensor] = []

        for idx, layer in enumerate(self.layers):
            if idx > 0 and fusion_cls_tokens is not None and fusion_gates is not None:
                gate = fusion_gates[idx - 1].to(device=hidden_states.device, dtype=hidden_states.dtype)
                source_cls = fusion_cls_tokens[idx - 1].to(device=hidden_states.device, dtype=hidden_states.dtype)
                hidden_states[:, 0, :] = gate * hidden_states[:, 0, :].clone() + (1.0 - gate) * source_cls

            hidden_states, residual = layer(
                hidden_states,
                residual,
                inference_params=inference_params,
                use_checkpoint=self.use_checkpoint and idx < self.checkpoint_num,
            )
            if return_all_cls_tokens:
                cls_tokens_per_layer.append(hidden_states[:, 0, :])

        if not self.fused_add_norm:
            residual = hidden_states if residual is None else residual + self.drop_path(hidden_states)
            hidden_states = self.norm_f(residual.to(dtype=self.norm_f.weight.dtype))
        else:
            fused_add_norm_fn = rms_norm_fn if isinstance(self.norm_f, RMSNorm) else layer_norm_fn
            hidden_states = fused_add_norm_fn(
                self.drop_path(hidden_states),
                self.norm_f.weight,
                self.norm_f.bias,
                eps=self.norm_f.eps,
                residual=residual,
                prenorm=False,
                residual_in_fp32=self.residual_in_fp32,
            )

        final_cls = hidden_states[:, 0, :]
        if return_all_cls_tokens:
            if cls_tokens_per_layer:
                cls_tokens_per_layer[-1] = final_cls
            return cls_tokens_per_layer
        return final_cls

    def forward(self, x: Tensor, inference_params=None):
        features = self.extract_features(x, inference_params=inference_params)
        if isinstance(features, list):
            return features
        return self.head(self.head_drop(features))


class FuseMambaVD(nn.Module):
    """Dual-branch VideoMamba with gated class-token fusion.

    ``model_1`` is the spatial-first branch. ``model_2`` is the temporal-first
    branch. The class-token gates fuse the spatial branch into the temporal
    branch before each corresponding temporal Mamba block.
    """

    def __init__(self, model_1: VisionMamba, model_2: VisionMamba, num_classes: int = 2, fc_drop_rate: float = 0.5):
        super().__init__()
        if model_1.num_features != model_2.num_features:
            raise ValueError("FuseMambaVD requires branches with the same hidden dimension.")
        if model_1.get_num_layers() != model_2.get_num_layers():
            raise ValueError("FuseMambaVD requires branches with the same depth.")
        # Keep these names for old checkpoint compatibility.
        self.model_1 = model_1
        self.model_2 = model_2
        self.num_classes = num_classes
        self.num_features = model_1.num_features + model_2.num_features
        self.head_drop = nn.Dropout(fc_drop_rate) if fc_drop_rate > 0 else nn.Identity()
        self.head = nn.Linear(self.num_features, self.num_classes) if self.num_classes > 0 else nn.Identity()
        self.head.apply(segm_init_weights)
        self.balance_layers = nn.ParameterList(
            [nn.Parameter(torch.zeros(model_1.num_features)) for _ in range(model_1.get_num_layers() - 1)]
        )
        self.sigmoid = nn.Sigmoid()

    @property
    def spatial_branch(self):
        return self.model_1

    @property
    def temporal_branch(self):
        return self.model_2

    @torch.jit.ignore
    def no_weight_decay(self):
        skip = set()
        for prefix, branch in (("model_1", self.model_1), ("model_2", self.model_2)):
            skip.update({f"{prefix}.{name}" for name in branch.no_weight_decay()})
        return skip

    def get_num_layers(self):
        return self.model_1.get_num_layers()

    def forward(self, x: Tensor, x_temporal: Optional[Tensor] = None, inference_params=None):
        if x_temporal is None:
            x_temporal = x
        spatial_cls_tokens = self.model_1.extract_features(
            x,
            temporal_first_scan=False,
            inference_params=inference_params,
            return_all_cls_tokens=True,
        )
        spatial_final_cls = spatial_cls_tokens[-1]
        gates = [self.sigmoid(layer_gate) for layer_gate in self.balance_layers]
        temporal_final_cls = self.model_2.extract_features(
            x_temporal,
            temporal_first_scan=True,
            fusion_cls_tokens=spatial_cls_tokens[:-1],
            fusion_gates=gates,
            inference_params=inference_params,
            return_all_cls_tokens=False,
        )
        logits = torch.cat((spatial_final_cls, temporal_final_cls), dim=1)
        return self.head(self.head_drop(logits))


def inflate_weight(weight_2d, time_dim, center=True):
    if center:
        weight_3d = torch.zeros(*weight_2d.shape)
        weight_3d = weight_3d.unsqueeze(2).repeat(1, 1, time_dim, 1, 1)
        weight_3d[:, :, time_dim // 2, :, :] = weight_2d
    else:
        weight_3d = weight_2d.unsqueeze(2).repeat(1, 1, time_dim, 1, 1)
        weight_3d = weight_3d / time_dim
    return weight_3d


def _select_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("model", "module", "state_dict"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
    return checkpoint


def load_state_dict(model, state_dict, center=True):
    state_dict = _select_state_dict(state_dict).copy()
    state_dict_3d = model.state_dict()
    for key in list(state_dict.keys()):
        if key in state_dict_3d and state_dict[key].shape != state_dict_3d[key].shape:
            if len(state_dict_3d[key].shape) <= 3:
                print(f"Ignore shape mismatch: {key}")
                state_dict.pop(key)
                continue
            print(f"Inflate: {key}, {state_dict[key].shape} => {state_dict_3d[key].shape}")
            time_dim = state_dict_3d[key].shape[2]
            state_dict[key] = inflate_weight(state_dict[key], time_dim, center=center)
    for key in ("head.weight", "head.bias"):
        if key in state_dict and key in state_dict_3d and state_dict[key].shape != state_dict_3d[key].shape:
            state_dict.pop(key)
    msg = model.load_state_dict(state_dict, strict=False)
    print(msg)


def _load_pretrained_if_available(model, checkpoint_path: str, center: bool = True):
    if checkpoint_path and os.path.isfile(checkpoint_path):
        print(f"Loading pretrained weights from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        load_state_dict(model, checkpoint, center=center)
    else:
        print(f"Pretrained checkpoint not found: {checkpoint_path}. Model will be randomly initialized.")


def _build_videomamba_variant(embed_dim: int, depth: int, pretrained: bool, checkpoint_key: str, **kwargs):
    model = VisionMamba(
        patch_size=16,
        embed_dim=embed_dim,
        depth=depth,
        rms_norm=True,
        residual_in_fp32=True,
        fused_add_norm=True,
        **kwargs,
    )
    model.default_cfg = _cfg()
    if pretrained:
        _load_pretrained_if_available(model, _MODELS[checkpoint_key], center=True)
    return model


@register_model
def videomamba_tiny(pretrained=False, **kwargs):
    return _build_videomamba_variant(192, 24, pretrained, "videomamba_t16_in1k", **kwargs)


@register_model
def videomamba_small(pretrained=False, **kwargs):
    return _build_videomamba_variant(384, 24, pretrained, "videomamba_s16_in1k", **kwargs)


@register_model
def videomamba_middle(pretrained=False, **kwargs):
    return _build_videomamba_variant(576, 32, pretrained, "videomamba_m16_in1k", **kwargs)


def _make_fusemamba_vd(embed_dim: int, depth: int, pretrained=False, branch_checkpoint_key: str = "videomamba_m16_in1k", **kwargs):
    num_classes = kwargs.get("num_classes", 2)
    fc_drop_rate = kwargs.get("fc_drop_rate", 0.5)
    branch_kwargs = dict(kwargs)
    branch_kwargs["fc_drop_rate"] = 0.0
    spatial_branch = VisionMamba(
        patch_size=16,
        embed_dim=embed_dim,
        depth=depth,
        rms_norm=True,
        residual_in_fp32=True,
        fused_add_norm=True,
        return_cls_sequence=False,
        **branch_kwargs,
    )
    temporal_branch = VisionMamba(
        patch_size=16,
        embed_dim=embed_dim,
        depth=depth,
        rms_norm=True,
        residual_in_fp32=True,
        fused_add_norm=True,
        return_cls_sequence=False,
        **branch_kwargs,
    )
    if pretrained:
        checkpoint_path = _MODELS.get(branch_checkpoint_key, "")
        _load_pretrained_if_available(spatial_branch, checkpoint_path, center=True)
        _load_pretrained_if_available(temporal_branch, checkpoint_path, center=True)
    model = FuseMambaVD(spatial_branch, temporal_branch, num_classes=num_classes, fc_drop_rate=fc_drop_rate)
    model.default_cfg = _cfg()
    return model


@register_model
def fusemamba_vd_middle(pretrained=False, **kwargs):
    """FuseMamba-VD with VideoMamba-Middle branches (32 layers, width 576)."""
    return _make_fusemamba_vd(576, 32, pretrained=pretrained, branch_checkpoint_key="videomamba_m16_in1k", **kwargs)


@register_model
def fusemamba_vd_small(pretrained=False, **kwargs):
    """Smaller FuseMamba-VD variant with VideoMamba-Small branches."""
    return _make_fusemamba_vd(384, 24, pretrained=pretrained, branch_checkpoint_key="videomamba_s16_in1k", **kwargs)


@register_model
def videomamba_slowfast(pretrained=False, **kwargs):
    """Backward-compatible factory name for older checkpoints/scripts."""
    return fusemamba_vd_middle(pretrained=pretrained, **kwargs)


# Backward-compatible class alias for older imports.
SlowFastMamba = FuseMambaVD


if __name__ == "__main__":
    import numpy as np
    from fvcore.nn import FlopCountAnalysis, flop_count_table

    seed = 4217
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    frames = 64
    image_size = 224
    model = fusemamba_vd_middle(pretrained=False, num_frames=frames, num_classes=2, fc_drop_rate=0.5).cuda()
    sample = torch.rand(1, 3, frames, image_size, image_size).cuda()
    flops = FlopCountAnalysis(model, sample)
    print(flop_count_table(flops, max_depth=1))
