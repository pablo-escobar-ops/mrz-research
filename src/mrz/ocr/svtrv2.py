# Adapted from OpenOCR (https://github.com/Topdu/OpenOCR), Apache License 2.0; see
# third_party/OpenOCR-LICENSE. Source files: openrec/modeling/encoders/svtrv2_lnconv_two33.py,
# openrec/modeling/decoders/rctc_decoder.py, openrec/modeling/common.py.
# Changes: trimmed to the configuration used by the released SVTRv2 T/S/B checkpoints
# (no positional embedding, no last stage, 2-D output); type hints; attention computed with
# ``F.scaled_dot_product_attention`` (same maths, less memory); the RCTC decoder always returns
# logits. Module and parameter names are unchanged so the released checkpoints load as-is.
"""SVTRv2 encoder + RCTC (CTC) decoder.

Paper ref: Du et al., "SVTRv2: CTC Beats Encoder-Decoder Models in Scene Text Recognition"
(2024). Input ``(B, 3, H, W)`` with ``H`` divisible by 8 and ``W`` by 4. Output ``(B, W/4, C)``
logits, one time step per 4 input columns (256 steps for the 1024-wide MRZ input).
"""

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn
from torch.nn.init import kaiming_normal_, ones_, trunc_normal_, zeros_

Size = tuple[int, int]


class DropPath(nn.Module):
    """Stochastic depth: drops the residual branch per sample during training."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask.div_(keep)


def _drop_path(prob: float) -> nn.Module:
    return DropPath(prob) if prob > 0.0 else nn.Identity()


class Mlp(nn.Module):
    """Two-layer feed-forward block."""

    def __init__(self, dim: int, hidden: int, drop: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class Attention(nn.Module):
    """Multi-head self-attention over a token sequence ``(B, N, C)``."""

    def __init__(self, dim: int, num_heads: int, qkv_bias: bool, attn_drop: float = 0.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        drop = self.attn_drop if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop)
        return self.proj(out.transpose(1, 2).reshape(b, n, c))


class GlobalBlock(nn.Module):
    """Encoder transformer block (post-norm, as in SVTRv2)."""

    def __init__(
        self, dim: int, num_heads: int, mlp_ratio: float, drop_path: float, eps: float = 1e-6
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=eps)
        self.mixer = Attention(dim, num_heads, qkv_bias=True)
        self.drop_path = _drop_path(drop_path)
        self.norm2 = nn.LayerNorm(dim, eps=eps)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        x = self.norm1(x + self.drop_path(self.mixer(x)))
        return self.norm2(x + self.drop_path(self.mlp(x)))


class ConvBlock(nn.Module):
    """Local mixing block: grouped 3x3 convolutions + MLP, on a ``(B, C, H, W)`` map."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float,
        drop_path: float,
        num_conv: int,
        kernel_size: int = 3,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=eps)
        self.mixer = nn.Sequential(
            *[
                nn.Conv2d(dim, dim, kernel_size, 1, kernel_size // 2, groups=num_heads)
                for _ in range(num_conv)
            ]
        )
        self.drop_path = _drop_path(drop_path)
        self.norm2 = nn.LayerNorm(dim, eps=eps)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        c, h, w = x.shape[1:]
        x = x + self.drop_path(self.mixer(x))
        x = self.norm1(x.flatten(2).transpose(1, 2))
        x = self.norm2(x + self.drop_path(self.mlp(x)))
        return x.transpose(1, 2).reshape(-1, c, h, w)


class FlattenTranspose(nn.Module):
    """``(B, C, H, W)`` -> ``(B, H*W, C)``."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return x.flatten(2).transpose(1, 2)


class SubSample2D(nn.Module):
    """Strided conv + LayerNorm on a 2-D map."""

    def __init__(self, in_channels: int, out_channels: int, stride: Sequence[int]) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, (stride[0], stride[1]), 1)
        self.norm = nn.LayerNorm(out_channels)

    def forward(self, x: torch.Tensor, size: Size) -> tuple[torch.Tensor, Size]:  # noqa: D102
        x = self.conv(x)
        c, h, w = x.shape[1:]
        x = self.norm(x.flatten(2).transpose(1, 2))
        return x.transpose(1, 2).reshape(-1, c, h, w), (h, w)


class SubSample1D(nn.Module):
    """Strided conv + LayerNorm on a token sequence (reshaped to 2-D for the conv)."""

    def __init__(self, in_channels: int, out_channels: int, stride: Sequence[int]) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, (stride[0], stride[1]), 1)
        self.norm = nn.LayerNorm(out_channels)

    def forward(self, x: torch.Tensor, size: Size) -> tuple[torch.Tensor, Size]:  # noqa: D102
        c = x.shape[-1]
        x = self.conv(x.transpose(1, 2).reshape(-1, c, size[0], size[1]))
        h, w = x.shape[2:]
        return self.norm(x.flatten(2).transpose(1, 2)), (h, w)


class SVTRStage(nn.Module):
    """One encoder stage: a stack of conv/global blocks followed by an optional sub-sampling."""

    def __init__(
        self,
        dim: int,
        out_dim: int,
        mixer: Sequence[str],
        num_heads: int,
        mlp_ratio: float,
        drop_path: Sequence[float],
        num_conv: Sequence[int],
        sub_k: Sequence[int] | None,
    ) -> None:
        super().__init__()
        self.blocks = nn.Sequential()
        for i, kind in enumerate(mixer):
            if kind == "Conv":
                self.blocks.append(
                    ConvBlock(dim, num_heads, mlp_ratio, float(drop_path[i]), num_conv[i])
                )
                continue
            if kind == "FGlobal":  # first global block: switch from 2-D map to tokens
                self.blocks.append(FlattenTranspose())
            elif kind != "Global":
                raise ValueError(f"unsupported mixer {kind!r}")
            self.blocks.append(GlobalBlock(dim, num_heads, mlp_ratio, float(drop_path[i])))
        self.downsample: nn.Module | None = None
        if sub_k is not None:
            cls = SubSample2D if mixer[-1] == "Conv" else SubSample1D
            self.downsample = cls(dim, out_dim, sub_k)

    def forward(self, x: torch.Tensor, size: Size) -> tuple[torch.Tensor, Size]:  # noqa: D102
        x = self.blocks(x)
        if self.downsample is not None:
            x, size = self.downsample(x, size)
        return x, size


class ConvBNLayer(nn.Module):
    """Conv + BatchNorm + GELU."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, 2, 1, bias=False)
        self.norm = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.act(self.norm(self.conv(x)))


class POPatchEmbed(nn.Module):
    """Two stride-2 convs: 4x down-sampling patch embedding."""

    def __init__(self, in_channels: int, embed_dim: int) -> None:
        super().__init__()
        self.patch_embed = nn.Sequential(
            ConvBNLayer(in_channels, embed_dim // 2), ConvBNLayer(embed_dim // 2, embed_dim)
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, Size]:  # noqa: D102
        h, w = x.shape[2:]
        return self.patch_embed(x), (h // 4, w // 4)


class SVTRv2Encoder(nn.Module):
    """SVTRv2 visual encoder (OpenOCR ``SVTRv2LNConvTwo33`` with ``feat2d=True``)."""

    def __init__(
        self,
        dims: Sequence[int],
        depths: Sequence[int],
        num_heads: Sequence[int],
        mixer: Sequence[Sequence[str]],
        sub_k: Sequence[Sequence[int]],
        in_channels: int = 3,
        mlp_ratio: float = 4.0,
        drop_path_rate: float = 0.1,
    ) -> None:
        super().__init__()
        if not len(dims) == len(depths) == len(num_heads) == len(mixer):
            raise ValueError("dims, depths, num_heads and mixer must have the same length")
        self.out_channels = dims[-1]
        self.pope = POPatchEmbed(in_channels, dims[0])
        rates = np.linspace(0, drop_path_rate, sum(depths)).tolist()
        # Every conv block of the released T/S/B configs has 2 convs (OpenOCR ``num_convs``).
        num_convs = [[2] * len(m) for m in mixer]
        self.stages = nn.ModuleList()
        for i, depth in enumerate(depths):
            last = i == len(depths) - 1
            self.stages.append(
                SVTRStage(
                    dim=dims[i],
                    out_dim=0 if last else dims[i + 1],
                    mixer=mixer[i],
                    num_heads=num_heads[i],
                    mlp_ratio=mlp_ratio,
                    drop_path=rates[sum(depths[:i]) : sum(depths[:i]) + depth],
                    num_conv=num_convs[i],
                    sub_k=None if last else sub_k[i],
                )
            )
        self.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, 3, H, W)`` -> ``(B, C, H/8, W/4)`` feature map."""
        x, size = self.pope(x)
        for stage in self.stages:
            x, size = stage(x, size)
        if x.ndim == 3:  # tokens -> 2-D map (OpenOCR ``Feat2D``)
            x = x.transpose(1, 2).reshape(x.shape[0], -1, size[0], size[1])
        return x


class PreNormBlock(nn.Module):
    """Transformer block with pre-norm (OpenOCR ``common.Block``), used by the RCTC decoder."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads, qkv_bias=False)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class RCTCDecoder(nn.Module):
    """CTC head with a learned vertical attention pooling (SVTRv2 feature rearrangement)."""

    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.char_token = nn.Parameter(torch.zeros(1, 1, in_channels))
        trunc_normal_(self.char_token, mean=0, std=0.02)
        self.fc = nn.Linear(in_channels, num_classes)
        self.fc_kv = nn.Linear(in_channels, 2 * in_channels)
        self.w_atten_block = PreNormBlock(in_channels, num_heads=in_channels // 32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, C, H, W)`` feature map -> ``(B, W, num_classes)`` logits."""
        b, c, h, w = x.shape
        rows = x.permute(0, 2, 3, 1).reshape(-1, w, c)
        x = self.w_atten_block(rows).reshape(b, h, w, c).permute(0, 3, 1, 2)
        kv = self.fc_kv(x.flatten(2).transpose(1, 2)).reshape(b, h * w, 2, c).permute(2, 0, 3, 1)
        keys, values = kv.unbind(0)  # (B, C, H*W)
        attn = (self.char_token.expand(b, -1, -1) @ keys).reshape(b, 1, h, w)
        attn = F.softmax(attn, dim=2).permute(0, 3, 1, 2)  # (B, W, 1, H): weights over rows
        feats = (attn @ values.reshape(b, c, h, w).permute(0, 3, 2, 1)).squeeze(2)  # (B, W, C)
        return self.fc(feats)


def _init_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        trunc_normal_(module.weight, mean=0, std=0.02)
        if module.bias is not None:
            zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        zeros_(module.bias)
        ones_(module.weight)
    elif isinstance(module, nn.Conv2d):
        kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
