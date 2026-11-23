"""Compact Restormer-style model for AstroRecoverAI HAGS restoration.

This is a small, four-level adaptation of Restormer for 256x256 HAGS patches
and the [Y, R, V] -> X contract. It preserves the defining MDTA and GDFN
modules and the hierarchical encoder-decoder, but deliberately uses a much
smaller width/block schedule than the full CVPR 2022 benchmark model.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn


class LayerNorm2d(nn.Module):
    """Channel-wise layer normalization for NCHW feature maps."""

    def __init__(self, channels: int, norm_type: str = "WithBias", eps: float = 1e-5) -> None:
        super().__init__()
        normalized = norm_type.strip().lower().replace("_", "")
        if normalized not in {"withbias", "biasfree"}:
            raise ValueError("norm_type must be 'WithBias' or 'BiasFree'")
        self.with_bias = normalized == "withbias"
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels)) if self.with_bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize channels independently at every spatial location.
        y = x.permute(0, 2, 3, 1)
        variance = y.var(dim=-1, keepdim=True, unbiased=False)
        if self.with_bias:
            mean = y.mean(dim=-1, keepdim=True)
            y = (y - mean) * torch.rsqrt(variance + self.eps)
            y = y * self.weight + self.bias
        else:
            y = y * torch.rsqrt(variance + self.eps) * self.weight
        return y.permute(0, 3, 1, 2).contiguous()


class MDTA(nn.Module):
    """Multi-DConv Head Transposed Attention (attention across channels)."""

    def __init__(self, channels: int, heads: int, bias: bool = True) -> None:
        super().__init__()
        if heads < 1 or channels % heads != 0:
            raise ValueError(f"channels={channels} must be divisible by heads={heads}")
        self.channels = int(channels)
        self.heads = int(heads)
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(
            channels * 3,
            channels * 3,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=channels * 3,
            bias=bias,
        )
        self.project_out = nn.Conv2d(channels, channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        head_dim = channels // self.heads
        q = q.reshape(batch, self.heads, head_dim, height * width)
        k = k.reshape(batch, self.heads, head_dim, height * width)
        v = v.reshape(batch, self.heads, head_dim, height * width)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attention = torch.matmul(q, k.transpose(-2, -1)) * self.temperature
        attention = attention.softmax(dim=-1)
        out = torch.matmul(attention, v)
        out = out.reshape(batch, channels, height, width)
        return self.project_out(out)


class GDFN(nn.Module):
    """Gated-DConv Feed-Forward Network."""

    def __init__(self, channels: int, expansion_factor: float = 2.0, bias: bool = True) -> None:
        super().__init__()
        hidden = max(2, int(channels * expansion_factor))
        self.project_in = nn.Conv2d(channels, hidden * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(
            hidden * 2,
            hidden * 2,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=hidden * 2,
            bias=bias,
        )
        self.project_out = nn.Conv2d(hidden, channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.project_in(x)
        x = self.dwconv(x)
        x1, x2 = x.chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class TransformerBlock(nn.Module):
    """Restormer transformer block: MDTA followed by GDFN with residuals."""

    def __init__(
        self,
        channels: int,
        heads: int,
        ffn_expansion_factor: float = 2.0,
        bias: bool = True,
        norm_type: str = "WithBias",
    ) -> None:
        super().__init__()
        self.norm1 = LayerNorm2d(channels, norm_type=norm_type)
        self.attention = MDTA(channels, heads=heads, bias=bias)
        self.norm2 = LayerNorm2d(channels, norm_type=norm_type)
        self.ffn = GDFN(channels, expansion_factor=ffn_expansion_factor, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.norm1(x))
        return x + self.ffn(self.norm2(x))


def _blocks(
    channels: int,
    count: int,
    heads: int,
    ffn_expansion_factor: float,
    bias: bool,
    norm_type: str,
) -> nn.Sequential:
    if count < 0:
        raise ValueError("Transformer block counts must be non-negative")
    return nn.Sequential(
        *[
            TransformerBlock(
                channels,
                heads,
                ffn_expansion_factor=ffn_expansion_factor,
                bias=bias,
                norm_type=norm_type,
            )
            for _ in range(count)
        ]
    )


class Downsample(nn.Module):
    """Halve spatial dimensions and double feature channels."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        if channels < 2 or channels % 2:
            raise ValueError("Downsample channels must be a positive even number")
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelUnshuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class Upsample(nn.Module):
    """Double spatial dimensions and halve feature channels."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels * 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class Restormer(nn.Module):
    """Compact four-level Restormer-style image-restoration network.

    AstroRecoverAI uses three input channels [Y, R, V] and one output channel X.
    The model predicts a residual over the observed SCI channel, matching the
    residual-restoration convention used by Restormer and the project's NAFNet.

    Defaults are intentionally compact for an 8 GB GPU: dim=16, one block per
    encoder/decoder stage, one refinement block, and 256x256 training patches.
    This is a project adaptation, not a reproduction of the original large
    benchmark configuration.
    """

    required_multiple = 8

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        dim: int = 16,
        num_blocks: Sequence[int] = (1, 1, 1, 1),
        num_refinement_blocks: int = 1,
        heads: Sequence[int] = (1, 2, 4, 8),
        ffn_expansion_factor: float = 2.0,
        bias: bool = True,
        norm_type: str = "WithBias",
    ) -> None:
        super().__init__()
        if in_channels < 1 or out_channels != 1:
            raise ValueError("HAGS Restormer requires in_channels >= 1 and out_channels=1")
        if dim < 8:
            raise ValueError("dim must be >= 8 for the compact four-level network")
        if len(num_blocks) != 4 or len(heads) != 4:
            raise ValueError("num_blocks and heads must each contain four values")
        if any(int(value) < 0 for value in num_blocks) or int(num_refinement_blocks) < 0:
            raise ValueError("Block counts must be non-negative")
        if not (float(ffn_expansion_factor) > 0.0):
            raise ValueError("ffn_expansion_factor must be positive")

        channels = [int(dim) * (2**level) for level in range(4)]
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.dim = int(dim)
        self.num_blocks = tuple(int(value) for value in num_blocks)
        self.heads = tuple(int(value) for value in heads)
        self.ffn_expansion_factor = float(ffn_expansion_factor)
        self.bias = bool(bias)
        self.norm_type = str(norm_type)

        for channel_count, head_count in zip(channels, self.heads):
            if head_count < 1 or channel_count % head_count != 0:
                raise ValueError(
                    f"Feature channels {channel_count} must be divisible by heads {head_count}"
                )

        block_args = {
            "ffn_expansion_factor": self.ffn_expansion_factor,
            "bias": self.bias,
            "norm_type": self.norm_type,
        }
        self.patch_embed = nn.Conv2d(in_channels, channels[0], kernel_size=3, stride=1, padding=1, bias=bias)

        self.encoder_level1 = _blocks(channels[0], self.num_blocks[0], self.heads[0], **block_args)
        self.down1_2 = Downsample(channels[0])
        self.encoder_level2 = _blocks(channels[1], self.num_blocks[1], self.heads[1], **block_args)
        self.down2_3 = Downsample(channels[1])
        self.encoder_level3 = _blocks(channels[2], self.num_blocks[2], self.heads[2], **block_args)
        self.down3_4 = Downsample(channels[2])
        self.latent = _blocks(channels[3], self.num_blocks[3], self.heads[3], **block_args)

        self.up4_3 = Upsample(channels[3])
        self.reduce_chan_level3 = nn.Conv2d(channels[2] * 2, channels[2], kernel_size=1, bias=bias)
        self.decoder_level3 = _blocks(channels[2], self.num_blocks[2], self.heads[2], **block_args)

        self.up3_2 = Upsample(channels[2])
        self.reduce_chan_level2 = nn.Conv2d(channels[1] * 2, channels[1], kernel_size=1, bias=bias)
        self.decoder_level2 = _blocks(channels[1], self.num_blocks[1], self.heads[1], **block_args)

        self.up2_1 = Upsample(channels[1])
        self.reduce_chan_level1 = nn.Conv2d(channels[0] * 2, channels[0], kernel_size=1, bias=bias)
        self.decoder_level1 = _blocks(channels[0], self.num_blocks[0], self.heads[0], **block_args)
        self.refinement = _blocks(
            channels[0], int(num_refinement_blocks), self.heads[0], **block_args
        )
        self.output = nn.Conv2d(channels[0], out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected NCHW input, got shape {tuple(x.shape)}")
        if x.shape[1] != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {x.shape[1]}")

        original_height, original_width = x.shape[-2:]
        pad_h = (self.required_multiple - original_height % self.required_multiple) % self.required_multiple
        pad_w = (self.required_multiple - original_width % self.required_multiple) % self.required_multiple
        if pad_h or pad_w:
            x_work = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        else:
            x_work = x

        observed = x_work[:, :1]
        level1 = self.encoder_level1(self.patch_embed(x_work))
        level2 = self.encoder_level2(self.down1_2(level1))
        level3 = self.encoder_level3(self.down2_3(level2))
        latent = self.latent(self.down3_4(level3))

        dec3 = self.up4_3(latent)
        dec3 = self.reduce_chan_level3(torch.cat((dec3, level3), dim=1))
        dec3 = self.decoder_level3(dec3)

        dec2 = self.up3_2(dec3)
        dec2 = self.reduce_chan_level2(torch.cat((dec2, level2), dim=1))
        dec2 = self.decoder_level2(dec2)

        dec1 = self.up2_1(dec2)
        dec1 = self.reduce_chan_level1(torch.cat((dec1, level1), dim=1))
        dec1 = self.decoder_level1(dec1)
        dec1 = self.refinement(dec1)

        restored = observed + self.output(dec1)
        return restored[..., :original_height, :original_width]
