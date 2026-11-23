"""Compact NAFNet-style model adapted for AstroRecoverAI HAGS restoration.

The network follows the core NAFNet block design (LayerNorm2d, depthwise
convolution, SimpleGate, simplified channel attention and residual scaling),
with a compact three-level encoder-decoder suitable for 256x256 patches.

Input contract:  [Y, R, V] (N, 3, H, W)
Output contract: normalized SCI prediction X (N, 1, H, W)

Unlike RGB restoration benchmarks, the output has one channel. The network
therefore uses the observed Y channel as its one-channel global residual base.
Missing pixels in Y are zero-filled by the dataset, so the model predicts the
content of missing regions while the receiver assembles received pixels later.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F


class LayerNorm2d(nn.Module):
    """Layer normalization over channels at each spatial location."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        if channels < 1:
            raise ValueError("channels must be positive")
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        variance = (x - mean).square().mean(dim=1, keepdim=True)
        normalized = (x - mean) * torch.rsqrt(variance + self.eps)
        return normalized * self.weight + self.bias


class SimpleGate(nn.Module):
    """Split channels into two halves and multiply them elementwise."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        first, second = x.chunk(2, dim=1)
        return first * second


class NAFBlock(nn.Module):
    """Nonlinear-activation-free restoration block."""

    def __init__(
        self,
        channels: int,
        *,
        dw_expand: int = 2,
        ffn_expand: int = 2,
    ) -> None:
        super().__init__()
        if channels < 1 or dw_expand < 2 or ffn_expand < 2:
            raise ValueError("Invalid NAFBlock channel or expansion size")

        dw_channels = channels * dw_expand
        ffn_channels = channels * ffn_expand
        if dw_channels % 2 or ffn_channels % 2:
            raise ValueError("Expanded channels must be divisible by two")

        self.norm1 = LayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, dw_channels, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(
            dw_channels,
            dw_channels,
            kernel_size=3,
            padding=1,
            groups=dw_channels,
            bias=True,
        )
        self.sg1 = SimpleGate()
        gated_channels = dw_channels // 2
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(gated_channels, gated_channels, kernel_size=1, bias=True),
        )
        self.conv3 = nn.Conv2d(gated_channels, channels, kernel_size=1, bias=True)

        self.norm2 = LayerNorm2d(channels)
        self.conv4 = nn.Conv2d(channels, ffn_channels, kernel_size=1, bias=True)
        self.sg2 = SimpleGate()
        self.conv5 = nn.Conv2d(ffn_channels // 2, channels, kernel_size=1, bias=True)

        # Small residual scaling stabilizes deeper restoration networks.
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x)
        y = self.conv1(y)
        y = self.conv2(y)
        y = self.sg1(y)
        y = y * self.sca(y)
        y = self.conv3(y)
        x = x + y * self.beta

        y = self.norm2(x)
        y = self.conv4(y)
        y = self.sg2(y)
        y = self.conv5(y)
        return x + y * self.gamma


def _make_blocks(channels: int, count: int, dw_expand: int, ffn_expand: int) -> nn.Sequential:
    if count < 0:
        raise ValueError("Block counts must be non-negative")
    return nn.Sequential(
        *[
            NAFBlock(channels, dw_expand=dw_expand, ffn_expand=ffn_expand)
            for _ in range(count)
        ]
    )


class NAFNet(nn.Module):
    """Compact NAFNet-style encoder-decoder for one-channel SCI restoration.

    Args:
        in_channels: Number of input channels; AstroRecoverAI uses 3 ([Y,R,V]).
        out_channels: Number of output channels; HAGS restoration requires 1.
        width: Base feature width. A value of 16 is intended for 8 GB GPUs.
        enc_blocks: NAFBlock counts at each encoder scale, shallow to deep.
        middle_blocks: Number of NAFBlocks at the bottleneck.
        dec_blocks: NAFBlock counts for decoder scales, deep to shallow.
        dw_expand: Depthwise expansion factor inside each NAFBlock.
        ffn_expand: Feed-forward expansion factor inside each NAFBlock.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        width: int = 16,
        enc_blocks: Sequence[int] = (1, 1, 1),
        middle_blocks: int = 1,
        dec_blocks: Sequence[int] = (1, 1),
        dw_expand: int = 2,
        ffn_expand: int = 2,
    ) -> None:
        super().__init__()
        if in_channels < 1 or out_channels != 1 or width < 4:
            raise ValueError(
                "HAGS NAFNet requires in_channels >= 1, out_channels=1, width >= 4"
            )
        if len(enc_blocks) < 2:
            raise ValueError("NAFNet requires at least two encoder scales")
        if len(dec_blocks) != len(enc_blocks) - 1:
            raise ValueError(
                "dec_blocks must contain one count for each decoder skip scale"
            )
        if middle_blocks < 0:
            raise ValueError("middle_blocks must be non-negative")
        if any(int(value) < 0 for value in (*enc_blocks, *dec_blocks)):
            raise ValueError("Encoder and decoder block counts must be non-negative")

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.width = int(width)
        self.enc_block_counts = tuple(int(value) for value in enc_blocks)
        self.dec_block_counts = tuple(int(value) for value in dec_blocks)
        self.middle_block_count = int(middle_blocks)
        self.dw_expand = int(dw_expand)
        self.ffn_expand = int(ffn_expand)
        self.levels = len(self.enc_block_counts)
        self.required_multiple = 2 ** (self.levels - 1)

        channels = [self.width * (2**level) for level in range(self.levels)]
        self.intro = nn.Conv2d(self.in_channels, channels[0], kernel_size=3, padding=1)

        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        for level, channel_count in enumerate(channels):
            self.encoders.append(
                _make_blocks(channel_count, self.enc_block_counts[level], self.dw_expand, self.ffn_expand)
            )
            if level < self.levels - 1:
                self.downs.append(
                    nn.Conv2d(
                        channel_count,
                        channels[level + 1],
                        kernel_size=2,
                        stride=2,
                        bias=True,
                    )
                )

        self.middle = _make_blocks(
            channels[-1], self.middle_block_count, self.dw_expand, self.ffn_expand
        )

        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for decoder_index, level in enumerate(reversed(range(self.levels - 1))):
            self.ups.append(nn.Conv2d(channels[level + 1], channels[level], kernel_size=1))
            self.decoders.append(
                _make_blocks(
                    channels[level],
                    self.dec_block_counts[decoder_index],
                    self.dw_expand,
                    self.ffn_expand,
                )
            )

        self.ending = nn.Conv2d(channels[0], self.out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected NCHW input, got shape {tuple(x.shape)}")
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, got {x.shape[1]}"
            )

        height, width = x.shape[-2:]
        pad_h = (self.required_multiple - height % self.required_multiple) % self.required_multiple
        pad_w = (self.required_multiple - width % self.required_multiple) % self.required_multiple
        if pad_h or pad_w:
            x_padded = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        else:
            x_padded = x

        observed = x_padded[:, :1]
        features = self.intro(x_padded)
        skips: list[torch.Tensor] = []

        for level, encoder in enumerate(self.encoders):
            features = encoder(features)
            if level < self.levels - 1:
                skips.append(features)
                features = self.downs[level](features)

        features = self.middle(features)

        for up, decoder, skip in zip(self.ups, self.decoders, reversed(skips)):
            features = F.interpolate(
                features,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            features = up(features) + skip
            features = decoder(features)

        residual = self.ending(features)
        prediction = observed + residual
        return prediction[..., :height, :width]
