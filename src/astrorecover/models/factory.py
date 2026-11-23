"""Architecture factory for AstroRecoverAI image-restoration models."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from torch import nn

from astrorecover.models.nafnet import NAFNet
from astrorecover.models.restormer import Restormer
from astrorecover.models.unet import UNet


def build_restoration_model(
    name: str,
    *,
    in_channels: int,
    out_channels: int,
    model_config: Mapping[str, Any],
) -> nn.Module:
    """Build a restoration model from a config mapping.

    Architecture-specific parameters are read from ``model_config``. This
    factory keeps the dataset/training contract independent of architecture.
    """
    normalized = name.strip().lower().replace("-", "").replace("_", "")

    if normalized in {"unet", "u"}:
        return UNet(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=int(model_config.get("base_channels", 16)),
        )

    if normalized in {"nafnet", "naf"}:
        return NAFNet(
            in_channels=in_channels,
            out_channels=out_channels,
            width=int(model_config.get("width", 16)),
            enc_blocks=tuple(model_config.get("enc_blocks", (1, 1, 1))),
            middle_blocks=int(model_config.get("middle_blocks", 1)),
            dec_blocks=tuple(model_config.get("dec_blocks", (1, 1))),
            dw_expand=int(model_config.get("dw_expand", 2)),
            ffn_expand=int(model_config.get("ffn_expand", 2)),
        )

    if normalized == "restormer":
        return Restormer(
            in_channels=in_channels,
            out_channels=out_channels,
            dim=int(model_config.get("dim", 16)),
            num_blocks=tuple(model_config.get("num_blocks", (1, 1, 1, 1))),
            num_refinement_blocks=int(model_config.get("num_refinement_blocks", 1)),
            heads=tuple(model_config.get("heads", (1, 2, 4, 8))),
            ffn_expansion_factor=float(model_config.get("ffn_expansion_factor", 2.0)),
            bias=bool(model_config.get("bias", True)),
            norm_type=str(model_config.get("norm_type", "WithBias")),
        )

    raise ValueError(
        f"Unsupported restoration model {name!r}. Supported: UNet, NAFNet, Restormer."
    )
