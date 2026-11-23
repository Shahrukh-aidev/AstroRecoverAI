"""Architecture factory for AstroRecoverAI image-restoration models."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from torch import nn

from astrorecover.models.nafnet import NAFNet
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
        raise NotImplementedError(
            "Restormer is not implemented yet. Add it as a separate model module "
            "and register it in build_restoration_model."
        )

    raise ValueError(
        f"Unsupported restoration model {name!r}. Supported so far: UNet, NAFNet."
    )
