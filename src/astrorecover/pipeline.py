"""Baseline chunk-loss/retransmission pipeline used to validate system plumbing."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from astrorecover.data.io import save_image
from astrorecover.demo import make_synthetic_image
from astrorecover.degradation.chunk_mask import generate_missing_chunk_ids
from astrorecover.metrics.image_metrics import psnr, ssim
from astrorecover.recovery.policy import request_all_missing
from astrorecover.transmission.chunks import (
    split_into_chunks, assemble_received_image, restore_requested_chunks,
)
from astrorecover.transmission.simulator import estimate_bytes_for_chunks
from astrorecover.uncertainty.baseline import missing_region_indicator
from astrorecover.visualization.plots import save_comparison


def run_demo(output_dir: str | Path = "outputs/demo", loss_ratio: float = 0.30,
             tile_size: int = 32, seed: int = 42) -> dict:
    """Run the chunk-loss correctness baseline on a synthetic image.

    This intentionally requests all missing chunks. It validates tile geometry, loss masks,
    receiver assembly, payload accounting and exact recovery; it does not demonstrate a learned
    or uncertainty-guided policy.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    original = make_synthetic_image()
    chunks = split_into_chunks(*original.shape[:2], tile_size)
    missing_ids = generate_missing_chunk_ids(*original.shape[:2], tile_size, loss_ratio, seed)
    received, missing_mask = assemble_received_image(original, chunks, missing_ids)
    missing_indicator = missing_region_indicator(missing_mask)

    requested_ids = request_all_missing(missing_ids)
    recovered = restore_requested_chunks(received, original, chunks, requested_ids)
    expected_bytes = original.nbytes
    lost_payload_bytes = estimate_bytes_for_chunks(original, chunks, missing_ids)
    requested_bytes = estimate_bytes_for_chunks(original, chunks, requested_ids)
    received_payload_bytes = expected_bytes - lost_payload_bytes

    before_psnr = psnr(original, received)
    after_psnr = psnr(original, recovered)
    before_ssim = ssim(original, received)
    after_ssim = ssim(original, recovered)
    exact_recovery = bool(np.array_equal(original, recovered))
    metrics = {
        "status": "baseline_smoke_test",
        "claim_note": "All missing chunks are requested; this is not evidence of selective savings.",
        "seed": int(seed),
        "image_shape": list(original.shape),
        "dtype": str(original.dtype),
        "tile_size": int(tile_size),
        "total_chunks": len(chunks),
        "missing_chunks": len(missing_ids),
        "actual_missing_chunk_ratio": len(missing_ids) / len(chunks),
        "missing_pixel_ratio": float(missing_mask.mean()),
        "original_payload_bytes": int(expected_bytes),
        "received_payload_bytes": int(received_payload_bytes),
        "missing_payload_bytes": int(lost_payload_bytes),
        "requested_retransmission_bytes": int(requested_bytes),
        "requested_fraction_of_missing_payload": (
            float(requested_bytes / lost_payload_bytes) if lost_payload_bytes else 0.0
        ),
        "psnr_before_retransmission_db": before_psnr,
        "psnr_after_retransmission_db": after_psnr,
        "ssim_before_retransmission": before_ssim,
        "ssim_after_retransmission": after_ssim,
        "exact_recovery": exact_recovery,
        "missing_chunk_ids": sorted(int(i) for i in missing_ids),
        "requested_chunk_ids": sorted(int(i) for i in requested_ids),
    }

    save_image(original, output / "original.png")
    save_image(received, output / "received.png")
    save_image(recovered, output / "recovered.png")
    save_image(missing_mask.astype(np.uint8) * 255, output / "missing_mask.png")
    save_image((missing_indicator * 255).astype(np.uint8), output / "missing_indicator.png")
    save_comparison(original, received, recovered, missing_mask, output / "comparison.png")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
