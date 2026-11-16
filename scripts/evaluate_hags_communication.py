#!/usr/bin/env python3
"""Create full-observation communication baselines using validity packet costs.

This reports no-retransmission and full-retransmission baselines. It does not
pretend a selective policy exists yet; a future policy can pass requested IDs
to the same compute_communication_cost function.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

from astrorecover.degradation.chunk_mask import generate_missing_chunk_ids
from astrorecover.metrics.communication import compute_communication_cost
from astrorecover.transmission.chunks import split_into_chunks

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def stable_seed(seed: int, filename: str) -> int:
    digest = hashlib.sha256(f"{seed}:{filename}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "data/processed/HAGS/validity_metadata/manifest.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "reports/communication/hags_v2_communication_baselines.csv",
    )
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--loss-ratio", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bytes-per-pixel", type=int, default=4)
    parser.add_argument("--control-bytes", type=int, default=0)
    args = parser.parse_args()

    manifest_path = args.manifest.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    if args.chunk_size < 1 or args.bytes_per_pixel < 1:
        raise ValueError("chunk-size and bytes-per-pixel must be positive")
    if not 0.0 <= args.loss_ratio < 1.0:
        raise ValueError("loss-ratio must be in [0, 1)")
    if args.control_bytes < 0:
        raise ValueError("control-bytes must be non-negative")

    fields = [
        "filename", "scenario", "height", "width", "chunk_size",
        "loss_ratio", "initial_image_payload_bytes", "initial_lost_payload_bytes",
        "validity_metadata_bytes", "control_bytes", "retransmission_payload_bytes",
        "total_transmitted_bytes", "full_retransmission_total_bytes",
        "retransmission_bytes_saved", "retransmission_savings_fraction",
        "received_image_payload_bytes", "received_data_bytes_including_validity",
        "missing_chunk_count", "requested_chunk_count",
    ]
    output_rows = []
    with manifest_path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {
            "filename", "height", "width", "packet_bytes", "packet_path",
        }
        missing_fields = required - set(reader.fieldnames or [])
        if missing_fields:
            raise ValueError(
                f"Metadata inventory is missing columns: {sorted(missing_fields)}"
            )
        metadata_rows = list(reader)

    if not metadata_rows:
        raise ValueError("Metadata inventory is empty")

    for row in metadata_rows:
        filename = row["filename"]
        height, width = int(row["height"]), int(row["width"])
        metadata_bytes = int(row["packet_bytes"])
        packet_path = Path(row["packet_path"])
        if not packet_path.is_absolute():
            packet_path = manifest_path.parent / packet_path
        if not packet_path.is_file() or packet_path.stat().st_size != metadata_bytes:
            raise ValueError(f"Validity packet missing or size mismatch: {packet_path}")
        expected_packet_sha = (row.get("packet_sha256") or "").strip().lower()
        if expected_packet_sha:
            actual_packet_sha = hashlib.sha256(packet_path.read_bytes()).hexdigest()
            if actual_packet_sha != expected_packet_sha:
                raise ValueError(f"Validity packet SHA256 mismatch: {packet_path}")

        chunks = split_into_chunks(height, width, args.chunk_size)
        chunk_payload_bytes = {
            chunk.index: chunk.pixels * args.bytes_per_pixel
            for chunk in chunks
        }
        missing_ids = generate_missing_chunk_ids(
            height,
            width,
            args.chunk_size,
            args.loss_ratio,
            stable_seed(args.seed, filename),
        )

        scenarios = {
            "no_retransmission": set(),
            "full_retransmission": set(missing_ids),
        }
        for scenario, requested_ids in scenarios.items():
            cost = compute_communication_cost(
                chunks,
                missing_ids,
                requested_ids,
                validity_metadata_bytes=metadata_bytes,
                control_bytes=args.control_bytes,
                chunk_payload_bytes=chunk_payload_bytes,
            )
            result = {
                "filename": filename,
                "scenario": scenario,
                "height": height,
                "width": width,
                "chunk_size": args.chunk_size,
                "loss_ratio": args.loss_ratio,
            }
            result.update(cost.to_dict())
            output_rows.append(result)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Observations: {len(metadata_rows)}")
    print(f"Scenario rows: {len(output_rows)}")
    print(f"Output: {output_path}")
    print("COMMUNICATION BASELINE ACCOUNTING: PASS")
    print(
        "Note: control_bytes defaults to 0 until request/acknowledgement "
        "framing is specified. SCI payloads are modeled as uncompressed float32."
    )


if __name__ == "__main__":
    main()
