from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INPUT_CSV = (
    ROOT / "reports" / "stage_c_uncertainty"
    / "chunk_diagnostics_32px_v1" / "chunk_level_values.csv"
)

OUTPUT_DIR = (
    ROOT / "reports" / "stage_c_uncertainty"
    / "quality_control_v1"
)

CHUNK_SIZE = 32
EXPECTED_OBSERVATIONS = 24
MIN_VALID_PIXELS = 128

if not INPUT_CSV.exists():
    raise FileNotFoundError(INPUT_CSV)

if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"{OUTPUT_DIR} already exists. Preserve it; do not overwrite."
    )

required = {
    "observation",
    "chunk_row",
    "chunk_column",
    "valid_reconstructed_pixels",
    "mean_uncertainty",
    "p90_uncertainty",
}

groups = defaultdict(list)

# Only ranking inputs are read.
# Ground-truth error columns are deliberately excluded.
with INPUT_CSV.open("r", newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)

    if not required.issubset(set(reader.fieldnames or [])):
        raise ValueError("Input CSV schema does not match expected columns.")

    for line_number, row in enumerate(reader, start=2):
        observation = row["observation"].strip()

        if not observation:
            raise ValueError(f"Empty observation at line {line_number}")

        item = {
            "observation": observation,
            "chunk_row": int(row["chunk_row"]),
            "chunk_column": int(row["chunk_column"]),
            "valid_reconstructed_pixels": int(
                row["valid_reconstructed_pixels"]
            ),
            "mean_uncertainty": float(row["mean_uncertainty"]),
            "p90_uncertainty": float(row["p90_uncertainty"]),
        }

        if item["valid_reconstructed_pixels"] < MIN_VALID_PIXELS:
            raise ValueError(
                f"Unexpected ineligible chunk at line {line_number}"
            )

        if (
            not math.isfinite(item["mean_uncertainty"])
            or not math.isfinite(item["p90_uncertainty"])
        ):
            raise ValueError(
                f"Non-finite uncertainty at line {line_number}"
            )

        groups[observation].append(item)

if len(groups) != EXPECTED_OBSERVATIONS:
    raise ValueError(
        f"Expected {EXPECTED_OBSERVATIONS} observations, "
        f"found {len(groups)}."
    )

ranked_output = []
observation_output = []

for observation in sorted(groups):
    chunks = groups[observation]

    positions = [
        (x["chunk_row"], x["chunk_column"]) for x in chunks
    ]

    if len(positions) != len(set(positions)):
        raise ValueError(f"Duplicate chunk coordinates: {observation}")

    # Highest mean disagreement receives rank 1.
    chunks.sort(
        key=lambda x: (
            -x["mean_uncertainty"],
            x["chunk_row"],
            x["chunk_column"],
        )
    )

    n = len(chunks)
    top10_count = max(1, math.ceil(n * 0.10))
    top25_count = max(top10_count, math.ceil(n * 0.25))

    total_pixels = sum(
        x["valid_reconstructed_pixels"] for x in chunks
    )

    priority_pixels = 0
    review_pixels = 0
    priority_scores = []

    for rank, item in enumerate(chunks, start=1):
        priority = rank <= top10_count
        review = rank <= top25_count

        if priority:
            tier = "PRIORITY_TOP10"
            priority_pixels += item["valid_reconstructed_pixels"]
            priority_scores.append(item["mean_uncertainty"])
        elif review:
            tier = "REVIEW_TOP25"
        else:
            tier = "NOT_FLAGGED"

        if review:
            review_pixels += item["valid_reconstructed_pixels"]

        row_start = item["chunk_row"] * CHUNK_SIZE
        col_start = item["chunk_column"] * CHUNK_SIZE

        ranked_output.append({
            "observation": observation,
            "chunk_row": item["chunk_row"],
            "chunk_column": item["chunk_column"],
            "row_start_px_0based": row_start,
            "row_end_px_exclusive": row_start + CHUNK_SIZE,
            "column_start_px_0based": col_start,
            "column_end_px_exclusive": col_start + CHUNK_SIZE,
            "chunk_size_px": CHUNK_SIZE,
            "valid_reconstructed_pixels": (
                item["valid_reconstructed_pixels"]
            ),
            "mean_uncertainty_asinh_norm": (
                item["mean_uncertainty"]
            ),
            "p90_uncertainty_asinh_norm": (
                item["p90_uncertainty"]
            ),
            "uncertainty_rank_high_to_low": rank,
            "eligible_chunks_in_observation": n,
            "flag_priority_top10": priority,
            "flag_review_top25": review,
            "review_tier": tier,
        })

    overall_mean = sum(
        x["mean_uncertainty"] for x in chunks
    ) / n

    priority_mean = sum(priority_scores) / len(priority_scores)

    observation_output.append({
        "observation": observation,
        "eligible_chunks": n,
        "priority_top10_chunks": top10_count,
        "review_top25_chunks": top25_count,
        "total_valid_reconstructed_pixels": total_pixels,
        "priority_valid_pixels": priority_pixels,
        "review_valid_pixels": review_pixels,
        "priority_pixel_coverage_pct": (
            100.0 * priority_pixels / total_pixels
        ),
        "review_pixel_coverage_pct": (
            100.0 * review_pixels / total_pixels
        ),
        "mean_uncertainty_all_chunks": overall_mean,
        "mean_uncertainty_priority_top10": priority_mean,
        "priority_to_overall_score_ratio": (
            priority_mean / overall_mean if overall_mean else None
        ),
        "top10_threshold_score": chunks[top10_count - 1][
            "mean_uncertainty"
        ],
        "top25_threshold_score": chunks[top25_count - 1][
            "mean_uncertainty"
        ],
    })

OUTPUT_DIR.mkdir(parents=True)

chunk_fields = list(ranked_output[0].keys())
with (OUTPUT_DIR / "qc_chunks_ranked.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=chunk_fields)
    writer.writeheader()
    writer.writerows(ranked_output)

observation_fields = list(observation_output[0].keys())
with (OUTPUT_DIR / "qc_observation_summary.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=observation_fields)
    writer.writeheader()
    writer.writerows(observation_output)

summary = {
    "stage": "AstroRecoverAI Stage C operational quality-control export",
    "observations": len(groups),
    "chunk_size_pixels": CHUNK_SIZE,
    "minimum_valid_reconstructed_pixels": MIN_VALID_PIXELS,
    "ranking_score": (
        "Mean population standard deviation across U-Net, NAFNet, "
        "and Restormer predictions in normalized asinh SCI space."
    ),
    "ranking_scope": "Independently within each observation.",
    "priority_policy": "Highest disagreement 10% of eligible chunks.",
    "review_policy": "Highest disagreement 25% of eligible chunks.",
    "coordinate_convention": (
        "Zero-based pixel coordinates; end coordinates are exclusive. "
        "Bounds represent nominal 32x32 chunk extents."
    ),
    "ground_truth_error_columns_used": False,
    "test_split_used": False,
    "outputs": [
        "qc_chunks_ranked.csv",
        "qc_observation_summary.csv",
        "qc_summary.json",
    ],
    "interpretation": (
        "These are relative model-disagreement review flags, not "
        "calibrated probabilities, verified errors, or automatic "
        "instructions to modify reconstructed pixels."
    ),
}

with (OUTPUT_DIR / "qc_summary.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(summary, f, indent=2, allow_nan=False)

print("=" * 72)
print("STAGE C QUALITY-CONTROL EXPORT COMPLETE")
print("=" * 72)
print(f"Observations: {len(groups)}")
print(f"Eligible chunks: {len(ranked_output):,}")
print(f"Priority chunks: {sum(x['priority_top10_chunks'] for x in observation_output):,}")
print(f"Review chunks: {sum(x['review_top25_chunks'] for x in observation_output):,}")
print(f"Output: {OUTPUT_DIR}")
print("Ground-truth error columns used: NO")
print("Test split used: NO")
