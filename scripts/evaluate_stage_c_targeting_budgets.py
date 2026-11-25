#!/usr/bin/env python
"""Evaluate uncertainty-ranked chunk selection budgets on validation data."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "reports" / "stage_c_uncertainty" /
    "chunk_diagnostics_32px_v1" / "chunk_level_values.csv"
)

OUTPUT = (
    ROOT / "reports" / "stage_c_uncertainty" /
    "targeting_budget_v1"
)

BUDGETS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)

SCORES = (
    "mean_uncertainty",
    "p90_uncertainty",
)

TARGETS = {
    "ensemble": {
        "label": "high_error_ensemble_chunk",
        "error": "mean_ensemble_abs_error",
    },
    "individual_models": {
        "label": "high_error_member_chunk",
        "error": "mean_member_abs_error",
    },
}


def read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError("Input CSV is empty.")

    required = {
        "observation",
        "mean_uncertainty",
        "p90_uncertainty",
        "high_error_ensemble_chunk",
        "high_error_member_chunk",
        "mean_ensemble_abs_error",
        "mean_member_abs_error",
    }

    missing = required - set(rows[0])

    if missing:
        raise ValueError(f"Missing input columns: {sorted(missing)}")

    return rows


def boolean_value(value: str) -> bool:
    normalized = value.strip().lower()

    if normalized in ("true", "1", "yes"):
        return True

    if normalized in ("false", "0", "no"):
        return False

    raise ValueError(f"Unexpected Boolean value: {value!r}")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
        )
        writer.writeheader()
        writer.writerows(rows)


def evaluate(
    observation: str,
    rows: list[dict],
    score_key: str,
    target_name: str,
    target_label: str,
    error_key: str,
    budget: float,
) -> dict:

    ordered = sorted(
        rows,
        key=lambda row: float(row[score_key]),
        reverse=True,
    )

    total = len(ordered)
    selected_count = max(1, math.ceil(total * budget))

    selected = ordered[:selected_count]

    labels = [
        boolean_value(row[target_label])
        for row in ordered
    ]

    selected_labels = [
        boolean_value(row[target_label])
        for row in selected
    ]

    total_positive = sum(labels)
    selected_positive = sum(selected_labels)

    if total_positive == 0:
        raise ValueError(
            f"{observation}: no positive high-error chunks for {target_name}"
        )

    prevalence = total_positive / total
    precision = selected_positive / selected_count
    recall = selected_positive / total_positive

    lift = (
        precision / prevalence
        if prevalence > 0 else None
    )

    all_error = mean(
        float(row[error_key])
        for row in ordered
    )

    selected_error = mean(
        float(row[error_key])
        for row in selected
    )

    error_ratio = (
        selected_error / all_error
        if all_error != 0 else None
    )

    return {
        "observation": observation,
        "target": target_name,
        "score": score_key,
        "selection_budget": budget,
        "eligible_chunks": total,
        "selected_chunks": selected_count,
        "high_error_prevalence": prevalence,
        "precision": precision,
        "recall": recall,
        "precision_lift_over_random": lift,
        "random_expected_recall": budget,
        "recall_lift_over_random": recall / budget,
        "mean_error_selected": selected_error,
        "mean_error_all_chunks": all_error,
        "selected_to_overall_error_ratio": error_ratio,
    }


def summarize(rows: list[dict]) -> list[dict]:

    groups = defaultdict(list)

    for row in rows:
        key = (
            row["target"],
            row["score"],
            row["selection_budget"],
        )
        groups[key].append(row)

    summaries = []

    for (target, score, budget), group in sorted(groups.items()):

        result = {
            "target": target,
            "score": score,
            "selection_budget": budget,
            "observations": len(group),
        }

        for key in (
            "precision",
            "recall",
            "precision_lift_over_random",
            "recall_lift_over_random",
            "selected_to_overall_error_ratio",
        ):

            values = [
                float(row[key])
                for row in group
                if row[key] is not None
            ]

            result[f"macro_mean_{key}"] = (
                mean(values) if values else None
            )

            result[f"macro_median_{key}"] = (
                median(values) if values else None
            )

        summaries.append(result)

    return summaries


def main() -> int:

    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output directory: {OUTPUT}"
        )

    rows = read_rows(INPUT)

    by_observation = defaultdict(list)

    for row in rows:
        by_observation[row["observation"]].append(row)

    if len(by_observation) != 24:
        raise ValueError(
            f"Expected 24 validation observations, found {len(by_observation)}"
        )

    OUTPUT.mkdir(parents=True)

    per_observation = []

    for observation, observation_rows in sorted(by_observation.items()):

        for target_name, target_config in TARGETS.items():

            for score_key in SCORES:

                for budget in BUDGETS:

                    result = evaluate(
                        observation=observation,
                        rows=observation_rows,
                        score_key=score_key,
                        target_name=target_name,
                        target_label=target_config["label"],
                        error_key=target_config["error"],
                        budget=budget,
                    )

                    per_observation.append(result)

    macro = summarize(per_observation)

    write_csv(
        OUTPUT / "targeting_budget_by_observation.csv",
        per_observation,
    )

    write_csv(
        OUTPUT / "targeting_budget_macro_summary.csv",
        macro,
    )

    summary = {
        "stage": "Stage C validation chunk-targeting budget diagnostic",
        "observations": len(by_observation),
        "budgets": list(BUDGETS),
        "scores": list(SCORES),
        "targets": {
            "ensemble": "High-error chunks by ensemble mean absolute error",
            "individual_models": "High-error chunks by mean individual-model absolute error",
        },
        "selection": "Highest disagreement chunks selected independently within each observation.",
        "aggregation": "Metrics macro-averaged across 24 validation observations.",
        "test_split_used": False,
        "input": str(INPUT),
        "outputs": [
            "targeting_budget_by_observation.csv",
            "targeting_budget_macro_summary.csv",
        ],
        "caution": (
            "Ranking and budget-selection diagnostics do not prove "
            "calibrated uncertainty or improvement from refinement. "
            "Any selected policy must be frozen before test evaluation."
        ),
    }

    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print("=" * 75)
    print("STAGE C: TARGETING-BUDGET DIAGNOSTIC COMPLETE")
    print("=" * 75)
    print(f"Observations: {len(by_observation)}")
    print(f"Per-observation evaluations: {len(per_observation)}")
    print(f"Macro summaries: {len(macro)}")
    print(f"Reports: {OUTPUT}")

    print("\nMacro results:")
    for row in macro:
        if row["target"] == "ensemble":
            print(
                f"Budget={row['selection_budget']:.0%}; "
                f"score={row['score']}; "
                f"precision={row['macro_mean_precision']:.4f}; "
                f"recall={row['macro_mean_recall']:.4f}; "
                f"lift={row['macro_mean_precision_lift_over_random']:.3f}; "
                f"error_ratio={row['macro_mean_selected_to_overall_error_ratio']:.4f}"
            )

    print("\nValidation only. No test observations were used.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
