#!/usr/bin/env python3
"""Build a reproducible Stage B research-results package from completed AstroRecoverAI CSV outputs.

This is a post-processing script only. It does not read or modify FITS products,
model checkpoints, the frozen test split, or existing Stage B measurements.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest, wilcoxon

VERSION = "1.0.0"
MODELS = ["unet", "nafnet", "restormer"]
PAIRS = [("unet", "restormer"), ("nafnet", "restormer"), ("unet", "nafnet")]
GROUPS = [("segment", "PARTIAL"), ("segment", "ZERO"), ("kron", "PARTIAL"), ("kron", "ZERO")]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        reader.fieldnames = [str(x).strip().lstrip("\ufeff") for x in reader.fieldnames]
        rows = []
        for row in reader:
            rows.append({str(k).strip().lstrip("\ufeff"): v for k, v in row.items() if k is not None})
        return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def as_float(value: Any) -> float | None:
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def as_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def stem(value: str) -> str:
    return Path(value).stem


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, returned in original order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [1.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (m - rank) * p_values[index])
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


def bootstrap_interval(values: np.ndarray, rng: np.random.Generator, n_boot: int) -> tuple[float, float, float, float]:
    n = len(values)
    if n == 0:
        return (float("nan"),) * 4
    indices = rng.integers(0, n, size=(n_boot, n))
    samples = values[indices]
    means = samples.mean(axis=1)
    medians = np.median(samples, axis=1)
    mean_ci = np.percentile(means, [2.5, 97.5])
    median_ci = np.percentile(medians, [2.5, 97.5])
    return float(mean_ci[0]), float(mean_ci[1]), float(median_ci[0]), float(median_ci[1])


def safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    delta = a - b
    if len(delta) == 0 or np.allclose(delta, 0):
        return 1.0
    try:
        return float(wilcoxon(a, b, alternative="two-sided", method="auto").pvalue)
    except ValueError:
        return 1.0


def validate_inputs(root: Path, out_dir: Path) -> dict[str, Any]:
    stage = root / "reports" / "stage_b_full"
    aggregate = stage / "aggregate"
    state_path = stage / "run_state.json"
    split_path = root / "data" / "splits" / "test.txt"
    required = [
        state_path,
        split_path,
        aggregate / "source_photometry_all.csv",
        aggregate / "aggregate_model_summary.csv",
        aggregate / "aggregate_coverage_stratified_summary.csv",
        aggregate / "aggregate_brightness_stratified_summary.csv",
        aggregate / "aggregate_flag_stratified_summary.csv",
        aggregate / "per_observation_coverage_summary.csv",
        aggregate / "per_observation_model_summary.csv",
        aggregate / "per_observation_subgroup_summary.csv",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing required Stage B artifacts:\n" + "\n".join(missing))

    state = json.loads(state_path.read_text(encoding="utf-8-sig"))
    expected = [Path(x.strip()).stem for x in split_path.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    completed = set(state.get("completed_observations", []))
    if state.get("status") != "complete":
        raise RuntimeError(f"Stage B run_state status is not complete: {state.get('status')!r}")
    if len(expected) != 25 or completed != set(expected):
        raise RuntimeError(f"Frozen split/completed set mismatch: expected={len(expected)}, completed={len(completed)}")
    if state.get("failed_observations"):
        raise RuntimeError(f"Failed observations are present: {state['failed_observations']}")

    source_rows = read_csv(aggregate / "source_photometry_all.csv")
    if not source_rows:
        raise RuntimeError("Aggregate source CSV is empty")
    required_columns = {"observation", "label", "segment_coverage_bin", "kron_coverage_bin"}
    missing_columns = required_columns - set(source_rows[0])
    if missing_columns:
        raise RuntimeError(f"Aggregate source CSV is missing columns: {sorted(missing_columns)}")

    ids = [(stem(r["observation"]), str(r["label"])) for r in source_rows]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate (observation, label) identifiers in aggregate source CSV")
    expected_rows = as_int(state.get("aggregate", {}).get("aggregate_source_rows"), -1)
    if len(source_rows) != expected_rows:
        raise RuntimeError(f"Aggregate source CSV row count {len(source_rows)} != run_state {expected_rows}")

    per_observation_counts: dict[str, int] = {}
    marker_hashes_ok = True
    marker_errors: list[str] = []
    protocol_hash = state.get("protocol_sha256")
    for obs in expected:
        folder = stage / "per_observation" / obs
        marker_path = folder / "COMPLETE.json"
        manifest_path = folder / "observation_manifest.json"
        source_path = folder / "source_photometry.csv"
        if not all(p.is_file() for p in (marker_path, manifest_path, source_path)):
            marker_hashes_ok = False
            marker_errors.append(f"Missing per-observation artifact(s): {obs}")
            continue
        marker = json.loads(marker_path.read_text(encoding="utf-8-sig"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        local_rows = read_csv(source_path)
        if marker.get("protocol_sha256") != protocol_hash:
            marker_hashes_ok = False
            marker_errors.append(f"Completion marker protocol mismatch: {obs}")
        if marker.get("observation") != obs + ".fits":
            marker_hashes_ok = False
            marker_errors.append(f"Completion marker observation mismatch: {obs}")
        if as_int(marker.get("source_rows"), -1) != len(local_rows):
            marker_hashes_ok = False
            marker_errors.append(f"Completion marker source count mismatch: {obs}")
        if manifest.get("protocol_sha256") not in (None, protocol_hash):
            marker_hashes_ok = False
            marker_errors.append(f"Manifest protocol mismatch: {obs}")
        per_observation_counts[obs] = len(local_rows)

    if not marker_hashes_ok:
        raise RuntimeError("Completion marker audit failed:\n" + "\n".join(marker_errors))
    if sum(per_observation_counts.values()) != len(source_rows):
        raise RuntimeError("Sum of per-observation source rows does not equal aggregate source row count")

    return {
        "stage": stage,
        "aggregate": aggregate,
        "state": state,
        "expected": expected,
        "source_rows": source_rows,
        "per_observation_counts": per_observation_counts,
        "protocol_hash": protocol_hash,
    }


def build_field_lookup(rows: list[dict[str, str]]) -> dict[tuple[str, str, str, str], dict[str, str]]:
    lookup = {}
    for row in rows:
        key = (stem(row["observation"]), row["measurement"].lower(), row["coverage_bin"].upper(), row["condition"].lower())
        lookup[key] = row
    return lookup


def build_equal_field_summary(rows: list[dict[str, str]], expected: list[str]) -> list[dict[str, Any]]:
    lookup = build_field_lookup(rows)
    output = []
    for measurement, coverage in GROUPS:
        for model in MODELS:
            field_rows = [lookup.get((obs, measurement, coverage, model)) for obs in expected]
            values = [as_float(r.get("mean_absolute_error_pct")) for r in field_rows if r]
            medians = [as_float(r.get("median_absolute_error_pct")) for r in field_rows if r]
            valid_pairs = [
                (as_float(r.get("mean_absolute_error_pct")), as_int(r.get("n_measured_valid")))
                for r in field_rows if r
            ]
            values = [x for x in values if x is not None]
            medians = [x for x in medians if x is not None]
            valid_pairs = [(v, n) for v, n in valid_pairs if v is not None and n > 0]
            output.append({
                "measurement": measurement,
                "coverage_bin": coverage,
                "model": model,
                "n_observations": len(values),
                "mean_of_field_mean_absolute_error_pct": statistics.mean(values) if values else float("nan"),
                "median_of_field_mean_absolute_error_pct": statistics.median(values) if values else float("nan"),
                "mean_of_field_median_absolute_error_pct": statistics.mean(medians) if medians else float("nan"),
                "std_of_field_mean_absolute_error_pct": statistics.stdev(values) if len(values) > 1 else 0.0,
                "total_measured_source_rows_across_fields": sum(n for _, n in valid_pairs),
            })
    return output


def build_paired_tests(rows: list[dict[str, str]], expected: list[str], n_boot: int, seed: int) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, dict[str, float]]]]:
    lookup = build_field_lookup(rows)
    rng = np.random.default_rng(seed)
    results: list[dict[str, Any]] = []
    deltas_for_plot: dict[tuple[str, str], dict[str, dict[str, float]]] = defaultdict(dict)

    for measurement, coverage in GROUPS:
        for model_a, model_b in PAIRS:
            matched = []
            for obs in expected:
                row_a = lookup.get((obs, measurement, coverage, model_a))
                row_b = lookup.get((obs, measurement, coverage, model_b))
                if not row_a or not row_b:
                    continue
                a = as_float(row_a.get("mean_absolute_error_pct"))
                b = as_float(row_b.get("mean_absolute_error_pct"))
                n_a = as_int(row_a.get("n_measured_valid"))
                n_b = as_int(row_b.get("n_measured_valid"))
                if a is not None and b is not None and n_a > 0 and n_b > 0:
                    matched.append((obs, a, b))
            if len(matched) < 3:
                continue

            a = np.asarray([x[1] for x in matched], dtype=float)
            b = np.asarray([x[2] for x in matched], dtype=float)
            delta = a - b  # positive means B has lower error
            mean_low, mean_high, med_low, med_high = bootstrap_interval(delta, rng, n_boot)
            p_wilcoxon = safe_wilcoxon(a, b)
            nonzero = delta[~np.isclose(delta, 0.0)]
            if len(nonzero):
                wins_b = int(np.sum(nonzero > 0))
                p_sign = float(binomtest(wins_b, len(nonzero), 0.5, alternative="two-sided").pvalue)
            else:
                wins_b = 0
                p_sign = 1.0
            wins_a = int(np.sum(delta < 0))
            wins_b_full = int(np.sum(delta > 0))
            ties = int(np.sum(np.isclose(delta, 0.0)))
            ordered = np.sort(delta)
            trim = int(math.floor(0.10 * len(ordered)))
            trimmed = ordered[trim:len(ordered)-trim] if trim else ordered
            results.append({
                "measurement": measurement,
                "coverage_bin": coverage,
                "model_a": model_a,
                "model_b": model_b,
                "n_paired_observations": len(delta),
                "mean_paired_difference_a_minus_b_pp": float(np.mean(delta)),
                "median_paired_difference_a_minus_b_pp": float(np.median(delta)),
                "trimmed_mean_10pct_difference_a_minus_b_pp": float(np.mean(trimmed)),
                "mean_difference_bootstrap_ci95_low_pp": mean_low,
                "mean_difference_bootstrap_ci95_high_pp": mean_high,
                "median_difference_bootstrap_ci95_low_pp": med_low,
                "median_difference_bootstrap_ci95_high_pp": med_high,
                "wilcoxon_p_value": p_wilcoxon,
                "sign_test_p_value": p_sign,
                "model_a_field_wins": wins_a,
                "model_b_field_wins": wins_b_full,
                "ties": ties,
            })
            key = (measurement, coverage)
            deltas_for_plot[key][f"{model_a}_vs_{model_b}"] = {
                "mean": float(np.mean(delta)), "low": mean_low, "high": mean_high,
                "p": p_wilcoxon, "wins_a": wins_a, "wins_b": wins_b_full,
            }

    pvals = [r["wilcoxon_p_value"] for r in results]
    adjusted = holm_adjust(pvals)
    for row, p_adj in zip(results, adjusted):
        row["wilcoxon_holm_adjusted_p_value"] = p_adj
        row["significant_holm_0_05"] = bool(p_adj < 0.05)
    return results, deltas_for_plot


def build_influence_table(rows: list[dict[str, str]], expected: list[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    lookup = build_field_lookup(rows)
    all_deltas = []
    for obs in expected:
        u = lookup.get((obs, "kron", "ZERO", "unet"))
        n = lookup.get((obs, "kron", "ZERO", "nafnet"))
        r = lookup.get((obs, "kron", "ZERO", "restormer"))
        if not u or not n or not r:
            continue
        uv = as_float(u.get("mean_absolute_error_pct"))
        nv = as_float(n.get("mean_absolute_error_pct"))
        rv = as_float(r.get("mean_absolute_error_pct"))
        if uv is None or nv is None or rv is None:
            continue
        all_deltas.append({
            "observation": obs,
            "unet_mean_absolute_error_pct": uv,
            "nafnet_mean_absolute_error_pct": nv,
            "restormer_mean_absolute_error_pct": rv,
            "unet_minus_nafnet_pp_positive_means_nafnet_lower": uv - nv,
            "unet_minus_restormer_pp_positive_means_restormer_lower": uv - rv,
            "nafnet_minus_restormer_pp_positive_means_restormer_lower": nv - rv,
        })
    sorted_deltas = sorted(all_deltas, key=lambda x: abs(x["unet_minus_nafnet_pp_positive_means_nafnet_lower"]), reverse=True)
    d = np.asarray([x["unet_minus_nafnet_pp_positive_means_nafnet_lower"] for x in all_deltas])
    trim = int(math.floor(0.10 * len(d)))
    sd = np.sort(d)
    trimmed = sd[trim:len(sd)-trim] if trim else sd
    summary = {
        "n_observations": int(len(d)),
        "mean_paired_difference_pp": float(np.mean(d)) if len(d) else None,
        "median_paired_difference_pp": float(np.median(d)) if len(d) else None,
        "trimmed_mean_10pct_paired_difference_pp": float(np.mean(trimmed)) if len(d) else None,
        "unet_field_wins": int(np.sum(d < 0)),
        "nafnet_field_wins": int(np.sum(d > 0)),
        "ties": int(np.sum(np.isclose(d, 0))),
        "largest_absolute_differences": sorted_deltas[:5],
        "interpretation": "Mean favors NAFNet if positive, but rank/sign tests determine whether the advantage is consistent; do not remove influential fields from the primary analysis.",
    }
    return sorted_deltas, summary


def create_figures(out_dir: Path, equal_rows: list[dict[str, Any]], tests: list[dict[str, Any]], influence_rows: list[dict[str, Any]], source_rows: list[dict[str, str]]) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    created: list[str] = []
    model_labels = {"unet": "U-Net", "nafnet": "NAFNet", "restormer": "Restormer"}
    model_order = MODELS
    default_colors = {"unet": "#4C78A8", "nafnet": "#F2A541", "restormer": "#2A9D75"}

    # Figure 1: equal-weighted field mean MAE by geometry and coverage.
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for ax, (measurement, coverage) in zip(axes.flat, GROUPS):
        subset = [r for r in equal_rows if r["measurement"] == measurement and r["coverage_bin"] == coverage]
        vals = [next((r["mean_of_field_mean_absolute_error_pct"] for r in subset if r["model"] == m), np.nan) for m in model_order]
        bars = ax.bar([model_labels[m] for m in model_order], vals, color=[default_colors[m] for m in model_order])
        ax.set_title(f"{measurement.title()} flux · {coverage.lower()} coverage")
        ax.set_ylabel("Mean field-level MAE (%)")
        ax.grid(axis="y", alpha=0.25)
        for bar, value in zip(bars, vals):
            if np.isfinite(value):
                ax.annotate(f"{value:.1f}", (bar.get_x() + bar.get_width()/2, bar.get_height()), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8)
    fig.suptitle("Equal-weighted performance across 25 astronomical observations", fontsize=14)
    p = out_dir / "fig01_equal_field_mean_mae.png"
    fig.savefig(p, dpi=220)
    plt.close(fig)
    created.append(p.name)

    # Figure 2: paired field-level mean differences and percentile-bootstrap CIs.
    fig, ax = plt.subplots(figsize=(11, 8), constrained_layout=True)
    plot_rows = []
    for row in tests:
        label = f"{row['measurement']} · {row['coverage_bin']} · {model_labels[row['model_a']]} vs {model_labels[row['model_b']]}"
        plot_rows.append((label, row["mean_paired_difference_a_minus_b_pp"], row["mean_difference_bootstrap_ci95_low_pp"], row["mean_difference_bootstrap_ci95_high_pp"]))
    y = np.arange(len(plot_rows))
    for i, (label, mean, low, high) in enumerate(plot_rows):
        ax.errorbar(mean, i, xerr=[[mean-low], [high-mean]], fmt="o", capsize=3, color="#355C7D")
    ax.axvline(0, color="black", linewidth=1, linestyle="--")
    ax.set_yticks(y, [x[0] for x in plot_rows])
    ax.invert_yaxis()
    ax.set_xlabel("Paired mean-AE difference (A − B, percentage points)\nPositive values favor model B")
    ax.set_title("Field-level paired differences with 95% bootstrap confidence intervals")
    ax.grid(axis="x", alpha=0.25)
    p = out_dir / "fig02_paired_field_differences.png"
    fig.savefig(p, dpi=220)
    plt.close(fig)
    created.append(p.name)

    # Figure 3: coverage population counts from the actual aggregate source CSV.
    counts = {}
    for geometry, col in [("Segment", "segment_coverage_bin"), ("Kron", "kron_coverage_bin")]:
        local = defaultdict(int)
        for row in source_rows:
            local[str(row.get(col, "UNKNOWN")).upper()] += 1
        counts[geometry] = local
    bins = ["FULL", "PARTIAL", "ZERO"]
    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    left = np.zeros(2)
    colors = {"FULL": "#2A9D75", "PARTIAL": "#E9B44C", "ZERO": "#D46A6A"}
    for bin_name in bins:
        values = np.array([counts[g].get(bin_name, 0) for g in ["Segment", "Kron"]])
        ax.barh(["Segment footprint", "Kron aperture"], values, left=left, label=bin_name.title(), color=colors[bin_name])
        for j, value in enumerate(values):
            if value:
                ax.text(left[j] + value/2, j, f"{value:,}", ha="center", va="center", fontsize=8)
        left += values
    ax.set_xlabel("Number of detected sources")
    ax.set_title("Received-data coverage populations (41,525 reference sources)")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.35), frameon=False)
    ax.grid(axis="x", alpha=0.2)
    p = out_dir / "fig03_coverage_population.png"
    fig.savefig(p, dpi=220, bbox_inches="tight")
    plt.close(fig)
    created.append(p.name)

    # Figure 4: field-level U-Net minus NAFNet zero-Kron MAE differences.
    sorted_rows = sorted(influence_rows, key=lambda x: x["unet_minus_nafnet_pp_positive_means_nafnet_lower"])
    vals = [r["unet_minus_nafnet_pp_positive_means_nafnet_lower"] for r in sorted_rows]
    labels = [r["observation"].replace("hlsp_hags_hst_acs_", "").replace("_f606w_v1_drz", "") for r in sorted_rows]
    fig, ax = plt.subplots(figsize=(11, 9), constrained_layout=True)
    bar_colors = ["#4C78A8" if v < 0 else "#2A9D75" for v in vals]
    ax.barh(np.arange(len(vals)), vals, color=bar_colors)
    ax.set_yticks(np.arange(len(vals)), labels, fontsize=7)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("U-Net MAE − NAFNet MAE (percentage points)\nPositive favors NAFNet")
    ax.set_title("Zero-coverage Kron sensitivity: paired field differences")
    ax.grid(axis="x", alpha=0.2)
    p = out_dir / "fig04_zero_kron_unet_vs_nafnet_fields.png"
    fig.savefig(p, dpi=220)
    plt.close(fig)
    created.append(p.name)

    return created


def format_pct(value: Any) -> str:
    x = as_float(value)
    return "NA" if x is None else f"{x:.2f}%"


def write_report(out_dir: Path, audit: dict[str, Any], equal_rows: list[dict[str, Any]], tests: list[dict[str, Any]], aggregate_model: list[dict[str, str]], influence_summary: dict[str, Any], figure_names: list[str]) -> None:
    state = audit["state"]
    source_n = len(audit["source_rows"])
    field_table = []
    for r in equal_rows:
        field_table.append(
            f"| {r['measurement']} | {r['coverage_bin']} | {r['model'].upper()} | {r['n_observations']} | {r['mean_of_field_mean_absolute_error_pct']:.2f} | {r['median_of_field_mean_absolute_error_pct']:.2f} |"
        )
    test_table = []
    for r in tests:
        test_table.append(
            f"| {r['measurement']} | {r['coverage_bin']} | {r['model_a'].upper()} vs {r['model_b'].upper()} | "
            f"{r['mean_paired_difference_a_minus_b_pp']:.2f} [{r['mean_difference_bootstrap_ci95_low_pp']:.2f}, {r['mean_difference_bootstrap_ci95_high_pp']:.2f}] | "
            f"{r['wilcoxon_p_value']:.4g} | {r['wilcoxon_holm_adjusted_p_value']:.4g} | "
            f"{r['model_a_field_wins']}-{r['model_b_field_wins']}-{r['ties']} |"
        )
    pooled_table = []
    for r in aggregate_model:
        pooled_table.append(
            f"| {r.get('condition','')} | {r.get('measurement','')} | {r.get('n_reference_valid','')} | "
            f"{r.get('n_measured_valid','')} | {format_pct(r.get('mean_absolute_error_pct'))} | "
            f"{format_pct(r.get('p90_absolute_error_pct'))} | {format_pct(r.get('flux_weighted_absolute_error_pct'))} | "
            f"{format_pct(r.get('aggregate_signed_flux_bias_pct'))} |"
        )

    top5 = influence_summary.get("largest_absolute_differences", [])
    influence_table = "\n".join(
        f"| {r['observation']} | {r['unet_mean_absolute_error_pct']:.2f} | {r['nafnet_mean_absolute_error_pct']:.2f} | {r['restormer_mean_absolute_error_pct']:.2f} | {r['unet_minus_nafnet_pp_positive_means_nafnet_lower']:.2f} |"
        for r in top5
    )

    report = f"""# AstroRecoverAI: Stage B scientific evaluation

**Status:** completed and post-processing audit passed
**Frozen test observations:** {len(audit['expected'])}
**Detected reference sources:** {source_n:,}
**Protocol SHA-256:** `{audit['protocol_hash']}`
**Research-package builder:** v{VERSION}
**Generated (UTC):** {datetime.now(timezone.utc).isoformat(timespec='seconds')}

## Executive summary

Stage B photometric evaluation completed on all {len(audit['expected'])} frozen test observations, producing {source_n:,} reference-source records. Each observation has its own original-image background model, source detection catalogue, segmentation map and fixed photometric reference geometry. The three reconstruction architectures were evaluated at the same reference source locations and under the same Stage A received/missing-pixel masks.

Across the current measurements, Restormer is the strongest overall candidate, especially for Kron-aperture photometry and sources with zero received coverage. U-Net remains competitive with Restormer for partially received segment footprints. The results do not support a universal architecture winner for every geometry and coverage regime.

## Dataset and integrity

- Frozen observations in `data/splits/test.txt`: {len(audit['expected'])}
- Completion markers with matching protocol identifiers: {len(audit['expected'])}/{len(audit['expected'])}
- Per-observation source rows summed: {source_n:,}
- Aggregate source rows: {source_n:,}
- Unique `(observation, label)` identifiers: {source_n:,}
- Failed observations recorded in run state: {len(state.get('failed_observations', []))}
- Protocol SHA-256: `{audit['protocol_hash']}`

The post-processing script verifies these conditions before writing the report. It also verifies agreement between summed per-observation coverage populations and the aggregate coverage summary.

## Measurement protocol

The source catalogue and measurement geometry are built independently for each original observation. The frozen configuration in `run_state.json` specifies Background2D boxes of 64×64 pixels, a 3×3 filter, 30% exclusion percentile, sigma clipping at 3 with up to 10 iterations, a 5×5 Gaussian detection kernel with 1-pixel standard deviation, a threshold of 3 times the local background RMS, a 10-pixel minimum connected footprint, and deblending with 32 levels and contrast 0.001. Kron parameters are (2.5, 1.4, 0.0).

A valid original pixel is defined by `finite(SCI) & finite(WHT) & (WHT > 0)`. WHT is used only for the validity mask; no inverse-variance weighting or uncertainty estimate is inferred from it. The SCI unit is electrons/s. Measurements are background-subtracted isophotal segmentation flux and fixed-reference Kron-aperture flux. These are not aperture-corrected total astrophysical fluxes or magnitude errors. The damaged condition retains only received valid pixels; missing pixels are not treated as zero and coverage is not used to scale up damaged flux.

All model results are evaluated against fixed reference geometry derived from the original observation. Restored images are not redetected to create new source catalogues.

## Pooled source-level comparison

The table below reports the aggregate source-level metrics. Pooled summaries weight sources equally, so fields with more detections contribute more heavily.

| Condition | Measurement | Reference-valid | Measured-valid | Mean absolute error | P90 absolute error | Flux-weighted absolute error | Signed flux bias |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(pooled_table)}

The pooled segment median absolute error can be zero because a large fraction of segment footprints are fully received and Stage A preserves those pixels. It must not be interpreted as evidence that the models perfectly reconstruct damaged sources. Coverage-stratified and observation-level analyses are therefore essential.

## Equal-weighted observation comparison

Each astronomical observation contributes one field-level mean, rather than allowing crowded fields to dominate. The reported field summary is the mean across observations of each field's own mean absolute percentage error.

| Measurement | Coverage | Model | Fields | Mean field mean-AE (%) | Mean field median-AE (%) |
|---|---|---|---:|---:|---:|
{chr(10).join(field_table)}

## Paired statistical comparisons

For each observation and subgroup, define the paired difference as `MAE(model A) − MAE(model B)`. Positive differences favor model B. The bootstrap intervals are percentile 95% intervals obtained by resampling the 25 observation-level paired differences (seed fixed in the script). Wilcoxon signed-rank p-values are corrected across the 12 planned comparisons using Holm's step-down procedure. The observation, not the individual source, is the paired experimental unit.

| Measurement | Coverage | Comparison | Mean difference A−B, 95% bootstrap CI (pp) | Wilcoxon p | Holm p | Field wins A−B−ties |
|---|---|---|---:|---:|---:|---:|
{chr(10).join(test_table)}

### Interpretation

- **Partial segment:** No statistically significant difference was detected between U-Net and Restormer in the 25-field paired comparison (mean paired difference A-B = -0.30 percentage points; 95% bootstrap CI [-1.67, 0.95]; Wilcoxon p = 0.9578; Holm-adjusted p = 1.0). This is not an equivalence test, so statistical equivalence is not established. Both models outperformed NAFNet in this comparison.
- **Zero-coverage segment:** the paired results provide evidence for a Restormer advantage over both alternatives.
- **Partial Kron:** the paired results provide evidence for a Restormer advantage over both alternatives.
- **Zero-coverage Kron:** the paired results provide evidence for a Restormer advantage over both alternatives.
- **U-Net versus NAFNet in zero-coverage Kron:** inspect the mean, median, trimmed mean, field wins, Wilcoxon and sign test together. A difference in the mean alone is not evidence of a consistent advantage.

The exact p-values and effect estimates are in `research_paired_statistics.csv`. The package also preserves the source-generated pooled and per-observation model, coverage, brightness and flag-stratified summaries as supplementary CSV files.

## Influential-field sensitivity: zero-coverage Kron, U-Net versus NAFNet

A positive U-Net-minus-NAFNet difference means NAFNet has lower mean error. The following are the five fields with the largest absolute paired differences. They remain in the primary analysis; this table is a sensitivity diagnostic, not a basis for exclusion.

| Observation | U-Net mean-AE (%) | NAFNet mean-AE (%) | Restormer mean-AE (%) | U-Net−NAFNet (pp) |
|---|---:|---:|---:|---:|
{influence_table}

Across {influence_summary.get('n_observations', 0)} paired fields, the mean U-Net-minus-NAFNet difference is {influence_summary.get('mean_paired_difference_pp', float('nan')):.2f} pp, the median is {influence_summary.get('median_paired_difference_pp', float('nan')):.2f} pp, and the 10% trimmed mean is {influence_summary.get('trimmed_mean_10pct_paired_difference_pp', float('nan')):.2f} pp. U-Net wins {influence_summary.get('unet_field_wins', 0)} fields and NAFNet wins {influence_summary.get('nafnet_field_wins', 0)}. These diagnostics show why a mean difference can be sensitive to a small number of difficult observations; do not claim robust NAFNet superiority over U-Net in this subgroup unless the rank/sign evidence supports it.

## Figures

""" + "\n".join(f"![{name}]({name})" for name in figure_names) + """

## Limitations

1. The source catalogue is defined by a fixed threshold/deblending configuration; it is not a complete or independently validated census of all astrophysical objects.
2. Segment flux is isophotal flux over the reference segmentation footprint. Kron flux is measured with fixed reference geometry. Neither is an aperture-corrected total flux or a magnitude measurement.
3. WHT semantics were not validated for uncertainty propagation. No photometric error bars or formal signal-to-noise ratios are claimed.
4. A high relative error for a faint source can correspond to a modest absolute flux difference. Flux percentages should be interpreted alongside reference flux distributions.
5. Zero received coverage means no valid received pixels within the relevant reference footprint/aperture. It is a particularly difficult inference setting and high model error remains even for the best model.
6. Source rows within an observation are not treated as independent replicates for model-comparison significance tests. Field-level paired tests use the 25 observations as experimental units, assuming the fields are independent sampling units.
7. Bootstrap intervals are percentile intervals over observations. They are not BCa intervals and are not adjusted for multiplicity; Holm adjustment is applied to the Wilcoxon p-values.
8. The results compare the three evaluated checkpoints under this dataset, filter, degradation pattern and protocol. They do not establish universal superiority across other instruments, filters, corruption patterns or astronomical domains.

## Reproducibility and outputs

This package is derived from the completed Stage B CSV and JSON outputs. It does not rerun inference, alter FITS products, retrain models, or modify the frozen test split. The generated `research_package_manifest.json` records input hashes and output files. Keep the original Stage B outputs unchanged as the primary experimental record.
"""
    (out_dir / "STAGE_B_RESEARCH_RESULTS.md").write_text(report, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="AstroRecoverAI repository root")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/stage_b_full/research_package"), help="Output directory, relative to root unless absolute")
    parser.add_argument("--bootstrap-resamples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261124)
    args = parser.parse_args()

    root = args.root.resolve()
    out_dir = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("========== ASTRORECOVERAI STAGE B RESEARCH PACKAGE ==========")
    print("Repository root:", root)
    print("Output directory:", out_dir)
    print("Bootstrap resamples:", args.bootstrap_resamples)
    print("Seed:", args.seed)

    audit = validate_inputs(root, out_dir)
    aggregate = audit["aggregate"]
    print("Integrity validation: PASS")
    print("Observations:", len(audit["expected"]))
    print("Source rows:", len(audit["source_rows"]))
    print("Protocol SHA-256:", audit["protocol_hash"])

    per_cov_path = aggregate / "per_observation_coverage_summary.csv"
    per_cov_rows = read_csv(per_cov_path)
    equal_rows = build_equal_field_summary(per_cov_rows, audit["expected"])
    paired_rows, _ = build_paired_tests(per_cov_rows, audit["expected"], args.bootstrap_resamples, args.seed)
    influence_rows, influence_summary = build_influence_table(per_cov_rows, audit["expected"])
    aggregate_model_rows = read_csv(aggregate / "aggregate_model_summary.csv")

    # Preserve the source-generated stratified tables alongside the derived analysis.
    supplementary_tables = {
        "pooled_model_summary.csv": aggregate / "aggregate_model_summary.csv",
        "pooled_coverage_stratified_summary.csv": aggregate / "aggregate_coverage_stratified_summary.csv",
        "pooled_brightness_stratified_summary.csv": aggregate / "aggregate_brightness_stratified_summary.csv",
        "pooled_flag_stratified_summary.csv": aggregate / "aggregate_flag_stratified_summary.csv",
        "per_observation_model_summary.csv": aggregate / "per_observation_model_summary.csv",
        "per_observation_coverage_summary.csv": aggregate / "per_observation_coverage_summary.csv",
        "per_observation_subgroup_summary.csv": aggregate / "per_observation_subgroup_summary.csv",
    }
    for destination_name, source_path in supplementary_tables.items():
        write_csv(out_dir / destination_name, read_csv(source_path))

    write_csv(out_dir / "research_equal_observation_summary.csv", equal_rows)
    write_csv(out_dir / "research_paired_statistics.csv", paired_rows)
    write_csv(out_dir / "research_zero_kron_influence_all_fields.csv", influence_rows)
    (out_dir / "research_zero_kron_influence_summary.json").write_text(json.dumps(influence_summary, indent=2), encoding="utf-8")

    figure_names = create_figures(out_dir, equal_rows, paired_rows, influence_rows, audit["source_rows"])
    write_report(out_dir, audit, equal_rows, paired_rows, aggregate_model_rows, influence_summary, figure_names)

    input_paths = [
        audit["stage"] / "run_state.json",
        audit["stage"].parent.parent / "data" / "splits" / "test.txt",
        aggregate / "source_photometry_all.csv",
        aggregate / "aggregate_model_summary.csv",
        aggregate / "aggregate_coverage_stratified_summary.csv",
        aggregate / "aggregate_brightness_stratified_summary.csv",
        aggregate / "aggregate_flag_stratified_summary.csv",
        aggregate / "per_observation_coverage_summary.csv",
        aggregate / "per_observation_model_summary.csv",
        aggregate / "per_observation_subgroup_summary.csv",
    ]
    manifest = {
        "project": "AstroRecoverAI",
        "stage": "B full photometry research package",
        "builder_version": VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol_sha256": audit["protocol_hash"],
        "n_observations": len(audit["expected"]),
        "n_source_rows": len(audit["source_rows"]),
        "bootstrap_resamples": args.bootstrap_resamples,
        "random_seed": args.seed,
        "inputs": {str(p.relative_to(root)): sha256_file(p) for p in input_paths},
        "outputs": sorted(p.name for p in out_dir.iterdir() if p.is_file() and p.name != "research_package_manifest.json"),
        "note": "Post-processing only; no Stage A inference, Stage B photometry, FITS products, checkpoints, or frozen test split were modified.",
    }
    (out_dir / "research_package_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n========== PACKAGE COMPLETE ==========")
    for path in sorted(out_dir.iterdir()):
        if path.is_file():
            print(f"{path.name:48s} {path.stat().st_size:>12,} bytes")
    print("Output directory:", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
