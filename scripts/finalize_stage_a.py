#!/usr/bin/env python
"""Audit and aggregate the 25-observation AstroRecoverAI Stage A evaluation.

Expected layout:
  outputs/stage_a/<model>/<stem>/summary.json            (pilot observation)
  outputs/stage_a_remaining24/<model>/<stem>/summary.json (remaining observations)

The script performs independent FITS read-back checks for all 75 products and
writes per-product audits, per-observation metrics, aggregate model metrics,
metric winner counts, and a JSON run summary under reports/stage_a_final/.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from astrorecover.inference.fits_recovery import make_observation_loss_mask  # noqa: E402

MODELS = ("unet", "nafnet", "restormer")
REQUIRED_OUTPUT_HDUS = (
    "SCI_DAMAGED", "SCI_RECOVERED", "CHUNK_RECEIVED", "RECOVERY_MASK"
)


def _read_names(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    names = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not names or len(names) != len(set(names)):
        raise ValueError(f"Test split is empty or contains duplicates: {path}")
    return names


def _equal(a: Any, b: Any) -> bool:
    """Compare numeric, string, object, and structured FITS table arrays."""
    if a is None or b is None:
        return a is None and b is None
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return False
    a_names, b_names = a.dtype.names, b.dtype.names
    if a_names or b_names:
        if not a_names or a_names != b_names:
            return False
        return all(_equal(a[name], b[name]) for name in a_names)
    if a.dtype.kind == "O" or b.dtype.kind == "O":
        return all(_equal(x, y) for x, y in zip(a.flat, b.flat))
    if a.dtype.kind in "fc" or b.dtype.kind in "fc":
        try:
            return bool(np.array_equal(a, b, equal_nan=True))
        except TypeError:
            return bool(np.array_equal(a, b))
    return bool(np.array_equal(a, b))


def _header_signature(header: fits.Header) -> list[tuple[str, str, str]]:
    """Preserve ordered cards/comments, excluding writer-added checksum cards."""
    return [
        (str(card.keyword), repr(card.value), str(card.comment))
        for card in header.cards
        if card.keyword not in {"CHECKSUM", "DATASUM"}
    ]


def _metric(summary: dict[str, Any], space: str, name: str) -> float:
    value = summary["metrics_on_missing_valid_pixels"][space][name]
    if value is None or not math.isfinite(float(value)):
        raise ValueError(f"Non-finite or missing metric {space}.{name}")
    return float(value)


def _summary_path(root: Path, output_root: Path, model: str, filename: str) -> Path:
    return output_root / model / Path(filename).stem / "summary.json"


def _audit_one(
    source_path: Path,
    product_path: Path,
    summary: dict[str, Any],
    *,
    filename: str,
    model: str,
) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    with fits.open(source_path, memmap=False, lazy_load_hdus=False) as source:
        if "SCI" not in source or "WHT" not in source:
            raise ValueError("Source FITS lacks SCI or WHT")
        source_sci = np.array(source["SCI"].data, copy=True)
        source_wht = np.array(source["WHT"].data, copy=True)
        valid = np.isfinite(source_sci) & np.isfinite(source_wht) & (source_wht > 0)
        source_headers = [_header_signature(hdu.header) for hdu in source]
        source_names = [hdu.name for hdu in source]

        tx = summary["transmission_simulation"]
        chunk_size = int(tx["chunk_size_pixels"])
        seed = int(tx["seed"])
        loss_ratio = float(tx["requested_loss_ratio"])
        expected_received, expected_missing, missing_ids, chunks = make_observation_loss_mask(
            source_sci.shape,
            chunk_size=chunk_size,
            loss_ratio=loss_ratio,
            seed=seed,
        )
        if len(missing_ids) != int(tx["missing_chunks"]):
            raise ValueError("Summary missing-chunk count disagrees with regenerated mask")
        if len(chunks) != int(tx["total_chunks"]):
            raise ValueError("Summary total-chunk count disagrees with regenerated geometry")

        with fits.open(product_path, memmap=False, lazy_load_hdus=False) as product:
            missing_hdus = [name for name in REQUIRED_OUTPUT_HDUS if name not in product]
            if missing_hdus:
                raise ValueError(f"Missing output HDUs: {missing_hdus}")
            if len(product) < len(source):
                raise ValueError("Output has fewer HDUs than source")

            # Original HDUs remain in the same order, with original data and header cards.
            original_data_ok = True
            original_headers_ok = True
            for idx, src_hdu in enumerate(source):
                out_hdu = product[idx]
                if src_hdu.name != out_hdu.name:
                    original_data_ok = False
                    original_headers_ok = False
                    break
                original_data_ok &= _equal(src_hdu.data, out_hdu.data)
                original_headers_ok &= (
                    source_headers[idx] == _header_signature(out_hdu.header)
                )
            checks["original_hdu_data_unchanged"] = bool(original_data_ok)
            checks["original_hdu_headers_unchanged_except_checksums"] = bool(original_headers_ok)
            if not original_data_ok:
                raise AssertionError("One or more original HDU data arrays changed")
            if not original_headers_ok:
                raise AssertionError("One or more original HDU headers changed beyond CHECKSUM/DATASUM")

            recovered = np.asarray(product["SCI_RECOVERED"].data)
            damaged = np.asarray(product["SCI_DAMAGED"].data)
            received_raw = np.asarray(product["CHUNK_RECEIVED"].data)
            recovery_raw = np.asarray(product["RECOVERY_MASK"].data)
            if recovered.shape != source_sci.shape or damaged.shape != source_sci.shape:
                raise ValueError("Recovered/damaged SCI shape differs from source")
            if received_raw.shape != source_sci.shape or recovery_raw.shape != source_sci.shape:
                raise ValueError("Mask shape differs from source")
            if not np.isin(received_raw, (0, 1)).all() or not np.isin(recovery_raw, (0, 1)).all():
                raise ValueError("Mask HDUs contain values other than 0/1")

            received = received_raw.astype(bool, copy=False)
            recovery_mask = recovery_raw.astype(bool, copy=False)
            expected_recovery = valid & expected_missing

            checks["global_received_mask_matches_seed"] = bool(np.array_equal(received, expected_received))
            checks["recovery_mask_matches_valid_and_missing"] = bool(np.array_equal(recovery_mask, expected_recovery))
            checks["received_sci_preserved_exactly"] = _equal(recovered[received], source_sci[received])
            checks["originally_invalid_sci_preserved"] = _equal(recovered[~valid], source_sci[~valid])
            checks["reconstructed_pixels_finite"] = bool(np.isfinite(recovered[recovery_mask]).all())
            checks["damaged_received_pixels_preserved"] = _equal(damaged[received], source_sci[received])
            checks["damaged_missing_pixels_nan"] = bool(np.isnan(damaged[~received]).all())
            checks["same_expected_loss_pattern"] = bool(np.array_equal(received, expected_received))

            if not all(checks.values()):
                failed = [name for name, passed in checks.items() if not passed]
                raise AssertionError(f"Failed integrity checks: {failed}")

            checksum_ok = True
            for hdu in product:
                if "CHECKSUM" in hdu.header and hdu.verify_checksum() != 1:
                    checksum_ok = False
                if "DATASUM" in hdu.header and hdu.verify_datasum() != 1:
                    checksum_ok = False
            checks["fits_checksums_valid"] = checksum_ok
            if not checksum_ok:
                raise AssertionError("One or more FITS CHECKSUM/DATASUM values failed")

    # Summary flags are supporting evidence, not a substitute for the read-back checks above.
    flags = summary.get("integrity", {})
    checks["summary_integrity_flags_consistent"] = bool(
        flags.get("received_sci_preserved_exactly") is True
        and flags.get("originally_invalid_sci_preserved") is True
        and flags.get("validity_sidechannel_verified_against_sci_wht") is True
    )
    if not checks["summary_integrity_flags_consistent"]:
        raise AssertionError("Summary integrity flags are absent or false")

    obs = summary["observation"]
    return {
        "filename": filename,
        "model": model,
        "status": "PASS",
        "shape": "x".join(map(str, obs["shape"])),
        "valid_pixels": int(obs["valid_pixels"]),
        "missing_valid_pixels": int(obs["missing_valid_pixels_scored"]),
        "received_pixels": int(obs["received_pixels"]),
        "missing_chunks": int(tx["missing_chunks"]),
        "total_chunks": int(tx["total_chunks"]),
        "checks_passed": sum(checks.values()),
        "checks_total": len(checks),
        **{f"check_{key}": value for key, value in checks.items()},
    }


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for model in MODELS:
        group = [row for row in rows if row["model"] == model]
        weights = np.asarray([r["missing_valid_pixels"] for r in group], dtype=np.float64)
        count = int(weights.sum())
        if len(group) != 25 or count <= 0:
            raise ValueError(f"Expected 25 metric rows for {model}; found {len(group)}")

        def weighted(space: str, metric: str, transform=None) -> float:
            values = np.asarray([r[f"{space}_{metric}"] for r in group], dtype=np.float64)
            if transform is not None:
                values = transform(values)
            return float(np.sum(values * weights) / count)

        psnr = np.asarray([r["normalized_asinh_psnr_db"] for r in group], dtype=np.float64)
        sci_targets = float(sum(r["sci_target_sum"] for r in group))
        sci_predictions = float(sum(r["sci_prediction_sum"] for r in group))
        total_flux_error = (
            abs(sci_predictions - sci_targets) / abs(sci_targets) * 100.0
            if abs(sci_targets) > 1e-12 else None
        )
        per_obs_flux = np.asarray([r["sci_sum_error_percent"] for r in group], dtype=np.float64)

        result.append({
            "model": model,
            "observations": len(group),
            "missing_valid_pixels_scored": count,
            "asinh_pixel_weighted_mae": weighted("asinh", "mae"),
            "asinh_pixel_weighted_rmse": math.sqrt(weighted("asinh", "rmse", np.square)),
            "asinh_pixel_weighted_bias": weighted("asinh", "bias"),
            "mean_observation_psnr_db": float(np.mean(psnr)),
            "median_observation_psnr_db": float(np.median(psnr)),
            "min_observation_psnr_db": float(np.min(psnr)),
            "max_observation_psnr_db": float(np.max(psnr)),
            "sci_pixel_weighted_mae": weighted("sci", "mae"),
            "sci_pixel_weighted_rmse": math.sqrt(weighted("sci", "rmse", np.square)),
            "sci_pixel_weighted_bias": weighted("sci", "bias"),
            "combined_missing_region_sci_sum_error_percent": total_flux_error,
            "mean_observation_sci_sum_error_percent": float(np.mean(per_obs_flux)),
            "median_observation_sci_sum_error_percent": float(np.median(per_obs_flux)),
        })
    return result


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-split", type=Path, default=ROOT / "data/splits/test.txt")
    parser.add_argument("--pilot-dir", type=Path, default=ROOT / "outputs/stage_a")
    parser.add_argument("--remaining-dir", type=Path, default=ROOT / "outputs/stage_a_remaining24")
    parser.add_argument("--image-dir", type=Path, default=ROOT / "data/raw/HAGS/images")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports/stage_a_final")
    args = parser.parse_args()

    names = _read_names(args.test_split)
    if len(names) != 25:
        raise ValueError(f"Expected frozen 25-observation test split, found {len(names)}")

    audit_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    print("========== ASTRORECOVERAI STAGE A FINAL AUDIT ==========")
    print(f"Observations: {len(names)} | Models: {len(MODELS)} | Products expected: {len(names) * len(MODELS)}")

    for obs_index, filename in enumerate(names):
        output_root = args.pilot_dir if obs_index == 0 else args.remaining_dir
        source_path = args.image_dir / filename
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        print(f"\n[{obs_index + 1:02d}/25] {filename}")

        for model in MODELS:
            summary_path = _summary_path(ROOT, output_root, model, filename)
            try:
                if not summary_path.is_file():
                    raise FileNotFoundError(f"Summary not found: {summary_path}")
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                output_value = summary.get("outputs", {}).get("recovered_fits")
                product_path = Path(output_value) if output_value else (
                    summary_path.parent / f"{Path(filename).stem}_{model}_recovered.fits"
                )
                if not product_path.is_absolute():
                    product_path = ROOT / product_path
                audit = _audit_one(
                    source_path, product_path, summary,
                    filename=filename, model=model,
                )
                audit_rows.append(audit)

                obs = summary["observation"]
                tx = summary["transmission_simulation"]
                norm = summary["metrics_on_missing_valid_pixels"]["normalized_asinh"]
                sci = summary["metrics_on_missing_valid_pixels"]["original_sci_units"]
                metric_rows.append({
                    "filename": filename,
                    "model": model,
                    "height": int(obs["shape"][0]),
                    "width": int(obs["shape"][1]),
                    "valid_pixels": int(obs["valid_pixels"]),
                    "missing_valid_pixels": int(obs["missing_valid_pixels_scored"]),
                    "missing_chunks": int(tx["missing_chunks"]),
                    "total_chunks": int(tx["total_chunks"]),
                    "asinh_mae": float(norm["mae"]),
                    "asinh_rmse": float(norm["rmse"]),
                    "asinh_bias": float(norm["bias_prediction_minus_target"]),
                    "normalized_asinh_psnr_db": float(norm["psnr_db"]),
                    "sci_mae": float(sci["mae"]),
                    "sci_rmse": float(sci["rmse"]),
                    "sci_bias": float(sci["bias_prediction_minus_target"]),
                    "sci_target_sum": float(sci["target_missing_region_sci_sum"]),
                    "sci_prediction_sum": float(sci["prediction_missing_region_sci_sum"]),
                    "sci_sum_error_percent": float(sci["relative_missing_region_sci_sum_error_percent"]),
                })
                print(f"  {model.upper():9s} PASS | asinh MAE={norm['mae']:.6f} | SCI MAE={sci['mae']:.8g}")
            except Exception as exc:  # continue auditing all products and report every failure
                failures.append({"filename": filename, "model": model, "error": f"{type(exc).__name__}: {exc}"})
                audit_rows.append({"filename": filename, "model": model, "status": "FAIL", "error": f"{type(exc).__name__}: {exc}"})
                print(f"  {model.upper():9s} FAIL | {type(exc).__name__}: {exc}")

    # Per-observation winner counts are computed only when all three models are present.
    winner_rows: list[dict[str, Any]] = []
    for metric, direction in (("asinh_mae", "min"), ("asinh_rmse", "min"), ("normalized_asinh_psnr_db", "max"), ("sci_mae", "min"), ("sci_sum_error_percent", "min")):
        wins = {model: 0 for model in MODELS}
        for filename in names:
            group = [r for r in metric_rows if r["filename"] == filename]
            if len(group) != 3:
                continue
            best_value = (min if direction == "min" else max)(r[metric] for r in group)
            for row in group:
                if math.isclose(row[metric], best_value, rel_tol=1e-10, abs_tol=1e-12):
                    wins[row["model"]] += 1
        for model in MODELS:
            winner_rows.append({"metric": metric, "direction": direction, "model": model, "observation_wins": wins[model]})

    args.report_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.report_dir / "fit_product_integrity_audit.csv", audit_rows)
    if metric_rows:
        _write_csv(args.report_dir / "per_observation_model_metrics.csv", metric_rows)
    if len(metric_rows) == 75:
        aggregates = _aggregate(metric_rows)
        _write_csv(args.report_dir / "aggregate_model_metrics.csv", aggregates)
        _write_csv(args.report_dir / "per_observation_wins.csv", winner_rows)
    else:
        aggregates = []

    result = {
        "test_observations_expected": 25,
        "models": list(MODELS),
        "products_expected": 75,
        "products_audited": len(audit_rows),
        "products_passed": sum(row.get("status") == "PASS" for row in audit_rows),
        "products_failed": len(failures),
        "metric_rows_collected": len(metric_rows),
        "aggregate_metrics_generated": bool(aggregates),
        "failures": failures,
        "aggregation_notes": [
            "MAE, bias and MSE are aggregated using missing-valid-pixel counts as weights; aggregate RMSE is sqrt(weighted MSE).",
            "PSNR is reported as mean/median/min/max of per-observation PSNR because each observation has its own valid-pixel data range.",
            "Combined SCI sum error is computed from sums of predicted and target missing-region SCI across all observations; mean/median per-observation percentages are also reported.",
            "The 25 frozen test observations were not used for training or checkpoint selection in this script.",
        ],
        "aggregate_model_metrics": aggregates,
    }
    (args.report_dir / "stage_a_final_summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )

    print("\n========== FINAL AUDIT SUMMARY ==========")
    print(f"Products: {result['products_passed']}/{result['products_expected']} passed")
    print(f"Failures: {result['products_failed']}")
    print(f"Metric rows: {result['metric_rows_collected']}/75")
    print(f"Reports: {args.report_dir}")
    if aggregates:
        print("\nAggregate model metrics (pixel-weighted except PSNR):")
        for row in aggregates:
            print(
                f"  {row['model'].upper():9s} "
                f"asinh MAE={row['asinh_pixel_weighted_mae']:.6f} "
                f"RMSE={row['asinh_pixel_weighted_rmse']:.6f} "
                f"SCI MAE={row['sci_pixel_weighted_mae']:.8g} "
                f"SCI sum error={row['combined_missing_region_sci_sum_error_percent']:.4f}%"
            )
    return 1 if failures or len(metric_rows) != 75 else 0


if __name__ == "__main__":
    raise SystemExit(main())
