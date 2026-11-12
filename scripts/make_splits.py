#!/usr/bin/env python3
"""Create leakage-aware HAGS splits from the validated image manifest.

The ARP-MADORE0942-313A and -313B products are kept in one group because
metadata and WCS footprint inspection indicate they are related/overlapping
pointings. Other targets remain separate groups unless additional relationships
are established during review.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/processed/HAGS/hags_usable_manifest.csv"
GROUP_MANIFEST = ROOT / "data/processed/HAGS/hags_group_manifest.csv"
SPLIT_DIR = ROOT / "data/splits"
METADATA = SPLIT_DIR / "split_metadata.json"


def load_valid_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    valid = [row for row in rows if row.get("status", "").upper() == "VALID"]
    if not valid:
        raise RuntimeError("No VALID rows found in the usable manifest.")
    for row in valid:
        if not row.get("filename") or not row.get("target"):
            raise ValueError("Every VALID row must have filename and target.")
    filenames = [row["filename"] for row in valid]
    if len(filenames) != len(set(filenames)):
        raise ValueError("Duplicate filenames found in the usable manifest.")
    return valid


def build_group_id(target: str, available_targets: set[str]) -> str:
    """Merge A/B component names only when both exact suffix variants exist."""
    normalized = target.strip().upper()
    match = re.fullmatch(r"(.+?)([AB])", normalized)
    if match:
        parent, suffix = match.groups()
        other = parent + ("B" if suffix == "A" else "A")
        if other in available_targets:
            return parent
    return normalized


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train", type=float, default=0.70)
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    proportions = (args.train, args.val, args.test)
    if any(value <= 0 for value in proportions):
        raise ValueError("All split proportions must be greater than zero.")
    if abs(sum(proportions) - 1.0) > 1e-9:
        raise ValueError("--train + --val + --test must equal 1.0")

    rows = load_valid_rows(MANIFEST)
    available_targets = {row["target"].strip().upper() for row in rows}

    grouped_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        group_id = build_group_id(row["target"], available_targets)
        grouped_rows[group_id].append(row)

    group_ids = sorted(grouped_rows)
    rng = random.Random(args.seed)
    shuffled = group_ids.copy()
    rng.shuffle(shuffled)

    n_groups = len(shuffled)
    n_train = int(n_groups * args.train)
    n_val = int(n_groups * args.val)
    # Give any rounding remainder to test so no group is lost.
    n_test = n_groups - n_train - n_val
    if min(n_train, n_val, n_test) < 1:
        raise ValueError("Not enough independent groups for these split proportions.")

    assignments: dict[str, str] = {}
    for group_id in shuffled[:n_train]:
        assignments[group_id] = "train"
    for group_id in shuffled[n_train:n_train + n_val]:
        assignments[group_id] = "val"
    for group_id in shuffled[n_train + n_val:]:
        assignments[group_id] = "test"

    # Verify that every group is assigned exactly once.
    if set(assignments) != set(group_ids):
        raise RuntimeError("Internal error: some groups were not assigned.")

    # Prepare image-level lists while preserving the manifest order.
    split_files: dict[str, list[str]] = {name: [] for name in ("train", "val", "test")}
    output_rows = []
    for row in rows:
        group_id = build_group_id(row["target"], available_targets)
        split = assignments[group_id]
        split_files[split].append(row["filename"])
        output_rows.append({
            "filename": row["filename"],
            "target": row["target"],
            "group_id": group_id,
            "split": split,
        })

    # Assert no group can appear in more than one split.
    group_splits: dict[str, set[str]] = defaultdict(set)
    for row in output_rows:
        group_splits[row["group_id"]].add(row["split"])
    leaking = {group: values for group, values in group_splits.items() if len(values) != 1}
    if leaking:
        raise RuntimeError(f"Group leakage detected: {leaking}")

    print("=== HAGS GROUPED SPLIT PLAN ===")
    print(f"Valid images: {len(rows)}")
    print(f"Independent groups: {n_groups}")
    print(f"Group counts: train={n_train}, val={n_val}, test={n_test}")
    print("Image counts:")
    for name in ("train", "val", "test"):
        print(f"  {name}: {len(split_files[name])} images")
    print("Grouped targets:")
    for group_id, members in sorted(grouped_rows.items()):
        if len(members) > 1:
            print(f"  {group_id}: {[item['target'] for item in members]} -> {assignments[group_id]}")

    if args.dry_run:
        print("\nDry run only. No split files were written.")
        return

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    GROUP_MANIFEST.parent.mkdir(parents=True, exist_ok=True)

    with GROUP_MANIFEST.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["filename", "target", "group_id", "split"])
        writer.writeheader()
        writer.writerows(output_rows)

    for split_name, filenames in split_files.items():
        split_path = SPLIT_DIR / f"{split_name}.txt"
        split_path.write_text("\n".join(filenames) + "\n", encoding="utf-8")

    metadata = {
        "seed": args.seed,
        "proportions": {"train": args.train, "val": args.val, "test": args.test},
        "valid_image_count": len(rows),
        "independent_group_count": n_groups,
        "group_counts": {"train": n_train, "val": n_val, "test": n_test},
        "image_counts": {name: len(files) for name, files in split_files.items()},
        "grouping_rule": "Merge terminal A/B target variants only when both exact variants exist; all other targets remain separate.",
        "special_group_note": "ARP-MADORE0942-313A and ARP-MADORE0942-313B are assigned together based on shared parent designation and inspected overlapping WCS footprints.",
        "manifest": str(MANIFEST.relative_to(ROOT)),
    }
    METADATA.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print("\nWrote:")
    print(f"  {GROUP_MANIFEST.relative_to(ROOT)}")
    for name in ("train", "val", "test"):
        print(f"  {(SPLIT_DIR / (name + '.txt')).relative_to(ROOT)}")
    print(f"  {METADATA.relative_to(ROOT)}")
    print("Group leakage check: PASS")


if __name__ == "__main__":
    main()
