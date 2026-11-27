# -*- coding: utf-8 -*-
"""Validate source-disjoint split files and fail on leakage."""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Dict, List


SPLITS = ("train", "val", "test")


def load_split(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("split") != path.stem:
        raise ValueError(f"{path}: split field does not match filename")
    if not isinstance(payload.get("sources"), list) or not payload["sources"]:
        raise ValueError(f"{path}: sources must be a non-empty list")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "MyScreenDataset",
    )
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "splits",
    )
    parser.add_argument("--expected-distortions", type=int, default=34)
    args = parser.parse_args()

    errors: List[str] = []
    warnings: List[str] = []
    payloads: Dict[str, dict] = {}

    for split in SPLITS:
        path = args.split_dir / f"{split}.json"
        if not path.exists():
            errors.append(f"missing split file: {path}")
            continue
        try:
            payloads[split] = load_split(path)
        except Exception as exc:  # noqa: BLE001
            errors.append(str(exc))

    if errors:
        print("\n".join(f"[ERROR] {message}" for message in errors))
        return 1

    source_to_split: Dict[str, str] = {}
    distortion_to_split: Dict[str, str] = {}
    all_source_paths: set[str] = set()
    disk_sources = {
        f"jpg/{path.name}" for path in (args.dataset_root / "jpg").iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    } if (args.dataset_root / "jpg").exists() else set()

    for split in SPLITS:
        payload = payloads[split]
        seen_in_split: set[str] = set()
        for record in payload["sources"]:
            source_id = record.get("source_id")
            source_path = record.get("source_path")
            distortions = record.get("distortions", [])
            if not source_id or not source_path:
                errors.append(f"{split}: source record missing source_id/source_path")
                continue
            if source_id in seen_in_split:
                errors.append(f"{split}: duplicate source_id {source_id}")
            seen_in_split.add(source_id)

            if source_id in source_to_split:
                errors.append(
                    f"source leakage: {source_id} appears in "
                    f"{source_to_split[source_id]} and {split}"
                )
            source_to_split[source_id] = split
            all_source_paths.add(source_path)

            if not (args.dataset_root / source_path).exists():
                errors.append(f"{split}: missing source file {source_path}")
            if len(distortions) != args.expected_distortions:
                errors.append(
                    f"{split}: {source_id} has {len(distortions)} distortions, "
                    f"expected {args.expected_distortions}"
                )

            for rel_path in distortions:
                if rel_path in distortion_to_split:
                    errors.append(
                        f"distortion leakage: {rel_path} appears in "
                        f"{distortion_to_split[rel_path]} and {split}"
                    )
                distortion_to_split[rel_path] = split
                if not (args.dataset_root / rel_path).exists():
                    errors.append(f"{split}: missing distortion file {rel_path}")

        group_counts = collections.Counter(
            record.get("source_group", "UNKNOWN") for record in payload["sources"]
        )
        print(
            f"{split:5s}: sources={len(payload['sources']):3d}, "
            f"distortions={payload.get('distortion_count', 0):4d}, "
            f"groups={dict(sorted(group_counts.items()))}"
        )

    missing_sources = disk_sources - all_source_paths
    extra_sources = all_source_paths - disk_sources
    if missing_sources:
        errors.append(f"split files omit {len(missing_sources)} source images")
    if extra_sources:
        errors.append(f"split files contain {len(extra_sources)} unknown source images")

    all_distortions = {
        rel_path for payload in payloads.values()
        for record in payload["sources"]
        for rel_path in record.get("distortions", [])
    }
    disk_distortions = {
        f"attack_images/{path.name}" for path in (args.dataset_root / "attack_images").iterdir()
        if path.is_file()
    } if (args.dataset_root / "attack_images").exists() else set()
    if len(all_distortions) != len(disk_distortions):
        errors.append(
            f"distortion coverage mismatch: split={len(all_distortions)}, "
            f"disk={len(disk_distortions)}"
        )
    missing_distortions = disk_distortions - all_distortions
    if missing_distortions:
        errors.append(f"split files omit {len(missing_distortions)} distortion files")

    print(f"covered sources     : {len(all_source_paths)} / {len(disk_sources)}")
    print(f"covered distortions : {len(all_distortions)} / {len(disk_distortions)}")

    for warning in warnings:
        print(f"[WARN] {warning}")
    if errors:
        print("\n".join(f"[ERROR] {message}" for message in errors))
        print("Split validation FAILED")
        return 1

    print("Split validation PASSED: no source/distortion overlap.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
