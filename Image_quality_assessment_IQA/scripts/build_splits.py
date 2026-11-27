# -*- coding: utf-8 -*-
"""Build deterministic source-disjoint train/val/test splits.

The split unit is a screen-content source image. All 34 distortions generated
from one source always stay in the same split, preventing source leakage.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List


ATTACK_TYPES = [
    "jpegqual", "crops", "blur", "noise",
    "brightness", "contrast", "paint", "hybrid",
]


def allocate_proportionally(counts: Dict[str, int], total: int) -> Dict[str, int]:
    """Hamilton/largest-remainder allocation with deterministic tie-breaking."""
    grand_total = sum(counts.values())
    raw = {name: total * count / grand_total for name, count in counts.items()}
    allocated = {name: int(math.floor(value)) for name, value in raw.items()}
    remaining = total - sum(allocated.values())
    order = sorted(
        counts,
        key=lambda name: (-(raw[name] - allocated[name]), name),
    )
    for name in order[:remaining]:
        allocated[name] += 1
    return allocated


def load_source_records(root: Path) -> List[dict]:
    with (root / "gnd.json").open(encoding="utf-8") as handle:
        gnd = json.load(handle)["gnd"]
    with (root / "database.txt").open(encoding="utf-8") as handle:
        database = [line.strip().split()[0] for line in handle if line.strip()]

    ordered_sources: List[str] = []
    for split_name in ("train.txt", "test.txt"):
        split_path = root / split_name
        if not split_path.exists():
            continue
        with split_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rel = line.strip().split()[0]
                    if rel not in ordered_sources:
                        ordered_sources.append(rel)

    disk_sources = sorted(
        f"jpg/{path.name}" for path in (root / "jpg").iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    for rel in disk_sources:
        if rel not in ordered_sources:
            ordered_sources.append(rel)

    records: List[dict] = []
    for q_idx, rel in enumerate(ordered_sources):
        entry = gnd[q_idx]
        distortions = []
        attack_map = {}
        for attack in ATTACK_TYPES:
            indices = entry.get(attack, [])
            paths = [database[index] for index in indices]
            attack_map[attack] = paths
            distortions.extend(paths)
        source_id = Path(rel).stem
        records.append({
            "source_id": source_id,
            "source_path": rel,
            "source_group": source_id.split("_")[0],
            "distortions": distortions,
            "distortions_by_attack": attack_map,
        })
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "MyScreenDataset",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "splits",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    args = parser.parse_args()

    records = load_source_records(args.dataset_root)
    groups = collections.Counter(record["source_group"] for record in records)
    val_target = round(len(records) * args.val_ratio)
    test_target = round(len(records) * args.test_ratio)
    val_by_group = allocate_proportionally(groups, val_target)
    test_by_group = allocate_proportionally(groups, test_target)

    rng = random.Random(args.seed)
    grouped: Dict[str, List[dict]] = collections.defaultdict(list)
    for record in records:
        grouped[record["source_group"]].append(record)

    splits = {"train": [], "val": [], "test": []}
    for group in sorted(grouped):
        group_records = sorted(grouped[group], key=lambda item: item["source_id"])
        rng.shuffle(group_records)
        val_count = val_by_group[group]
        test_count = test_by_group[group]
        splits["val"].extend(group_records[:val_count])
        splits["test"].extend(group_records[val_count:val_count + test_count])
        splits["train"].extend(group_records[val_count + test_count:])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).isoformat()
    for split_name in ("train", "val", "test"):
        split_records = sorted(splits[split_name], key=lambda item: item["source_id"])
        payload = {
            "split": split_name,
            "seed": args.seed,
            "policy": "source-disjoint; all distortions follow their source image",
            "generated_at_utc": generated_at,
            "source_count": len(split_records),
            "distortion_count": sum(len(item["distortions"]) for item in split_records),
            "source_groups": dict(sorted(collections.Counter(
                item["source_group"] for item in split_records
            ).items())),
            "sources": split_records,
        }
        output_path = args.output_dir / f"{split_name}.json"
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        print(
            f"{split_name:5s}: {len(split_records):3d} sources, "
            f"{payload['distortion_count']:4d} distortions -> {output_path}"
        )


if __name__ == "__main__":
    main()
