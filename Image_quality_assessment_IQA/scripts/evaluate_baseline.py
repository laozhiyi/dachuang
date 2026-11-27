# -*- coding: utf-8 -*-
"""Evaluate a legacy IQA checkpoint on the source-disjoint test split."""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from typing import List

import numpy as np
import scipy.stats as stats

from iqa_predictor import IQAPredictor
from screen_dataset import soft_mos_from_filename


def build_test_items(root: Path, split_file: Path, limit: int) -> List[dict]:
    with split_file.open(encoding='utf-8') as handle:
        payload = json.load(handle)
    records = payload['sources']
    if limit <= 0:
        per_source = None
    else:
        per_source = max(1, math.ceil(limit / max(1, len(records))))
    items = []
    for record in records:
        candidates = [record['source_path']] + list(record.get('distortions', []))
        selected = candidates if per_source is None else candidates[:per_source]
        for rel_path in selected:
            items.append({
                'source_id': record['source_id'],
                'path': rel_path,
                'gt_mos': 100.0 if rel_path == record['source_path'] else soft_mos_from_filename(
                    Path(rel_path).stem
                ),
            })
    if limit > 0:
        items = items[:limit]
    return items


def metrics(pred: List[float], gt: List[float]) -> dict:
    pred_arr = np.asarray(pred, dtype=np.float64)
    gt_arr = np.asarray(gt, dtype=np.float64)
    result = {
        'count': int(len(pred_arr)),
        'srcc': float(stats.spearmanr(pred_arr, gt_arr).statistic),
        'plcc': float(stats.pearsonr(pred_arr, gt_arr).statistic),
        'mae': float(np.mean(np.abs(pred_arr - gt_arr))),
        'rmse': float(np.sqrt(np.mean((pred_arr - gt_arr) ** 2))),
    }
    return {key: (None if isinstance(value, float) and not math.isfinite(value) else value)
            for key, value in result.items()}


def write_markdown(path: Path, result: dict) -> None:
    m = result['metrics']
    lines = [
        '# Baseline Metrics',
        '',
        f"- Baseline: `{result['model_path']}`",
        f"- Status: **{result['status']}**",
        f"- Test split: `{result['split_file']}`",
        f"- Images: {m['count']}",
        f"- Num crops: {result['num_crops']}",
        '',
        '| Metric | Value |',
        '|---|---:|',
        f"| SRCC | {m['srcc']:.4f} |",
        f"| PLCC | {m['plcc']:.4f} |",
        f"| MAE | {m['mae']:.4f} |",
        f"| RMSE | {m['rmse']:.4f} |",
        '',
        '## Notes',
        '',
        '- Labels are pseudo-MOS derived from distortion filenames, not subjective MOS.',
        '- This baseline is the legacy HyperIQA/KonIQ model, not a screen-content-specific model.',
    ]
    if result['status'] != 'full':
        lines.append('- This run is a subset/smoke result and must not be reported as final experiment results.')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='pretrained/koniq_pretrained.pkl')
    parser.add_argument('--data-root', default='data/MyScreenDataset')
    parser.add_argument('--split-file', default='data/splits/test.json')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--num-crops', type=int, default=1)
    parser.add_argument('--limit', type=int, default=0, help='0=all test images')
    parser.add_argument('--output-json', default='reports/baseline_metrics.json')
    parser.add_argument('--output-md', default='reports/baseline_metrics.md')
    parser.add_argument('--output-csv', default='reports/baseline_predictions.csv')
    args = parser.parse_args()

    root = Path(args.data_root)
    items = build_test_items(root, Path(args.split_file), args.limit)
    predictor = IQAPredictor(args.model, device=args.device, num_crops=args.num_crops)

    rows = []
    started = time.time()
    pred, gt = [], []
    for index, item in enumerate(items, start=1):
        result = predictor.predict(str(root / item['path']), num_crops=args.num_crops)
        rows.append({
            'source_id': item['source_id'],
            'path': item['path'],
            'gt_mos': round(item['gt_mos'], 4),
            'pred_score': result['score'],
            'latency_s': result['time'],
        })
        pred.append(result['score'])
        gt.append(item['gt_mos'])
        if index == 1 or index % 10 == 0 or index == len(items):
            print(f'[{index}/{len(items)}] {item["path"]} score={result["score"]:.2f}')

    result_metrics = metrics(pred, gt)
    elapsed = time.time() - started
    result = {
        'status': 'full' if args.limit <= 0 else 'smoke_subset',
        'model_path': args.model,
        'split_file': args.split_file,
        'num_crops': args.num_crops,
        'device': args.device,
        'elapsed_s': round(elapsed, 3),
        'metrics': result_metrics,
    }

    for output in (args.output_json, args.output_md, args.output_csv):
        Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    write_markdown(Path(args.output_md), result)
    with open(args.output_csv, 'w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(result_metrics, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
