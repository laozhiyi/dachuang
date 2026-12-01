# -*- coding: utf-8 -*-
"""Run ScreenHash-IQA ablation variants and write reports/ablation.md."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable

VARIANTS = {
    'full': [],
    'no_ranking': ['--disable_ranking'],
    'no_contrastive': ['--disable_contrastive'],
    'no_hash': ['--disable_hash'],
    'with_transformer': ['--use_transformer'],
    'rgb': ['--color_mode', 'rgb'],
}


def build_command(name: str, smoke: bool) -> list[str]:
    extra = VARIANTS[name]
    save_dir = ROOT / 'models_contrastive' / 'ablation' / name
    log_dir = ROOT / 'logs_contrastive' / 'ablation' / name
    metrics = ROOT / 'reports' / 'ablation' / f'{name}.json'
    command = [
        PYTHON, str(ROOT / 'train_contrastive.py'),
        '--stage', '2',
        '--pretrained', str(ROOT / 'models_contrastive' / 'smoke' / 'stage1_best.pth'),
        '--save_dir', str(save_dir),
        '--log_dir', str(log_dir),
        '--metrics_json', str(metrics),
        '--epochs_s2', '1',
        '--batch_size', '2',
        '--batch_size_s1', '2',
        '--num_workers', '0',
        '--print_freq', '1',
        *extra,
    ]
    if smoke:
        command.extend(['--max_train_batches', '1', '--max_eval_batches', '1'])
    return command


def write_report(rows: list[dict]) -> None:
    output = ROOT / 'reports' / 'ablation.md'
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        '# ScreenHash-IQA Ablation',
        '',
        '| Variant | Status | Test SRCC | Test PLCC |',
        '|---|---|---:|---:|',
    ]
    for row in rows:
        srcc = row.get('test_srcc')
        plcc = row.get('test_plcc')
        lines.append(
            f"| {row['variant']} | {row.get('status', 'missing')} | "
            f"{srcc:.4f} | {plcc:.4f} |"
            if srcc is not None and plcc is not None
            else f"| {row['variant']} | {row.get('status', 'missing')} | - | - |"
        )
    baseline_path = ROOT / 'reports' / 'baseline_metrics.json'
    if baseline_path.exists():
        baseline = json.loads(baseline_path.read_text(encoding='utf-8'))
        m = baseline['metrics']
        lines.append(
            f"| HyperIQA/KonIQ baseline ({baseline['status']}) | "
            f"external | {m['srcc']:.4f} | {m['plcc']:.4f} |"
        )
    lines.extend([
        '',
        '> Smoke rows validate the execution path only. Replace them with full-run results before using in a paper.',
    ])
    output.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    rows = []
    for name in VARIANTS:
        command = build_command(name, args.smoke)
        print(' '.join(command))
        if not args.execute:
            rows.append({'variant': name, 'status': 'not_run'})
            continue
        result = subprocess.run(command, cwd=ROOT)
        metrics_path = ROOT / 'reports' / 'ablation' / f'{name}.json'
        if result.returncode == 0 and metrics_path.exists():
            payload = json.loads(metrics_path.read_text(encoding='utf-8'))
            rows.append({'variant': name, **payload})
        else:
            rows.append({'variant': name, 'status': f'failed({result.returncode})'})
    write_report(rows)
    print(f'Report: {ROOT / "reports" / "ablation.md"}')


if __name__ == '__main__':
    main()
