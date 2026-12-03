# -*- coding: utf-8 -*-
"""Evaluate quality metrics and 64-bit hash metrics for ScreenHash-IQA."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import scipy.stats as stats
import torch
from torch.utils.data import DataLoader, Dataset

from contrastive_models import load_from_checkpoint
from screen_dataset import blend_loader, get_test_transform, pil_loader, soft_mos_from_filename


class HashEvalDataset(Dataset):
    """按 split 文件展开 (原图 + 各失真图)，返回预处理张量与其下标。"""

    def __init__(self, root: Path, split_file: Path, img_size: int,
                 color_mode: str, limit_sources: int, max_images: int):
        with split_file.open(encoding='utf-8') as handle:
            records = json.load(handle)['sources']
        if limit_sources > 0:
            records = records[:limit_sources]
        self.root = root
        self.color_mode = color_mode
        self.transform = get_test_transform(img_size)
        self._loader = pil_loader if color_mode == 'rgb' else blend_loader

        self.items = []
        for record in records:
            source_path = record['source_path']
            for rel_path in [source_path] + list(record.get('distortions', [])):
                self.items.append({
                    'source_id': record['source_id'],
                    'path': rel_path,
                    'gt_mos': 100.0 if rel_path == source_path
                    else soft_mos_from_filename(Path(rel_path).stem),
                })
                if max_images and len(self.items) >= max_images:
                    return

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        image = self._loader(str(self.root / self.items[index]['path']))
        return self.transform(image), index


def average_precision(query_index: int, distances: np.ndarray, source_ids: np.ndarray) -> float:
    """单条查询的平均精度：同源样本按汉明距离排序后逐位累计 precision 再平均。"""
    order = np.argsort(distances)
    relevant = source_ids[order] == source_ids[query_index]
    relevant[0] = False          # 排除自身
    hits = 0
    precision_sum = 0.0
    for rank, is_relevant in enumerate(relevant, start=1):
        if is_relevant:
            hits += 1
            precision_sum += hits / rank
    total_relevant = int((source_ids == source_ids[query_index]).sum() - 1)
    return precision_sum / max(1, total_relevant)


def compute_metrics(bits: np.ndarray, scores: np.ndarray, gt: np.ndarray,
                    source_ids: np.ndarray) -> dict:
    """一次性算出哈希质量指标与分数预测指标。

    bits: (N, B) 取值为 0/1
    """
    bit_mean = bits.mean(axis=0)
    if bits.shape[1] > 1:
        correlations = np.corrcoef(bits, rowvar=False)
        mask = ~np.eye(bits.shape[1], dtype=bool)
        bit_correlation = float(np.nanmean(np.abs(correlations[mask])))
    else:
        bit_correlation = 0.0

    # 两两汉明距离矩阵，并按“是否同源”分组统计
    hamming = (bits[:, None, :] != bits[None, :, :]).sum(axis=2)
    same_source = source_ids[:, None] == source_ids[None, :]
    different_source = ~same_source
    np.fill_diagonal(same_source, False)
    np.fill_diagonal(different_source, False)
    same_dist = hamming[same_source]
    diff_dist = hamming[different_source]

    def _mean(values):
        return float(values.mean()) if len(values) else None

    return {
        'images': int(len(bits)),
        'hash_bits': int(bits.shape[1]),
        'bit_mean': float(bits.mean()),
        'balance_error': float(np.mean(np.abs(bit_mean - 0.5)) * 2.0),
        'bit_correlation_abs_mean': bit_correlation,
        'same_source_hamming_mean': _mean(same_dist),
        'different_source_hamming_mean': _mean(diff_dist),
        'hamming_separation': (diff_dist.mean() - same_dist.mean())
        if len(same_dist) and len(diff_dist) else None,
        'retrieval_map': float(np.mean([
            average_precision(i, hamming[i], source_ids) for i in range(len(source_ids))
        ])),
        'srcc': float(stats.spearmanr(scores, gt).statistic),
        'plcc': float(stats.pearsonr(scores, gt).statistic),
        'mae': float(np.mean(np.abs(scores - gt))),
        'rmse': float(np.sqrt(np.mean((scores - gt) ** 2))),
    }


def bits_to_hex(bits: np.ndarray) -> str:
    return f'{int("".join(str(int(bit)) for bit in bits), 2):0{len(bits) // 4}x}'


def _fmt(value, digits: int = 4) -> str:
    """None / 非有限值统一显示为 N/A，避免用 None 直接格式化而崩溃。"""
    if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
        return 'N/A'
    return f'{value:.{digits}f}'


# Markdown 报告中的指标行：(显示名, metrics 中的键)
REPORT_ROWS = [
    ('Bit mean', 'bit_mean'), ('Balance error (lower)', 'balance_error'),
    ('Bit correlation abs mean', 'bit_correlation_abs_mean'),
    ('Same-source Hamming', 'same_source_hamming_mean'),
    ('Different-source Hamming', 'different_source_hamming_mean'),
    ('Hamming separation', 'hamming_separation'), ('Retrieval mAP', 'retrieval_map'),
    ('SRCC', 'srcc'), ('PLCC', 'plcc'),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='models_contrastive/stage2_best.pth')
    parser.add_argument('--data-root', default='data/MyScreenDataset')
    parser.add_argument('--split-file', default='data/splits/test.json')
    parser.add_argument('--output-json', default='reports/hash_metrics.json')
    parser.add_argument('--output-md', default='reports/hash_metrics.md')
    parser.add_argument('--img-size', type=int, default=224)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--limit-sources', type=int, default=0)
    parser.add_argument('--max-images', type=int, default=0)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    checkpoint = torch.load(args.model, map_location=args.device)
    ckpt_args = checkpoint.get('args', {}) if isinstance(checkpoint, dict) else {}
    hash_bits = int(checkpoint.get('hash_bits', ckpt_args.get('hash_bits', 64)))
    color_mode = checkpoint.get('color_mode', ckpt_args.get('color_mode', 'rgb_hsv'))
    model, n_missing, n_unexpected = load_from_checkpoint(
        checkpoint, device=args.device, report=True)
    if n_missing:
        print(f'[WARN] missing keys: {n_missing}')
    if n_unexpected:
        print(f'[WARN] unexpected keys: {n_unexpected}')
    model.eval()

    dataset = HashEvalDataset(
        Path(args.data_root), Path(args.split_file), args.img_size,
        color_mode, args.limit_sources, args.max_images,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers)

    all_scores, all_gt, all_bits = [], [], []
    with torch.no_grad():
        for batch_index, (images, indices) in enumerate(loader, start=1):
            output = model(images.to(args.device), mode='dual')
            all_scores.extend(output['score'].cpu().numpy().tolist())
            all_bits.extend((output['hash'].cpu().numpy() > 0).astype(np.uint8).tolist())
            all_gt.extend(dataset.items[int(index)]['gt_mos'] for index in indices)
            print(f'[{batch_index}/{len(loader)}] evaluated {len(all_scores)} images')

    source_ids = np.asarray([dataset.items[i]['source_id'] for i in range(len(dataset))])
    bits = np.asarray(all_bits, dtype=np.uint8)
    scores = np.asarray(all_scores, dtype=np.float64)
    gt = np.asarray(all_gt, dtype=np.float64)
    metrics = compute_metrics(bits, scores, gt, source_ids)
    metrics = {key: (None if isinstance(value, float) and not math.isfinite(value) else value)
               for key, value in metrics.items()}

    examples = [{
        'path': dataset.items[i]['path'],
        'source_id': dataset.items[i]['source_id'],
        'score': float(scores[i]),
        'hash_hex': bits_to_hex(bits[i]),
    } for i in range(min(10, len(dataset)))]
    result = {
        'status': 'smoke_subset' if args.limit_sources or args.max_images else 'full',
        'model_path': args.model,
        'split_file': args.split_file,
        'color_mode': color_mode,
        'metrics': metrics,
        'examples': examples,
    }
    for output in (args.output_json, args.output_md):
        Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    lines = [
        '# Hash Metrics', '',
        f"- Model: `{args.model}`",
        f"- Status: **{result['status']}**",
        f"- Images: {metrics['images']}",
        f"- Hash bits: {metrics['hash_bits']}", '',
        '| Metric | Value |', '|---|---:|',
        *[f"| {label} | {_fmt(metrics[key])} |" for label, key in REPORT_ROWS], '',
        '> Smoke/subset outputs are pipeline checks, not final paper results.',
    ]
    Path(args.output_md).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
