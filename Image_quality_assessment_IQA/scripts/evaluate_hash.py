# -*- coding: utf-8 -*-
"""Evaluate quality metrics and 64-bit hash metrics for ScreenHash-IQA."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from typing import List

import numpy as np
import scipy.stats as stats
import torch
from torch.utils.data import DataLoader, Dataset

from contrastive_models import ContrastiveSelfAdaptNet
from screen_dataset import (blend_loader, get_test_transform, pil_loader,
                            soft_mos_from_filename)


class HashEvalDataset(Dataset):
    def __init__(self, root: Path, split_file: Path, img_size: int,
                 color_mode: str, limit_sources: int, max_images: int):
        with split_file.open(encoding='utf-8') as handle:
            payload = json.load(handle)
        records = payload['sources']
        if limit_sources > 0:
            records = records[:limit_sources]
        self.root = root
        self.color_mode = color_mode
        self.transform = get_test_transform(img_size)
        self.items = []
        for record in records:
            source_id = record['source_id']
            for rel_path in [record['source_path']] + list(record.get('distortions', [])):
                self.items.append({
                    'source_id': source_id,
                    'path': rel_path,
                    'gt_mos': 100.0 if rel_path == record['source_path']
                    else soft_mos_from_filename(Path(rel_path).stem),
                })
                if max_images and len(self.items) >= max_images:
                    return

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        full_path = self.root / item['path']
        image = pil_loader(str(full_path)) if self.color_mode == 'rgb' else blend_loader(str(full_path))
        return self.transform(image), index


def average_precision(query_index: int, distances: np.ndarray, source_ids: np.ndarray) -> float:
    order = np.argsort(distances)
    relevant = source_ids[order] == source_ids[query_index]
    relevant[0] = False
    hits = 0
    precision_sum = 0.0
    for rank, is_relevant in enumerate(relevant, start=1):
        if is_relevant:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / max(1, int((source_ids == source_ids[query_index]).sum() - 1))


def compute_metrics(bits: np.ndarray, scores: np.ndarray, gt: np.ndarray,
                    source_ids: np.ndarray) -> dict:
    # bits: (N, B) in {0, 1}
    bit_mean = bits.mean(axis=0)
    global_mean = float(bits.mean())
    balance_error = float(np.mean(np.abs(bit_mean - 0.5)) * 2.0)
    if bits.shape[1] > 1:
        correlations = np.corrcoef(bits, rowvar=False)
        mask = ~np.eye(bits.shape[1], dtype=bool)
        bit_correlation = float(np.nanmean(np.abs(correlations[mask])))
    else:
        bit_correlation = 0.0

    xor = bits[:, None, :] != bits[None, :, :]
    hamming = xor.sum(axis=2)
    same_source = source_ids[:, None] == source_ids[None, :]
    np.fill_diagonal(same_source, False)
    different_source = ~same_source
    np.fill_diagonal(different_source, False)
    same_dist = hamming[same_source]
    diff_dist = hamming[different_source]
    ap_values = [
        average_precision(i, hamming[i], source_ids)
        for i in range(len(source_ids))
    ]

    return {
        'images': int(len(bits)),
        'hash_bits': int(bits.shape[1]),
        'bit_mean': global_mean,
        'balance_error': balance_error,
        'bit_correlation_abs_mean': bit_correlation,
        'same_source_hamming_mean': float(same_dist.mean()) if len(same_dist) else None,
        'different_source_hamming_mean': float(diff_dist.mean()) if len(diff_dist) else None,
        'hamming_separation': float(diff_dist.mean() - same_dist.mean())
        if len(same_dist) and len(diff_dist) else None,
        'retrieval_map': float(np.mean(ap_values)),
        'srcc': float(stats.spearmanr(scores, gt).statistic),
        'plcc': float(stats.pearsonr(scores, gt).statistic),
        'mae': float(np.mean(np.abs(scores - gt))),
        'rmse': float(np.sqrt(np.mean((scores - gt) ** 2))),
    }


def bits_to_hex(bits: np.ndarray) -> str:
    return f'{int("".join(str(int(bit)) for bit in bits), 2):0{len(bits) // 4}x}'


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
    checkpoint_args = checkpoint.get('args', {}) if isinstance(checkpoint, dict) else {}
    hash_bits = int(checkpoint.get('hash_bits', checkpoint_args.get('hash_bits', 64)))
    color_mode = checkpoint.get('color_mode', checkpoint_args.get('color_mode', 'rgb_hsv'))
    model = ContrastiveSelfAdaptNet(
        embed_dim=int(checkpoint_args.get('embed_dim', 128)),
        hidden_proj_dim=int(checkpoint_args.get('hidden_proj', 512)),
        hash_bits=hash_bits,
        hash_hidden_dim=int(checkpoint_args.get('hash_hidden_dim', 512)),
        use_transformer=bool(checkpoint_args.get('use_transformer', False)),
        transformer_layers=int(checkpoint_args.get('transformer_layers', 2)),
        transformer_heads=int(checkpoint_args.get('transformer_heads', 4)),
        transformer_grid=int(checkpoint_args.get('transformer_grid', 4)),
    ).to(args.device)
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f'[WARN] missing keys: {len(missing)}')
    if unexpected:
        print(f'[WARN] unexpected keys: {len(unexpected)}')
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

    examples = []
    for i in range(min(10, len(dataset))):
        examples.append({
            'path': dataset.items[i]['path'],
            'source_id': dataset.items[i]['source_id'],
            'score': float(scores[i]),
            'hash_hex': bits_to_hex(bits[i]),
        })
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
        f"| Bit mean | {metrics['bit_mean']:.4f} |",
        f"| Balance error (lower) | {metrics['balance_error']:.4f} |",
        f"| Bit correlation abs mean | {metrics['bit_correlation_abs_mean']:.4f} |",
        f"| Same-source Hamming | {metrics['same_source_hamming_mean']:.4f} |",
        f"| Different-source Hamming | {metrics['different_source_hamming_mean']:.4f} |",
        f"| Hamming separation | {metrics['hamming_separation']:.4f} |",
        f"| Retrieval mAP | {metrics['retrieval_map']:.4f} |",
        f"| SRCC | {metrics['srcc']:.4f} |",
        f"| PLCC | {metrics['plcc']:.4f} |", '',
        '> Smoke/subset outputs are pipeline checks, not final paper results.',
    ]
    Path(args.output_md).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
