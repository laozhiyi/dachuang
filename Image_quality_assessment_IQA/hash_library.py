# -*- coding: utf-8 -*-
"""质量感知哈希库：批量入库（含图片文件）+ 汉明距离检索。

每条记录保存图像的哈希、分数、模型 ID 与入库时复制的图片文件。
检索时只与同一模型、同样位数的哈希比较，避免 pHash（legacy）与深度哈希（ScreenHash）混用。
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np

LIBRARY_PATH = os.path.join('logs', 'hash_library.json')
IMAGE_DIR = os.path.join('logs', 'library_images')


def _hex_to_bits(value: str) -> str:
    """十六进制或二进制哈希 -> 位字符串。"""
    if not isinstance(value, str):
        raise ValueError('哈希必须是非空十六进制字符串')
    value = value.strip().lower().replace(' ', '')
    if not value or any(char not in '0123456789abcdef' for char in value):
        raise ValueError('哈希必须是非空十六进制字符串')
    return ''.join(f'{int(char, 16):04b}' for char in value)


def hash_to_bit_array(hash_hex: str) -> np.ndarray:
    """十六进制哈希 -> uint8 位数组（0/1）。"""
    bits = _hex_to_bits(hash_hex)
    return np.frombuffer(bits.encode('ascii'), dtype=np.uint8) - 48


class HashLibrary:
    def __init__(self, path: str = LIBRARY_PATH, image_dir: str = IMAGE_DIR):
        self.path = path
        self.image_dir = image_dir
        self.lock = threading.Lock()
        self.entries: List[dict] = []
        self._load()

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------
    def _load(self) -> None:
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, 'r', encoding='utf-8') as handle:
                data = json.load(handle)
            self.entries = data.get('entries', []) if isinstance(data, dict) else []
        except Exception as exc:  # noqa: BLE001
            print(f'哈希库加载失败，使用空库: {exc}')
            self.entries = []

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self.path) or '.', exist_ok=True)
        with open(self.path, 'w', encoding='utf-8') as handle:
            json.dump({'entries': self.entries}, handle, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    # 入库
    # ------------------------------------------------------------------
    def add(self, items: List[dict]) -> List[dict]:
        """批量入库。

        items 每项需包含 image_name / model_id / hash_hex / score / grade，
        可选 image_path：若给出，会把该图片复制进 image_dir 以便后续展示与再评价。
        """
        added = []
        with self.lock:
            for item in items:
                entry_id = f"LIB-{uuid.uuid4().hex[:10].upper()}"
                image_file = None
                source = item.get('image_path')
                if source and os.path.exists(source):
                    os.makedirs(self.image_dir, exist_ok=True)
                    suffix = Path(source).suffix.lower() or '.jpg'
                    image_file = f'{entry_id}{suffix}'
                    shutil.copyfile(source, os.path.join(self.image_dir, image_file))

                bits = hash_to_bit_array(item['hash_hex'])
                entry = {
                    'id': entry_id,
                    'image_name': item['image_name'],
                    'model_id': item['model_id'],
                    'hash_hex': item['hash_hex'],
                    'hash_bits': int(len(bits)),
                    'score': item.get('score'),
                    'grade': item.get('grade'),
                    'image_file': image_file,
                    'added_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                }
                self.entries.append(entry)
                added.append(entry)
            if added:
                self._save()
        return added

    # ------------------------------------------------------------------
    # 读取
    # ------------------------------------------------------------------
    def get(self, entry_id: str) -> Optional[dict]:
        with self.lock:
            for entry in self.entries:
                if entry['id'] == entry_id:
                    return dict(entry)
        return None

    def image_path(self, entry_id: str) -> Optional[str]:
        entry = self.get(entry_id)
        if not entry or not entry.get('image_file'):
            return None
        path = os.path.join(self.image_dir, entry['image_file'])
        return path if os.path.exists(path) else None

    def stats(self) -> dict:
        with self.lock:
            by_model = {}
            for entry in self.entries:
                by_model[entry['model_id']] = by_model.get(entry['model_id'], 0) + 1
            with_image = sum(1 for e in self.entries if e.get('image_file'))
            return {'total': len(self.entries), 'by_model': by_model, 'with_image': with_image}

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------
    def search(self, query_hash: str, model_id: str, top_k: int = 5,
               exclude_id: Optional[str] = None) -> List[dict]:
        """返回与查询哈希汉明距离最小的 top_k 条记录（距离相同按入库顺序）。"""
        query_bits = hash_to_bit_array(query_hash)
        n_bits = len(query_bits)

        with self.lock:
            candidates = [
                e for e in self.entries
                if e['model_id'] == model_id and e.get('hash_bits') == n_bits
                and e['id'] != exclude_id
            ]

        if not candidates or top_k <= 0:
            return []

        matrix = np.stack([hash_to_bit_array(e['hash_hex']) for e in candidates])
        distances = np.count_nonzero(matrix != query_bits, axis=1)
        order = np.argsort(distances, kind='stable')[:top_k]

        results = []
        for rank, idx in enumerate(order, start=1):
            distance = int(distances[idx])
            entry = candidates[idx]
            results.append({
                'rank': rank,
                'id': entry['id'],
                'image_name': entry['image_name'],
                'score': entry.get('score'),
                'grade': entry.get('grade'),
                'hash_hex': entry['hash_hex'],
                'hamming_distance': distance,
                'similarity': round(1.0 - distance / n_bits, 4),
                'image_file': entry.get('image_file'),
            })
        return results


LIBRARY = HashLibrary()
