# -*- coding: utf-8 -*-
"""
screen_dataset.py
=================
基于 MyScreenDataset 的对比学习数据集。

支持四种采样模式：
  1. TripletDataset   — (anchor, pos, neg) 三元组（同一源图 + 轻度/重度失真）
  2. SupConDataset    — 监督对比，同攻击类型为正样本，不同类型为负样本
  3. SimCLR2Dataset   — 自监督，同一图像的两个随机增广为正样本对
  4. FullDataset      — 全量回归数据集（兼容原有 train.txt / test.txt）

软标签自动生成（基于 image_attack.py 的参数 → 0~100 质量分）：
  - jpegqual  : q 值本身即质量（10~90）
  - crops     : 100 - 裁剪比例
  - blur      : max(0, 100 - radius*15)
  - noise     : max(0, 100 - level*3)
  - brightness: max(0, 100 - |factor-1|*100)
  - contrast  : max(0, 100 - |factor-1|*100)
  - paint     : max(0, 100 - stroke_size*5 - num_strokes*0.2)
  - hybrid    : max(0, 100 - (num_attacks-1)*10)
  - 原始图    : 100
"""

import os
import json
import random
import numpy as np
from PIL import Image, ImageEnhance
import cv2

import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


# =============================================================================
# 软标签映射表（从参数到 0~100 质量分）
# =============================================================================
def soft_mos_from_filename(name: str) -> float:
    """从文件名推断软 MOS 分数（0~100）。"""
    name_lower = name.lower()

    # 1. JPEG 压缩：q 值即质量
    if name_lower.startswith('jpegqual_'):
        parts = name_lower.split('_')
        if len(parts) >= 2:
            try:
                q = float(parts[1])
                return max(0, min(100, q))
            except ValueError:
                pass

    # 2. 裁剪：裁得越多越差
    if name_lower.startswith('crops_'):
        parts = name_lower.split('_')
        if len(parts) >= 2:
            try:
                pct = float(parts[1])
                return max(0, 100 - pct)
            except ValueError:
                pass

    # 3. 模糊：radius 越大越差
    if name_lower.startswith('blur_'):
        parts = name_lower.split('_')
        if len(parts) >= 2:
            try:
                r = float(parts[1])
                return max(0, 100 - r * 15)
            except ValueError:
                pass

    # 4. 噪声：level 越大越差
    if name_lower.startswith('noise_'):
        parts = name_lower.split('_')
        if len(parts) >= 2:
            try:
                level = float(parts[1])
                return max(0, 100 - level * 3)
            except ValueError:
                pass

    # 5. 亮度：factor 偏离 1.0 越多越差
    if name_lower.startswith('brightness_'):
        parts = name_lower.split('_')
        if len(parts) >= 2:
            try:
                f = float(parts[1])
                return max(0, 100 - abs(f - 1.0) * 100)
            except ValueError:
                pass

    # 6. 对比度：factor 偏离 1.0 越多越差
    if name_lower.startswith('contrast_'):
        parts = name_lower.split('_')
        if len(parts) >= 2:
            try:
                f = float(parts[1])
                return max(0, 100 - abs(f - 1.0) * 100)
            except ValueError:
                pass

    # 7. 涂抹：stroke_size/num_strokes 越大越差
    if name_lower.startswith('paint_'):
        parts = name_lower.split('_')
        if len(parts) >= 3:
            try:
                idx = float(parts[1])   # paint_1_ / paint_2_，idx 越大越强
                return max(0, 100 - idx * 15)
            except ValueError:
                pass

    # 8. 混合攻击：hybrid_i（i=1~10），i 越大混合越多
    if name_lower.startswith('hybrid_'):
        parts = name_lower.split('_')
        if len(parts) >= 2:
            try:
                idx = float(parts[1])
                return max(0, 100 - (idx - 1) * 10)
            except ValueError:
                pass

    # 9. 原始图（jpg/xxx.jpg）
    return 100.0


# =============================================================================
# 图像加载器（与 folders.py 保持一致：RGB + HSV blend）
# =============================================================================
def pil_loader(path: str) -> Image.Image:
    with open(path, 'rb') as f:
        img = Image.open(f)
        return img.convert('RGB')


def hsv_loader(path: str) -> Image.Image:
    img_bgr = cv2.imread(path)
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(img_hsv)
    zeros = np.zeros_like(img_hsv)
    zeros[:, :, 0] = 240  # 固定色调
    zeros[:, :, 1] = S
    zeros[:, :, 2] = V
    img_rgb = cv2.cvtColor(zeros, cv2.COLOR_HSV2RGB)
    return Image.fromarray(img_rgb)


def blend_loader(path: str, blend_ratio: float = 0.2) -> Image.Image:
    rgb = pil_loader(path)
    hsv = hsv_loader(path)
    return Image.blend(rgb, hsv, blend_ratio)


# =============================================================================
# Transforms
# =============================================================================
def get_train_transform(img_size: int = 224):
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def _odd_kernel(img_size: int, divisor: int = 4) -> int:
    """把任意偶数核强制变成 >=1 的奇数核（torchvision GaussianBlur 要求）。"""
    k = max(1, img_size // divisor)
    return k if k % 2 == 1 else k + 1


def get_test_transform(img_size: int = 224):
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def get_simclr_transform(img_size: int = 224, p_blur: float = 0.5):
    """SimCLR 风格增广（用于无监督预训练）。"""
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
        T.RandomGrayscale(p=0.2),
        T.RandomApply([T.GaussianBlur(_odd_kernel(img_size, divisor=4),
                                        sigma=(0.1, 2.0))], p=p_blur),
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


# =============================================================================
# 数据集基类
# =============================================================================
class BaseScreenDataset(Dataset):
    """读取 MyScreenDataset 元数据，并优先使用 source-disjoint split。"""

    def __init__(self, root: str, split: str = 'train', img_size: int = 224,
                 color_mode: str = 'rgb_hsv'):
        self.root = root
        self.img_size = img_size
        self.split = split
        self.color_mode = color_mode
        if color_mode not in {'rgb', 'rgb_hsv'}:
            raise ValueError(f"Unsupported color_mode: {color_mode}")

        # 读取全局 ground truth。train.txt 仅用于保留原始顺序；真正的划分来自
        # data/splits/{train,val,test}.json，且以原始屏幕图为最小隔离单元。
        gnd_file = os.path.join(root, 'gnd.json')
        with open(gnd_file, encoding='utf-8') as f:
            gnd_data = json.load(f)
        global_gnd = gnd_data['gnd']

        db_file = os.path.join(root, 'database.txt')
        with open(db_file, encoding='utf-8') as f:
            self.db_list = [l.strip().split()[0] for l in f if l.strip()]
        self.db_path_to_idx = {rel_path: idx for idx, rel_path in enumerate(self.db_list)}

        global_orig_order = []
        for legacy_file in ('train.txt', 'test.txt'):
            legacy_path = os.path.join(root, legacy_file)
            if not os.path.exists(legacy_path):
                continue
            with open(legacy_path, encoding='utf-8') as f:
                for line in f:
                    if not line.strip():
                        continue
                    rel_path = line.strip().split()[0]
                    if rel_path not in global_orig_order:
                        global_orig_order.append(rel_path)

        split_file = os.path.join(os.path.dirname(os.path.abspath(root)), 'splits', f'{split}.json')
        if os.path.exists(split_file):
            with open(split_file, encoding='utf-8') as f:
                split_payload = json.load(f)
            records = split_payload.get('sources', [])
            if not records:
                raise ValueError(f'No sources found in split file: {split_file}')
            self.split_payload = split_payload
            self.source_ids = [record['source_id'] for record in records]
            self.orig_list = [record['source_path'] for record in records]
            self.split_distortion_paths = [
                rel_path for record in records for rel_path in record.get('distortions', [])
            ]
            global_index = {rel_path: idx for idx, rel_path in enumerate(global_orig_order)}
            try:
                self.gnd = [global_gnd[global_index[rel_path]] for rel_path in self.orig_list]
            except KeyError as exc:
                raise ValueError(f'Source not found in legacy order: {exc}') from exc
        else:
            # 兼容旧数据目录；新实验必须使用 data/splits/*.json。
            legacy_split_file = os.path.join(root, f'{split}.txt')
            with open(legacy_split_file, encoding='utf-8') as f:
                self.orig_list = [l.strip().split()[0] for l in f if l.strip()]
            self.gnd = global_gnd[:len(self.orig_list)]
            self.source_ids = [os.path.splitext(os.path.basename(p))[0] for p in self.orig_list]
            self.split_payload = None
            split_db = set()
            for source_idx in range(len(self.orig_list)):
                for rows in self.gnd[source_idx].values():
                    split_db.update(self.db_list[row] for row in rows)
            self.split_distortion_paths = sorted(split_db)

        # 攻击类型（顺序与 gnd.json 一致）
        self.attack_types = ['jpegqual', 'crops', 'blur', 'noise',
                              'brightness', 'contrast', 'paint', 'hybrid']

        # 每个攻击的档位数（用于确定轻/重档索引）
        self.attack_n_levels = {
            'jpegqual': 4, 'crops': 4, 'blur': 3, 'noise': 3,
            'brightness': 4, 'contrast': 4, 'paint': 2, 'hybrid': 10,
        }

        # 全局原始图（用于检索）
        self.all_orig_images = []
        orig_dir = os.path.join(root, 'jpg')
        for fname in os.listdir(orig_dir):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                self.all_orig_images.append(f'jpg/{fname}')


    def _load_pil(self, rel_path: str) -> Image.Image:
        full_path = os.path.join(self.root, rel_path)
        if self.color_mode == 'rgb':
            return pil_loader(full_path)
        return blend_loader(full_path)

    def _load_img(self, rel_path: str, transform) -> torch.Tensor:
        return transform(self._load_pil(rel_path))

    def _db_idx_to_path(self, db_idx: int) -> str:
        return self.db_list[db_idx]

    def _db_idx_to_mos(self, db_idx: int) -> float:
        fname = os.path.splitext(self._db_idx_to_path(db_idx))[0]
        return soft_mos_from_filename(os.path.basename(fname))

    def _attack_type(self, db_idx: int) -> str:
        fname = os.path.basename(self._db_idx_to_path(db_idx))
        for atk in self.attack_types:
            if fname.lower().startswith(atk):
                return atk
        return 'unknown'


# =============================================================================
# 模式 1：三元组数据集（anchor=原始, pos=轻度失真, neg=重度失真）
# =============================================================================
class ScreenTripletDataset(BaseScreenDataset):
    """
    每个样本返回 (anchor, pos, neg, mos_a, mos_p, mos_n, atk_idx_p, atk_idx_n)
    - anchor : 原始屏幕图（MOS=100）
    - pos    : 同一源图 + 随机攻击 + 轻档
    - neg    : 同一源图 + 不同攻击 + 重档
    """

    def __init__(self, root: str, split: str = 'train',
                 img_size: int = 224, use_transform: bool = True,
                 pos_level: int = 0, neg_level: int = -1,
                 same_source_neg: bool = True, color_mode: str = 'rgb_hsv'):
        """
        Args:
            root         : MyScreenDataset 根目录
            split        : 'train' 或 'test'
            img_size     : 输入尺寸
            use_transform: 是否使用数据增强
            pos_level    : 正样本档位（0=最轻档, -1=最重档）
            neg_level    : 负样本档位（默认 -1=最重档）
            same_source_neg: True=同源不同攻击作负样本，False=不同源图作负样本
        """
        super().__init__(root, split, img_size, color_mode=color_mode)
        self.use_transform = use_transform
        self.transform = get_train_transform(img_size) if use_transform else get_test_transform(img_size)
        self.pos_level = pos_level
        self.neg_level = neg_level
        self.same_source_neg = same_source_neg

        # 预建索引：每个 query 有 8×n_levels 个候选 pos
        self._triplet_cache = None
        self._build_triplet_cache()

    def _build_triplet_cache(self):
        """预建所有三元组（避免每次 __getitem__ 重复计算）。"""
        cache = []
        for q_idx, g in enumerate(self.gnd):
            anchor_path = self.orig_list[q_idx]
            anchor_mos = 100.0
            for atk in self.attack_types:
                if atk not in g or len(g[atk]) == 0:
                    continue
                # 正样本：轻档（用 db 索引找路径）
                pos_db_idx = g[atk][self.pos_level]
                pos_rel_path = self.db_list[pos_db_idx]
                pos_mos = self._db_idx_to_mos(pos_db_idx)

                # 负样本：重档（同源不同攻击）。使用确定性 RNG，
                # 保证 train/val/test 每次重建三元组时选择一致。
                rng = random.Random(20261127 + q_idx * 997 + self.attack_types.index(atk))
                if self.same_source_neg:
                    other_atks = [a for a in self.attack_types if a != atk]
                    neg_atk = other_atks[rng.randrange(len(other_atks))]
                    if neg_atk in g and len(g[neg_atk]) > 0:
                        neg_db_idx = g[neg_atk][self.neg_level]
                        neg_rel_path = self.db_list[neg_db_idx]
                        neg_mos = self._db_idx_to_mos(neg_db_idx)
                        neg_atk_idx = self.attack_types.index(neg_atk)
                    else:
                        continue
                else:
                    # 不同源原始图（直接用原始图作负样本，无攻击）
                    candidates = [idx for idx in range(len(self.orig_list)) if idx != q_idx]
                    if not candidates:
                        continue
                    neg_q_idx = candidates[rng.randrange(len(candidates))]
                    neg_rel_path = self.orig_list[neg_q_idx]
                    neg_mos = 100.0
                    neg_db_idx = -1
                    neg_atk_idx = -1  # 原始图无攻击类型

                cache.append({
                    'q_idx': q_idx,
                    'anchor': anchor_path,
                    'mos_a': anchor_mos,
                    'pos_rel_path': pos_rel_path,
                    'mos_p': pos_mos,
                    'neg_rel_path': neg_rel_path,
                    'mos_n': neg_mos,
                    'atk_p_idx': self.attack_types.index(atk),
                    'atk_n_idx': neg_atk_idx,
                })

        self._triplet_cache = cache

    def __len__(self):
        return len(self._triplet_cache)

    def __getitem__(self, idx):
        item = self._triplet_cache[idx]

        anchor = self._load_img(item['anchor'], self.transform)
        pos = self._load_img(item['pos_rel_path'], self.transform)
        neg = self._load_img(item['neg_rel_path'], self.transform)

        return {
            'anchor': anchor,
            'pos': pos,
            'neg': neg,
            'mos_a': torch.tensor(item['mos_a'], dtype=torch.float32),
            'mos_p': torch.tensor(item['mos_p'], dtype=torch.float32),
            'mos_n': torch.tensor(item['mos_n'], dtype=torch.float32),
            'atk_p_idx': torch.tensor(item['atk_p_idx'], dtype=torch.long),
            'atk_n_idx': torch.tensor(item['atk_n_idx'], dtype=torch.long),
            'anchor_name': item['anchor'],
        }


# =============================================================================
# 模式 2：监督对比数据集（同类攻击 = 正样本）
# =============================================================================
class ScreenSupConDataset(BaseScreenDataset):
    """
    每个 batch 返回 (images, attack_labels, mos_labels)
    - 同一种攻击类型的图像互为正样本
    - 不同攻击类型为负样本
    """

    def __init__(self, root: str, split: str = 'train',
                 img_size: int = 224, use_transform: bool = True,
                 color_mode: str = 'rgb_hsv'):
        super().__init__(root, split, img_size, color_mode=color_mode)
        self.transform = get_train_transform(img_size) if use_transform else get_test_transform(img_size)

        # 构建数据库索引列表（用于遍历）
        self.db_entries = []  # list[dict]: {path, atk_idx, mos, q_idx}
        for rel_path in self.split_distortion_paths:
            db_idx = self.db_path_to_idx[rel_path]
            fname = os.path.basename(rel_path)
            atk = self._attack_type(db_idx)
            atk_idx = self.attack_types.index(atk) if atk != 'unknown' else -1
            mos = self._db_idx_to_mos(db_idx)

            # 找到这张失真图对应的原始图索引
            q_idx = self._find_query_index(db_idx)

            self.db_entries.append({
                'db_idx': db_idx,
                'path': rel_path,
                'atk_idx': atk_idx,
                'mos': mos,
                'q_idx': q_idx,
            })

    def _find_query_index(self, db_idx: int) -> int:
        """根据 database.txt 中的索引找到对应的 query（图）索引。"""
        fname = os.path.basename(self.db_list[db_idx])
        # 文件名格式：attack_level_BASENAME.jpg
        parts = fname.split('_')
        if len(parts) < 3:
            return -1
        basename = '_'.join(parts[2:])  # e.g. "APP_014.jpg"
        basename_no_ext = os.path.splitext(basename)[0]
        for q_idx, orig in enumerate(self.orig_list):
            if basename_no_ext in orig:
                return q_idx
        return -1

    def __len__(self):
        return len(self.db_entries)

    def __getitem__(self, idx):
        entry = self.db_entries[idx]
        img = self._load_img(entry['path'], self.transform)
        return {
            'img': img,
            'atk_idx': torch.tensor(entry['atk_idx'], dtype=torch.long),
            'mos': torch.tensor(entry['mos'], dtype=torch.float32),
            'q_idx': torch.tensor(entry['q_idx'], dtype=torch.long),
            'path': entry['path'],
        }


# =============================================================================
# 模式 3：SimCLR 风格（自监督，同图两增广 = 正样本对）
# =============================================================================
class ScreenSimCLR2Dataset(BaseScreenDataset):
    """
    每个样本返回 (img1, img2, mos, atk_idx)
    - img1 和 img2 是同一张图的两种随机增广
    - 适合 Stage 1 自监督预训练
    """

    def __init__(self, root: str, split: str = 'train',
                 img_size: int = 224,
                 use_blur: bool = True, color_mode: str = 'rgb_hsv'):
        super().__init__(root, split, img_size, color_mode=color_mode)
        self.t1 = get_simclr_transform(img_size, p_blur=0.5 if use_blur else 0.0)
        self.t2 = get_simclr_transform(img_size, p_blur=0.5 if use_blur else 0.0)

        # Stage 1 只能使用当前 split 内的数据；test 必须完全隔离。
        self.all_paths = list(self.orig_list) + sorted(set(self.split_distortion_paths))

    def __len__(self):
        return len(self.all_paths)

    def __getitem__(self, idx):
        rel_path = self.all_paths[idx]
        img_pil = self._load_pil(rel_path)

        img1 = self.t1(img_pil)
        img2 = self.t2(img_pil)

        fname = os.path.basename(rel_path)
        mos = soft_mos_from_filename(fname)
        if rel_path in self.db_path_to_idx:
            atk = self._attack_type(self.db_path_to_idx[rel_path])
        else:
            atk = 'orig'
        atk_idx = self.attack_types.index(atk) if atk in self.attack_types else -1

        return {
            'img1': img1,
            'img2': img2,
            'mos': torch.tensor(mos, dtype=torch.float32),
            'atk_idx': torch.tensor(atk_idx, dtype=torch.long),
            'path': rel_path,
        }


# =============================================================================
# 模式 4：回归数据集（兼容原有格式，返回 patch + score）
# =============================================================================
class ScreenRegressionDataset(BaseScreenDataset):
    """
    返回 (image, mos) 对，用于在对比学习后做回归微调。
    支持 patch 采样（patch_num > 1 时同一图返回多个 patch）。
    """

    def __init__(self, root: str, split: str = 'train',
                 img_size: int = 224, patch_num: int = 25,
                 use_transform: bool = True, color_mode: str = 'rgb_hsv'):
        super().__init__(root, split, img_size, color_mode=color_mode)
        self.patch_num = patch_num
        self.transform = get_train_transform(img_size) if use_transform else get_test_transform(img_size)

        # 构建样本列表：(rel_path, mos)
        self.samples = []   # list of (rel_path, mos)
        for q_idx, orig_rel in enumerate(self.orig_list):
            # 原始图（MOS=100）
            self.samples.append((orig_rel, 100.0))
            # 对应的失真图
            g = self.gnd[q_idx]
            for atk in self.attack_types:
                if atk not in g:
                    continue
                for db_i in g[atk]:
                    rel = self._db_idx_to_path(db_i)
                    mos = self._db_idx_to_mos(db_i)
                    self.samples.append((rel, mos))

    def __len__(self):
        if self.patch_num <= 1:
            return len(self.samples)
        # 扩展为 patch 维度
        return len(self.samples) * self.patch_num

    def __getitem__(self, idx):
        if self.patch_num > 1:
            sample_idx = idx // self.patch_num
            patch_idx = idx % self.patch_num
        else:
            sample_idx = idx
            patch_idx = 0

        rel_path, mos = self.samples[sample_idx]
        img = self._load_img(rel_path, self.transform)
        return img, torch.tensor(mos, dtype=torch.float32)


# =============================================================================
# 工具函数：collate_fn
# =============================================================================
def triplet_collate_fn(batch):
    """合并三元组 batch。"""
    return {
        'anchor': torch.stack([b['anchor'] for b in batch]),
        'pos': torch.stack([b['pos'] for b in batch]),
        'neg': torch.stack([b['neg'] for b in batch]),
        'mos_a': torch.stack([b['mos_a'] for b in batch]),
        'mos_p': torch.stack([b['mos_p'] for b in batch]),
        'mos_n': torch.stack([b['mos_n'] for b in batch]),
        'atk_p_idx': torch.stack([b['atk_p_idx'] for b in batch]),
        'atk_n_idx': torch.stack([b['atk_n_idx'] for b in batch]),
        'anchor_name': [b['anchor_name'] for b in batch],
    }


def supcon_collate_fn(batch):
    """合并监督对比 batch。"""
    return {
        'img': torch.stack([b['img'] for b in batch]),
        'atk_idx': torch.stack([b['atk_idx'] for b in batch]),
        'mos': torch.stack([b['mos'] for b in batch]),
        'q_idx': torch.stack([b['q_idx'] for b in batch]),
    }


def simclr_collate_fn(batch):
    """合并 SimCLR batch。"""
    return {
        'img1': torch.stack([b['img1'] for b in batch]),
        'img2': torch.stack([b['img2'] for b in batch]),
        'mos': torch.stack([b['mos'] for b in batch]),
        'atk_idx': torch.stack([b['atk_idx'] for b in batch]),
    }


def regression_collate_fn(batch):
    """合并回归 batch（兼容原格式）。"""
    imgs = torch.stack([b[0] for b in batch])
    labels = torch.stack([b[1] for b in batch])
    return imgs, labels


# =============================================================================
# 快速测试
# =============================================================================
if __name__ == '__main__':
    ROOT = r'c:\Users\Administrator\Desktop\dachuang\demo\Image_quality_assessment_IQA\data\MyScreenDataset'

    print("=== 测试 TripletDataset ===")
    ds_triplet = ScreenTripletDataset(ROOT, split='train', use_transform=False)
    print(f"  样本数: {len(ds_triplet)}")
    item = ds_triplet[0]
    print(f"  anchor: {item['anchor_name']}, mos_a={item['mos_a']:.1f}, mos_p={item['mos_p']:.1f}, mos_n={item['mos_n']:.1f}")

    print("\n=== 测试 SupConDataset ===")
    ds_supcon = ScreenSupConDataset(ROOT, split='train', use_transform=False)
    print(f"  样本数: {len(ds_supcon)}")
    item = ds_supcon[0]
    print(f"  path: {item['path']}, atk_idx={item['atk_idx']}, mos={item['mos']:.1f}")

    print("\n=== 测试 SimCLR2Dataset ===")
    ds_simclr = ScreenSimCLR2Dataset(ROOT, split='train')
    print(f"  样本数: {len(ds_simclr)}")
    item = ds_simclr[0]
    print(f"  img1 shape: {item['img1'].shape}, img2 shape: {item['img2'].shape}")

    print("\n=== 测试 RegressionDataset ===")
    ds_reg = ScreenRegressionDataset(ROOT, split='train', patch_num=1, use_transform=False)
    print(f"  样本数: {len(ds_reg)}")
    img, mos = ds_reg[0]
    print(f"  img shape: {img.shape}, mos: {mos:.1f}")

    print("\n软标签映射验证：")
    test_names = [
        'jpegqual_75_APP_014', 'jpegqual_10_APP_014',
        'crops_10_APP_014', 'crops_70_APP_014',
        'blur_2_APP_014', 'blur_5_APP_014',
        'noise_5_APP_014', 'noise_15_APP_014',
        'brightness_1.0_APP_014', 'brightness_0.5_APP_014',
        'contrast_1.5_APP_014', 'contrast_0.5_APP_014',
        'paint_1_APP_014', 'paint_2_APP_014',
        'hybrid_1_APP_014', 'hybrid_10_APP_014',
        'APP_014',  # 原始图
    ]
    for n in test_names:
        print(f"  {n:35s} → MOS = {soft_mos_from_filename(n):.1f}")
