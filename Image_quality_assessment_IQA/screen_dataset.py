# -*- coding: utf-8 -*-
"""
screen_dataset.py
=================
基于 MyScreenDataset 的对比学习数据集。

四种采样模式：
  1. ScreenTripletDataset   — (anchor, pos, neg)：同一源图 + 轻度/重度失真
  2. ScreenSupConDataset    — 监督对比：同攻击类型为正样本，不同类型为负样本
  3. ScreenSimCLR2Dataset   — 自监督：同一图像的两个随机增广为正样本对
  4. ScreenRegressionDataset— 全量回归（兼容原有格式）

软标签按 image_attack.py 的攻击参数映射到 0~100 质量分，规则见 _MOS_RULES。
"""

import json
import os
import random

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset

ATTACK_TYPES = ['jpegqual', 'crops', 'blur', 'noise',
                'brightness', 'contrast', 'paint', 'hybrid']

# 每种攻击的档位数（用于确定轻/重档索引）
ATTACK_LEVELS = {'jpegqual': 4, 'crops': 4, 'blur': 3, 'noise': 3,
                 'brightness': 4, 'contrast': 4, 'paint': 2, 'hybrid': 10}

NORM_MEAN = (0.485, 0.456, 0.406)
NORM_STD = (0.229, 0.224, 0.225)


# =============================================================================
# 软标签：攻击参数 → 0~100 质量分
# =============================================================================
# (文件名前缀, 最少段数, 参数在 split('_') 中的位置, 参数 → 分数)
_MOS_RULES = (
    ('jpegqual_', 2, 1, lambda v: max(0.0, min(100.0, v))),        # q 值即质量
    ('crops_', 2, 1, lambda v: max(0.0, 100.0 - v)),               # 裁得越多越差
    ('blur_', 2, 1, lambda v: max(0.0, 100.0 - v * 15)),           # radius 越大越差
    ('noise_', 2, 1, lambda v: max(0.0, 100.0 - v * 3)),           # level 越大越差
    ('brightness_', 2, 1, lambda v: max(0.0, 100.0 - abs(v - 1.0) * 100)),
    ('contrast_', 2, 1, lambda v: max(0.0, 100.0 - abs(v - 1.0) * 100)),
    ('paint_', 3, 1, lambda v: max(0.0, 100.0 - v * 15)),          # paint_1_ / paint_2_
    ('hybrid_', 2, 1, lambda v: max(0.0, 100.0 - (v - 1) * 10)),   # 混合越多越差
)


def soft_mos_from_filename(name: str) -> float:
    """从攻击图文件名推断软 MOS 分数（0~100）。未匹配任何规则时返回 100.0。"""
    name_lower = name.lower()
    for prefix, min_parts, index, formula in _MOS_RULES:
        if not name_lower.startswith(prefix):
            continue
        parts = name_lower.split('_')
        if len(parts) < min_parts:
            continue
        try:
            return formula(float(parts[index]))
        except ValueError:
            continue
    return 100.0


# =============================================================================
# 图像加载器（与 folders.py 一致：RGB + HSV blend）
# =============================================================================
def pil_loader(path: str) -> Image.Image:
    with open(path, 'rb') as f:
        return Image.open(f).convert('RGB')


def hsv_loader(path: str) -> Image.Image:
    """保留饱和度与亮度、把色调固定为 240，突出屏幕内容的结构信息。"""
    img_bgr = cv2.imread(path)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    _, saturation, value = cv2.split(hsv)
    fixed_hue = np.zeros_like(hsv)
    fixed_hue[:, :, 0] = 240
    fixed_hue[:, :, 1] = saturation
    fixed_hue[:, :, 2] = value
    return Image.fromarray(cv2.cvtColor(fixed_hue, cv2.COLOR_HSV2RGB))


def blend_loader(path: str, blend_ratio: float = 0.2) -> Image.Image:
    return Image.blend(pil_loader(path), hsv_loader(path), blend_ratio)


# =============================================================================
# Transforms
# =============================================================================
def get_train_transform(img_size: int = 224):
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        T.ToTensor(),
        T.Normalize(mean=NORM_MEAN, std=NORM_STD),
    ])


def get_test_transform(img_size: int = 224):
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(mean=NORM_MEAN, std=NORM_STD),
    ])


def _odd_kernel(img_size: int, divisor: int = 4) -> int:
    """把任意偶数核强制变成 >=1 的奇数核（torchvision GaussianBlur 要求）。"""
    k = max(1, img_size // divisor)
    return k if k % 2 == 1 else k + 1


def get_simclr_transform(img_size: int = 224, p_blur: float = 0.5):
    """SimCLR 风格强增广（用于无监督预训练）。"""
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
        T.RandomGrayscale(p=0.2),
        T.RandomApply([T.GaussianBlur(_odd_kernel(img_size, divisor=4),
                                      sigma=(0.1, 2.0))], p=p_blur),
        T.ToTensor(),
        T.Normalize(mean=NORM_MEAN, std=NORM_STD),
    ])


# =============================================================================
# 数据集基类：读取 MyScreenDataset 元数据，优先使用 source-disjoint split
# =============================================================================
class BaseScreenDataset(Dataset):
    def __init__(self, root: str, split: str = 'train', img_size: int = 224,
                 color_mode: str = 'rgb_hsv'):
        if color_mode not in {'rgb', 'rgb_hsv'}:
            raise ValueError(f"Unsupported color_mode: {color_mode}")
        self.root = root
        self.img_size = img_size
        self.split = split
        self.color_mode = color_mode

        # 全局 ground truth；train.txt/test.txt 仅用于保留原始顺序
        with open(os.path.join(root, 'gnd.json'), encoding='utf-8') as f:
            global_gnd = json.load(f)['gnd']
        with open(os.path.join(root, 'database.txt'), encoding='utf-8') as f:
            self.db_list = [l.strip().split()[0] for l in f if l.strip()]
        self.db_path_to_idx = {rel: idx for idx, rel in enumerate(self.db_list)}

        split_file = os.path.join(os.path.dirname(os.path.abspath(root)),
                                  'splits', f'{split}.json')
        if os.path.exists(split_file):
            self._init_from_split(split_file, global_gnd)
        else:
            # 兼容旧数据目录；新实验必须使用 data/splits/*.json
            self._init_from_legacy(root, split, global_gnd)

        self.attack_types = list(ATTACK_TYPES)
        self.attack_n_levels = dict(ATTACK_LEVELS)

        # 全部原始图（用于检索）
        orig_dir = os.path.join(root, 'jpg')
        self.all_orig_images = [f'jpg/{name}' for name in os.listdir(orig_dir)
                                if name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]

    def _init_from_split(self, split_file: str, global_gnd: list) -> None:
        """真正的划分：以原始屏幕图为最小隔离单元。"""
        with open(split_file, encoding='utf-8') as f:
            payload = json.load(f)
        records = payload.get('sources', [])
        if not records:
            raise ValueError(f'No sources found in split file: {split_file}')
        self.split_payload = payload
        self.source_ids = [r['source_id'] for r in records]
        self.orig_list = [r['source_path'] for r in records]
        self.split_distortion_paths = [p for r in records for p in r.get('distortions', [])]

        global_index = {rel: idx for idx, rel in enumerate(self._legacy_order())}
        try:
            self.gnd = [global_gnd[global_index[rel]] for rel in self.orig_list]
        except KeyError as exc:
            raise ValueError(f'Source not found in legacy order: {exc}') from exc

    def _init_from_legacy(self, root: str, split: str, global_gnd: list) -> None:
        with open(os.path.join(root, f'{split}.txt'), encoding='utf-8') as f:
            self.orig_list = [l.strip().split()[0] for l in f if l.strip()]
        self.gnd = global_gnd[:len(self.orig_list)]
        self.source_ids = [os.path.splitext(os.path.basename(p))[0] for p in self.orig_list]
        self.split_payload = None
        split_db = set()
        for source_idx in range(len(self.orig_list)):
            for rows in self.gnd[source_idx].values():
                split_db.update(self.db_list[row] for row in rows)
        self.split_distortion_paths = sorted(split_db)

    def _legacy_order(self) -> list:
        """train.txt + test.txt 中出现的原始图顺序（去重）。"""
        order = []
        for legacy_file in ('train.txt', 'test.txt'):
            path = os.path.join(self.root, legacy_file)
            if not os.path.exists(path):
                continue
            with open(path, encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        rel = line.strip().split()[0]
                        if rel not in order:
                            order.append(rel)
        return order

    # ---- 图片与标签 ----
    def _load_pil(self, rel_path: str) -> Image.Image:
        full_path = os.path.join(self.root, rel_path)
        return pil_loader(full_path) if self.color_mode == 'rgb' else blend_loader(full_path)

    def _load_img(self, rel_path: str, transform) -> torch.Tensor:
        return transform(self._load_pil(rel_path))

    def _db_idx_to_path(self, db_idx: int) -> str:
        return self.db_list[db_idx]

    def _db_idx_to_mos(self, db_idx: int) -> float:
        return soft_mos_from_filename(os.path.basename(self._db_idx_to_path(db_idx)))

    def _attack_type(self, db_idx: int) -> str:
        fname = os.path.basename(self._db_idx_to_path(db_idx)).lower()
        for atk in self.attack_types:
            if fname.startswith(atk):
                return atk
        return 'unknown'

    def _attack_index(self, db_idx: int) -> int:
        atk = self._attack_type(db_idx)
        return self.attack_types.index(atk) if atk != 'unknown' else -1

    def _transform(self, use_transform: bool):
        return get_train_transform(self.img_size) if use_transform else get_test_transform(self.img_size)


# =============================================================================
# 模式 1：三元组（anchor=原始, pos=轻度失真, neg=重度失真）
# =============================================================================
class ScreenTripletDataset(BaseScreenDataset):
    """返回 anchor / pos / neg 三视图，附各自 MOS 与 pos/neg 的攻击类型索引。"""

    def __init__(self, root: str, split: str = 'train',
                 img_size: int = 224, use_transform: bool = True,
                 pos_level: int = 0, neg_level: int = -1,
                 same_source_neg: bool = True, color_mode: str = 'rgb_hsv'):
        """
        Args:
            pos_level       : 正样本档位（0=最轻档, -1=最重档）
            neg_level       : 负样本档位（默认 -1=最重档）
            same_source_neg : True=同源不同攻击作负样本，False=不同源原图作负样本
        """
        super().__init__(root, split, img_size, color_mode=color_mode)
        self.transform = self._transform(use_transform)
        self.pos_level = pos_level
        self.neg_level = neg_level
        self.same_source_neg = same_source_neg
        self._triplet_cache = self._build_triplet_cache()

    def _build_triplet_cache(self) -> list:
        """预建全部三元组，避免每次 __getitem__ 重复计算。"""
        cache = []
        for q_idx, g in enumerate(self.gnd):
            for atk in self.attack_types:
                if not g.get(atk):
                    continue
                pos_db_idx = g[atk][self.pos_level]
                neg = self._pick_negative(q_idx, atk, g)
                if neg is None:
                    continue
                neg_rel_path, neg_mos, neg_atk_idx = neg
                cache.append({
                    'q_idx': q_idx,
                    'anchor': self.orig_list[q_idx],
                    'mos_a': 100.0,
                    'pos_rel_path': self.db_list[pos_db_idx],
                    'mos_p': self._db_idx_to_mos(pos_db_idx),
                    'neg_rel_path': neg_rel_path,
                    'mos_n': neg_mos,
                    'atk_p_idx': self.attack_types.index(atk),
                    'atk_n_idx': neg_atk_idx,
                })
        return cache

    def _pick_negative(self, q_idx: int, atk: str, g: dict):
        """确定性选负样本：固定种子保证 train/val/test 每次重建结果一致。"""
        rng = random.Random(20261127 + q_idx * 997 + self.attack_types.index(atk))
        if self.same_source_neg:
            others = [a for a in self.attack_types if a != atk]
            neg_atk = others[rng.randrange(len(others))]
            if not g.get(neg_atk):
                return None
            neg_db_idx = g[neg_atk][self.neg_level]
            return self.db_list[neg_db_idx], self._db_idx_to_mos(neg_db_idx), \
                self.attack_types.index(neg_atk)
        # 不同源的原始图作负样本（无攻击，atk_idx = -1）
        candidates = [i for i in range(len(self.orig_list)) if i != q_idx]
        if not candidates:
            return None
        return self.orig_list[candidates[rng.randrange(len(candidates))]], 100.0, -1

    def __len__(self):
        return len(self._triplet_cache)

    def __getitem__(self, idx):
        item = self._triplet_cache[idx]
        return {
            'anchor': self._load_img(item['anchor'], self.transform),
            'pos': self._load_img(item['pos_rel_path'], self.transform),
            'neg': self._load_img(item['neg_rel_path'], self.transform),
            'mos_a': torch.tensor(item['mos_a'], dtype=torch.float32),
            'mos_p': torch.tensor(item['mos_p'], dtype=torch.float32),
            'mos_n': torch.tensor(item['mos_n'], dtype=torch.float32),
            'atk_p_idx': torch.tensor(item['atk_p_idx'], dtype=torch.long),
            'atk_n_idx': torch.tensor(item['atk_n_idx'], dtype=torch.long),
            'anchor_name': item['anchor'],
        }


# =============================================================================
# 模式 2：监督对比（同类攻击 = 正样本）
# =============================================================================
class ScreenSupConDataset(BaseScreenDataset):
    """每个样本返回一张失真图及其攻击类型标签与 MOS。"""

    def __init__(self, root: str, split: str = 'train',
                 img_size: int = 224, use_transform: bool = True,
                 color_mode: str = 'rgb_hsv'):
        super().__init__(root, split, img_size, color_mode=color_mode)
        self.transform = self._transform(use_transform)
        self.db_entries = []
        for rel_path in self.split_distortion_paths:
            db_idx = self.db_path_to_idx[rel_path]
            self.db_entries.append({
                'db_idx': db_idx,
                'path': rel_path,
                'atk_idx': self._attack_index(db_idx),
                'mos': self._db_idx_to_mos(db_idx),
                'q_idx': self._find_query_index(db_idx),
            })

    def _find_query_index(self, db_idx: int) -> int:
        """由失真图文件名反查其对应的原始图索引（-1 表示未找到）。"""
        parts = os.path.basename(self.db_list[db_idx]).split('_')
        if len(parts) < 3:
            return -1
        # 文件名格式：attack_level_BASENAME.jpg
        basename = os.path.splitext('_'.join(parts[2:]))[0]
        for q_idx, orig in enumerate(self.orig_list):
            if basename in orig:
                return q_idx
        return -1

    def __len__(self):
        return len(self.db_entries)

    def __getitem__(self, idx):
        entry = self.db_entries[idx]
        return {
            'img': self._load_img(entry['path'], self.transform),
            'atk_idx': torch.tensor(entry['atk_idx'], dtype=torch.long),
            'mos': torch.tensor(entry['mos'], dtype=torch.float32),
            'q_idx': torch.tensor(entry['q_idx'], dtype=torch.long),
            'path': entry['path'],
        }


# =============================================================================
# 模式 3：SimCLR 自监督（同图两增广 = 正样本对）
# =============================================================================
class ScreenSimCLR2Dataset(BaseScreenDataset):
    """Stage 1 专用：只用当前 split 内的图像，test 必须完全隔离。"""

    def __init__(self, root: str, split: str = 'train', img_size: int = 224,
                 use_blur: bool = True, color_mode: str = 'rgb_hsv'):
        super().__init__(root, split, img_size, color_mode=color_mode)
        p_blur = 0.5 if use_blur else 0.0
        self.t1 = get_simclr_transform(img_size, p_blur=p_blur)
        self.t2 = get_simclr_transform(img_size, p_blur=p_blur)
        self.all_paths = list(self.orig_list) + sorted(set(self.split_distortion_paths))

    def __len__(self):
        return len(self.all_paths)

    def __getitem__(self, idx):
        rel_path = self.all_paths[idx]
        img_pil = self._load_pil(rel_path)
        if rel_path in self.db_path_to_idx:
            atk = self._attack_type(self.db_path_to_idx[rel_path])
        else:
            atk = 'orig'
        return {
            'img1': self.t1(img_pil),
            'img2': self.t2(img_pil),
            'mos': torch.tensor(soft_mos_from_filename(os.path.basename(rel_path)),
                                dtype=torch.float32),
            'atk_idx': torch.tensor(
                self.attack_types.index(atk) if atk in self.attack_types else -1,
                dtype=torch.long),
            'path': rel_path,
        }


# =============================================================================
# 模式 4：回归（返回 image + MOS，支持 patch 采样）
# =============================================================================
class ScreenRegressionDataset(BaseScreenDataset):
    """对比学习之后做回归微调用；patch_num > 1 时同一张图重复计为多个样本。"""

    def __init__(self, root: str, split: str = 'train',
                 img_size: int = 224, patch_num: int = 25,
                 use_transform: bool = True, color_mode: str = 'rgb_hsv'):
        super().__init__(root, split, img_size, color_mode=color_mode)
        self.patch_num = patch_num
        self.transform = self._transform(use_transform)

        self.samples = []   # list[(rel_path, mos)]
        for q_idx, orig_rel in enumerate(self.orig_list):
            self.samples.append((orig_rel, 100.0))
            for atk in self.attack_types:
                for db_idx in self.gnd[q_idx].get(atk, []):
                    self.samples.append((self._db_idx_to_path(db_idx),
                                         self._db_idx_to_mos(db_idx)))

    def __len__(self):
        return len(self.samples) if self.patch_num <= 1 else len(self.samples) * self.patch_num

    def __getitem__(self, idx):
        rel_path, mos = self.samples[idx if self.patch_num <= 1 else idx // self.patch_num]
        return self._load_img(rel_path, self.transform), torch.tensor(mos, dtype=torch.float32)


# =============================================================================
# collate_fn
# =============================================================================
def _collate(tensor_keys, list_keys=()):
    """按字段名聚合 batch：tensor 字段堆叠，其余字段保持 list。"""
    def collate(batch):
        out = {k: torch.stack([item[k] for item in batch]) for k in tensor_keys}
        out.update({k: [item[k] for item in batch] for k in list_keys})
        return out
    return collate


triplet_collate_fn = _collate(
    ('anchor', 'pos', 'neg', 'mos_a', 'mos_p', 'mos_n', 'atk_p_idx', 'atk_n_idx'),
    ('anchor_name',))
supcon_collate_fn = _collate(('img', 'atk_idx', 'mos', 'q_idx'))
simclr_collate_fn = _collate(('img1', 'img2', 'mos', 'atk_idx'))


def regression_collate_fn(batch):
    """合并回归 batch（兼容原格式）。"""
    return torch.stack([item[0] for item in batch]), torch.stack([item[1] for item in batch])
