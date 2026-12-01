# -*- coding: utf-8 -*-
"""Reusable inference wrappers for legacy IQA and ScreenHash-IQA models."""
from __future__ import annotations

import os
import time
import warnings
from pathlib import Path
from typing import Iterable, List

import cv2 as cv
import numpy as np
import torch
import torchvision
from PIL import Image

import models

warnings.filterwarnings('ignore')
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SUPPORTED_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp')


def pil_loader(path: str) -> Image.Image:
    with open(path, 'rb') as handle:
        return Image.open(handle).convert('RGB')


def hsv_loader(path: str) -> Image.Image:
    image_bgr = cv.imread(path)
    if image_bgr is None:
        raise ValueError(f'Cannot decode image: {path}')
    image_hsv = cv.cvtColor(image_bgr, cv.COLOR_BGR2HSV)
    _, saturation, value = cv.split(image_hsv)
    zeros = np.zeros_like(image_hsv)
    zeros[:, :, 0] = 240
    zeros[:, :, 1] = saturation
    zeros[:, :, 2] = value
    return Image.fromarray(cv.cvtColor(zeros, cv.COLOR_HSV2RGB))


def load_rgb_or_blend(path: str, color_mode: str) -> Image.Image:
    rgb = pil_loader(path)
    if color_mode == 'rgb':
        return rgb
    return Image.blend(rgb, hsv_loader(path), 0.2)


def bits_to_hex(bits: Iterable[int]) -> str:
    binary = ''.join('1' if int(bit) else '0' for bit in bits)
    return f'{int(binary, 2):0{len(binary) // 4}x}'


def hex_to_bits(value: str) -> str:
    value = value.strip().lower().replace(' ', '')
    if any(char not in '0123456789abcdef' for char in value):
        if set(value).issubset({'0', '1'}):
            return value
        raise ValueError('Hash must be hexadecimal or binary')
    return ''.join(f'{int(char, 16):04b}' for char in value)


def hamming_distance(hash_a: str, hash_b: str) -> int:
    bits_a = hex_to_bits(hash_a)
    bits_b = hex_to_bits(hash_b)
    if len(bits_a) != len(bits_b):
        raise ValueError('Hashes must have the same bit length')
    return sum(left != right for left, right in zip(bits_a, bits_b))


def compute_phash_hex(path: str) -> str:
    gray = cv.imread(path, cv.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f'Cannot decode image: {path}')
    gray = cv.resize(gray, (32, 32), interpolation=cv.INTER_AREA).astype(np.float32)
    dct = cv.dct(gray)
    low = dct[:8, :8].flatten()
    threshold = np.median(low[1:])
    bits = (low > threshold).astype(np.uint8)
    return bits_to_hex(bits.tolist())


class IQAPredictor:
    """Legacy HyperIQA predictor with deterministic preprocessing."""

    def __init__(self, model_path: str, device: str = None, num_crops: int = 1):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.num_crops = num_crops
        self.model_path = model_path
        self.model = models.SelfAdapt_Net(16, 112, 224, 112, 56, 28, 14, 7).to(self.device)
        state = torch.load(model_path, map_location=self.device)
        if isinstance(state, dict) and 'model_state_dict' in state:
            state = state['model_state_dict']
        self.model.load_state_dict(state)
        self.model.eval()
        self.transforms = torchvision.transforms.Compose([
            torchvision.transforms.Resize((224, 224)),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(mean=MEAN, std=STD),
        ])

    def predict(self, img_path: str, num_crops: int = None) -> dict:
        started = time.time()
        image = load_rgb_or_blend(img_path, 'rgb_hsv')
        tensor = self.transforms(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            paras = self.model(tensor)
            target = models.TargetNet(paras).to(self.device)
            score = float(target(paras['target_in_vec']).item())
        return {
            'score': round(max(0.0, min(100.0, score)), 2),
            'hash_hex': compute_phash_hex(img_path),
            'hash_binary': None,
            'time': round(time.time() - started, 4),
            'model_kind': 'legacy',
        }

    def predict_batch(self, img_dir: str, num_crops: int = None) -> list:
        results = []
        for name in sorted(os.listdir(img_dir)):
            if not name.lower().endswith(SUPPORTED_EXTENSIONS):
                continue
            path = os.path.join(img_dir, name)
            result = self.predict(path, num_crops)
            result.update({'name': name, 'path': path})
            results.append(result)
        return results

class ScreenHashPredictor:
    """ScreenHash-IQA predictor returning quality score and 64-bit hash."""

    def __init__(self, model_path: str, device: str = None, num_crops: int = 1):
        from contrastive_models import ContrastiveSelfAdaptNet

        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.model_path = model_path
        self.num_crops = num_crops
        checkpoint = torch.load(model_path, map_location=self.device)
        checkpoint_args = checkpoint.get('args', {}) if isinstance(checkpoint, dict) else {}
        self.hash_bits = int(checkpoint.get('hash_bits', checkpoint_args.get('hash_bits', 64)))
        self.color_mode = checkpoint.get('color_mode', checkpoint_args.get('color_mode', 'rgb_hsv'))
        self.img_size = int(checkpoint_args.get('img_size', 224))
        self.model = ContrastiveSelfAdaptNet(
            embed_dim=int(checkpoint_args.get('embed_dim', 128)),
            hidden_proj_dim=int(checkpoint_args.get('hidden_proj', 512)),
            hash_bits=self.hash_bits,
            hash_hidden_dim=int(checkpoint_args.get('hash_hidden_dim', 512)),
            use_transformer=bool(checkpoint_args.get('use_transformer', False)),
            transformer_layers=int(checkpoint_args.get('transformer_layers', 2)),
            transformer_heads=int(checkpoint_args.get('transformer_heads', 4)),
            transformer_grid=int(checkpoint_args.get('transformer_grid', 4)),
        ).to(self.device)
        state = checkpoint.get('model_state_dict', checkpoint) if isinstance(checkpoint, dict) else checkpoint
        self.model.load_state_dict(state, strict=False)
        self.model.eval()
        self.transforms = torchvision.transforms.Compose([
            torchvision.transforms.Resize((self.img_size, self.img_size)),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(mean=MEAN, std=STD),
        ])

    def predict(self, img_path: str, num_crops: int = None) -> dict:
        started = time.time()
        image = load_rgb_or_blend(img_path, self.color_mode)
        tensor = self.transforms(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            output = self.model(tensor, mode='dual')
        hash_tensor = output['hash'].reshape(-1, self.hash_bits)[0]
        bits = (hash_tensor.cpu().numpy() > 0).astype(np.uint8).tolist()
        score_value = float(output['score'].reshape(-1)[0].item())
        score = max(0.0, min(100.0, score_value))
        return {
            'score': round(score, 2),
            'hash_hex': bits_to_hex(bits),
            'hash_binary': ''.join(str(int(bit)) for bit in bits),
            'hash_bits': len(bits),
            'time': round(time.time() - started, 4),
            'model_kind': 'screenhash',
        }

    def predict_batch(self, img_dir: str, num_crops: int = None) -> list:
        results = []
        for name in sorted(os.listdir(img_dir)):
            if not name.lower().endswith(SUPPORTED_EXTENSIONS):
                continue
            path = os.path.join(img_dir, name)
            result = self.predict(path, num_crops)
            result.update({'name': name, 'path': path})
            results.append(result)
        return results


def discover_models(pretrained_dir: str = 'pretrained',
                    contrastive_dir: str = 'models_contrastive') -> List[dict]:
    candidates: List[dict] = []
    for directory in (pretrained_dir, contrastive_dir):
        path = Path(directory)
        if not path.exists():
            continue
        for file_path in sorted(path.glob('*.pkl')) + sorted(path.glob('*.pth')):
            if file_path.name.startswith('stage1_'):
                continue
            is_screenhash = 'stage2' in file_path.name or 'screenhash' in file_path.name.lower()
            candidates.append({
                'id': file_path.stem,
                'name': file_path.stem.replace('_', ' '),
                'kind': 'screenhash' if is_screenhash else 'legacy',
                'path': str(file_path),
                'size_mb': round(file_path.stat().st_size / (1024 * 1024), 2),
                'hash_bits': 64 if is_screenhash else None,
                'status': 'smoke' if 'smoke' in file_path.name.lower() else 'available',
            })
    smoke_path = Path(contrastive_dir) / 'smoke' / 'stage2_best.pth'
    if smoke_path.exists():
        candidates.append({
            'id': 'screenhash_smoke',
            'name': 'ScreenHash smoke checkpoint',
            'kind': 'screenhash',
            'path': str(smoke_path),
            'size_mb': round(smoke_path.stat().st_size / (1024 * 1024), 2),
            'hash_bits': 64,
            'status': 'smoke',
        })
    return candidates


def load_predictor(model_info: dict, device: str = None):
    if model_info['kind'] == 'screenhash':
        return ScreenHashPredictor(model_info['path'], device=device)
    return IQAPredictor(model_info['path'], device=device)


def get_available_models(pretrained_dir: str) -> list:
    return discover_models(pretrained_dir=pretrained_dir)
