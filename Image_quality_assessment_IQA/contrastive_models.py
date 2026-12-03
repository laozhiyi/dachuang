# -*- coding: utf-8 -*-
"""
contrastive_models.py
====================
在原超网络 SelfAdapt_Net + TargetNet 之上，新增对比学习投影头与哈希头：

  ResNetBackbone → SelfAdapt_Net → TargetNet (质量打分)
                                 ↘ ProjectionHead (128 维对比嵌入)
                                 ↘ HashHead (64 位质量感知哈希)

forward 的 mode 参数控制输出：
  'regression'  — 只输出质量分（兼容原有训练）
  'contrastive' — 只输出归一化嵌入（对比学习）
  'dual'        — 同时输出分数 + 嵌入 + 哈希（推荐，Stage 2 用）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import models  # 复用原有的超网络组件


def _mlp_head(in_features, hidden_dim, out_features, dropout, final_norm=True):
    """投影/哈希头共用的 MLP：Linear → BN → ReLU → Dropout → Linear [→ BN]。"""
    layers = [
        nn.Linear(in_features, hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, out_features),
    ]
    if final_norm:
        layers.append(nn.BatchNorm1d(out_features))
    return nn.Sequential(*layers)


class ProjectionHead(nn.Module):
    """把 224 维质量特征映射为 L2 归一化的对比嵌入。"""

    def __init__(self, in_features: int = 224, hidden_dim: int = 512,
                 embed_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = _mlp_head(in_features, hidden_dim, embed_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class ProjectionHeadMLP(nn.Module):
    """简化版投影头（用于 Stage 1 纯对比预训练）。"""

    def __init__(self, in_features: int = 2048, embed_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class StraightThroughSign(torch.autograd.Function):
    """前向输出 ±1，反向直通梯度，用于可微二值化。"""

    @staticmethod
    def forward(ctx, value: torch.Tensor) -> torch.Tensor:
        return torch.where(value >= 0, torch.ones_like(value), -torch.ones_like(value))

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output


class HashHead(nn.Module):
    """把 224 维质量特征映射为 hash_bits 维哈希 logits。"""

    def __init__(self, in_features: int = 224, hidden_dim: int = 512,
                 hash_bits: int = 64, dropout: float = 0.2):
        super().__init__()
        # 保持与原实现一致的层结构（哈希 logits 前不做 BN）
        self.net = _mlp_head(in_features, hidden_dim, hash_bits, dropout, final_norm=False)
        self.hash_bits = hash_bits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AttackAwareProjection(nn.Module):
    """攻击类型感知投影头：把 8 类攻击的嵌入拼到特征上再投影。"""

    def __init__(self, in_features: int = 224, num_attacks: int = 8,
                 hidden_dim: int = 512, embed_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.num_attacks = num_attacks
        self.attack_embed = nn.Embedding(num_attacks + 1, 32)  # +1 for unknown
        self.fc = _mlp_head(in_features + 32, hidden_dim, embed_dim, dropout)

    def forward(self, x: torch.Tensor, attack_idx: torch.Tensor) -> torch.Tensor:
        atk_emb = self.attack_embed(attack_idx.clamp(min=0, max=self.num_attacks))
        return F.normalize(self.fc(torch.cat([x, atk_emb], dim=-1)), dim=-1)


class MultiScaleTransformerFusion(nn.Module):
    """
    把 ResNet layer1~layer4 的多层次特征图融合为一个全局质量向量。

    流程：各层特征图池化到 grid×grid → 1×1 投影到统一维度并加层级/位置嵌入 →
    拼接并前置 CLS token → Transformer 编码器自注意力 → CLS 输出映射回 feat_dim，
    以残差形式加回原始 LDA 特征。

    输出投影零初始化：训练初期结果与原模型完全一致，既不破坏预训练权重，
    也保证 DCNN 的局部细节信号不被全局上下文覆盖。
    """

    def __init__(self, level_channels=(256, 512, 1024, 2048),
                 feat_dim: int = 224, d_model: int = 128, nhead: int = 4,
                 num_layers: int = 2, grid: int = 4, dropout: float = 0.1):
        super().__init__()
        self.grid = grid
        self.num_levels = len(level_channels)

        self.level_proj = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c, d_model, kernel_size=1, bias=False),
                          nn.BatchNorm2d(d_model), nn.ReLU(inplace=True))
            for c in level_channels
        ])
        self.pool = nn.AdaptiveAvgPool2d((grid, grid))

        num_tokens = self.num_levels * grid * grid
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens + 1, d_model))
        self.level_embed = nn.Parameter(torch.zeros(1, self.num_levels, 1, d_model))
        for param in (self.cls_token, self.pos_embed, self.level_embed):
            nn.init.trunc_normal_(param, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, feat_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, feat_maps, base_feat: torch.Tensor) -> torch.Tensor:
        tokens = []
        for i, (fm, proj) in enumerate(zip(feat_maps, self.level_proj)):
            x = self.pool(proj(fm))                       # (B, d, g, g)
            x = x.flatten(2).transpose(1, 2)              # (B, g*g, d)
            tokens.append(x + self.level_embed[:, i])     # 层级嵌入
        tokens = torch.cat(tokens, dim=1)                 # (B, L*g*g, d)

        cls = self.cls_token.expand(tokens.size(0), -1, -1)
        seq = self.encoder(torch.cat([cls, tokens], dim=1) + self.pos_embed)
        cls_out = self.norm(seq[:, 0])                    # (B, d)
        return base_feat + self.out_proj(cls_out)


class ContrastiveSelfAdaptNet(nn.Module):
    """带对比学习投影头与哈希头的超网络 IQA 模型（核心模型）。"""

    def __init__(self,
                 lda_out_channels: int = 16,
                 hyper_in_channels: int = 112,
                 target_in_size: int = 224,
                 target_fc1_size: int = 112,
                 target_fc2_size: int = 56,
                 target_fc3_size: int = 28,
                 target_fc4_size: int = 14,
                 feature_size: int = 7,
                 embed_dim: int = 128,
                 hidden_proj_dim: int = 512,
                 dropout: float = 0.2,
                 hash_bits: int = 64,
                 hash_hidden_dim: int = 512,
                 use_attack_aware: bool = False,
                 use_transformer: bool = False,
                 transformer_layers: int = 2,
                 transformer_heads: int = 4,
                 transformer_grid: int = 4,
                 pretrained_path: str = None):
        super().__init__()

        # 复用原超网络（backbone + hyper net）
        self.hypernet = models.SelfAdapt_Net(
            lda_out_channels, hyper_in_channels, target_in_size,
            target_fc1_size, target_fc2_size, target_fc3_size, target_fc4_size,
            feature_size
        )

        # 多层次特征 Transformer 融合（可选）
        self.use_transformer = use_transformer
        if use_transformer:
            self.transformer_fusion = MultiScaleTransformerFusion(
                level_channels=(256, 512, 1024, 2048),
                feat_dim=target_in_size,
                d_model=128,
                nhead=transformer_heads,
                num_layers=transformer_layers,
                grid=transformer_grid,
                dropout=0.1,
            )

        # 投影头（可选攻击类型感知）
        self.use_attack_aware = use_attack_aware
        if use_attack_aware:
            self.proj_head = AttackAwareProjection(
                in_features=target_in_size, num_attacks=8,
                hidden_dim=hidden_proj_dim, embed_dim=embed_dim, dropout=dropout,
            )
        else:
            self.proj_head = ProjectionHead(
                in_features=target_in_size, hidden_dim=hidden_proj_dim,
                embed_dim=embed_dim, dropout=dropout,
            )

        self.embed_dim = embed_dim
        self.hash_bits = hash_bits
        self.hash_head = HashHead(
            in_features=target_in_size, hidden_dim=hash_hidden_dim,
            hash_bits=hash_bits, dropout=dropout,
        )
        self.temperature = nn.Parameter(torch.tensor(0.07), requires_grad=False)
        self.learnable_temp = False

        if pretrained_path is not None:
            self.load_pretrained(pretrained_path)

    def load_pretrained(self, path: str, device=None):
        """从 pkl 文件加载预训练超网络权重。"""
        device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        try:
            save_model = torch.load(path, map_location=device)
            model_dict = self.hypernet.state_dict()
            state_dict = {k: v for k, v in save_model.items() if k in model_dict.keys()}
            model_dict.update(state_dict)
            self.hypernet.load_state_dict(model_dict)
            print(f"[ContrastiveSelfAdaptNet] Loaded pretrained from {path}")
        except Exception as e:
            print(f"[ContrastiveSelfAdaptNet] Failed to load pretrained: {e}")

    def set_temperature(self, tau: float):
        self.temperature.fill_(tau)

    def enable_learnable_temp(self):
        self.learnable_temp = True
        self.temperature = nn.Parameter(torch.tensor(0.07), requires_grad=True)

    def forward(self, img: torch.Tensor,
                attack_idx: torch.Tensor = None,
                mode: str = 'dual') -> dict:
        """
        Args:
            img        : (B, 3, H, W) 输入图像
            attack_idx : (B,) 攻击类型索引（仅 use_attack_aware=True 时使用）
            mode       : 'regression' | 'contrastive' | 'dual'

        Returns:
            dict: score (B,) / embedding (B,128) / feature (B,224) /
                  hash (B,hash_bits,±1) / hash_logits / paras
        """
        paras = self.hypernet(img)
        feature = paras['target_in_vec'].squeeze(-1).squeeze(-1)   # (B, 224)

        # Transformer 融合结果作为后续各分支的共享特征
        if self.use_transformer:
            feature = self.transformer_fusion(paras['feat_maps'], feature)

        # TargetNet 用超网络生成的权重打分（融合特征替代 target_in_vec 作为输入）
        target_in = feature.view(-1, feature.shape[1], 1, 1)
        score = models.TargetNet(paras)(target_in)                 # (B,)

        if self.use_attack_aware and attack_idx is not None:
            embedding = self.proj_head(feature, attack_idx)
        else:
            embedding = self.proj_head(feature)                    # (B, 128)
        hash_logits = self.hash_head(feature)                      # (B, hash_bits)

        out = {
            'paras': paras,
            'feature': feature,
            'embedding': embedding,
            'hash_logits': hash_logits,
            'hash': StraightThroughSign.apply(hash_logits),        # ±1
        }
        if mode != 'contrastive':
            out['score'] = score
        return out

    def get_embedding(self, img: torch.Tensor, attack_idx: torch.Tensor = None) -> torch.Tensor:
        """快捷方法：只返回嵌入向量。"""
        return self.forward(img, attack_idx=attack_idx, mode='contrastive')['embedding']

    def get_score(self, img: torch.Tensor) -> torch.Tensor:
        """快捷方法：只返回质量分。"""
        return self.forward(img, mode='regression')['score']


def checkpoint_config(checkpoint) -> dict:
    """从 checkpoint（含 args / hash_bits）还原模型结构参数，缺失项用默认值。"""
    ckpt = checkpoint if isinstance(checkpoint, dict) else {}
    args = ckpt.get('args') or {}
    return {
        'embed_dim': int(args.get('embed_dim', 128)),
        'hidden_proj_dim': int(args.get('hidden_proj', 512)),
        'hash_bits': int(ckpt.get('hash_bits', args.get('hash_bits', 64))),
        'hash_hidden_dim': int(args.get('hash_hidden_dim', 512)),
        'use_transformer': bool(args.get('use_transformer', False)),
        'transformer_layers': int(args.get('transformer_layers', 2)),
        'transformer_heads': int(args.get('transformer_heads', 4)),
        'transformer_grid': int(args.get('transformer_grid', 4)),
    }


def state_dict_from(checkpoint):
    """checkpoint 里可能直接存 state_dict，也可能包在 model_state_dict 下。"""
    if isinstance(checkpoint, dict):
        return checkpoint.get('model_state_dict', checkpoint)
    return checkpoint


def load_from_checkpoint(checkpoint, device=None, report: bool = False):
    """按 checkpoint 记录的结构重建模型并载入权重（strict=False，容忍多余键）。

    report=True 时额外返回 (缺失键数, 多余键数)。
    """
    model = ContrastiveSelfAdaptNet(**checkpoint_config(checkpoint))
    if device is not None:
        model = model.to(device)
    result = model.load_state_dict(state_dict_from(checkpoint), strict=False)
    if report:
        return model, len(result.missing_keys), len(result.unexpected_keys)
    return model


class MoCoV3Queue(nn.Module):
    """MoCo v3 风格动量队列：提供大 batch 负样本与跨 epoch 一致性。"""

    def __init__(self, embed_dim: int = 128, queue_size: int = 65536,
                 momentum: float = 0.999):
        super().__init__()
        self.register_buffer('queue', F.normalize(torch.randn(queue_size, embed_dim), dim=-1))
        self.register_buffer('queue_attack', torch.zeros(queue_size, dtype=torch.long))
        self.register_buffer('queue_ptr', torch.zeros(1, dtype=torch.long))
        self.queue_size = queue_size
        self.momentum = momentum

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys: torch.Tensor, attack_idx: torch.Tensor):
        """入队新一批 keys（环形缓冲区），移出最老的样本。"""
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr)
        positions = (torch.arange(batch_size, device=keys.device) + ptr) % self.queue_size
        self.queue[positions] = keys
        self.queue_attack[positions] = attack_idx
        self.queue_ptr[0] = (ptr + batch_size) % self.queue_size

    @torch.no_grad()
    def forward(self, keys: torch.Tensor, attack_idx: torch.Tensor = None):
        self._dequeue_and_enqueue(keys, attack_idx)
        return self.queue.clone(), self.queue_attack.clone()
