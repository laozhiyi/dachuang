# -*- coding: utf-8 -*-
"""
contrastive_models.py
====================
在原超网络 SelfAdapt_Net + TargetNet 基础上，新增对比学习投影头：

架构层次（从底到顶）：
  ResNetBackbone → SelfAdapt_Net → TargetNet (质量打分)
                                   ↘ ProjectionHead (对比嵌入)

三种模式：
  1. 'regression'  — 只输出质量分（兼容原有训练）
  2. 'contrastive' — 只输出归一化嵌入向量（用于对比学习）
  3. 'dual'        — 同时输出质量分 + 嵌入向量（推荐，Stage 2 用）

投影头设计：
  - MLP: 224 → 512 → 128（两层 + BN + ReLU + Dropout）
  - 输出 128 维 L2 归一化向量，即质量感知嵌入
  - 温度参数 τ = 0.07（InfoNCE 默认）

可选替换 backbone：
  - resnet50 (默认，与原模型一致)
  - resnet34 (轻量)
  - swin_tiny (对屏幕文字/边缘更敏感，论文实验推荐)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
import math

import models  # 复用原有的超网络组件


# =============================================================================
# 投影头（Projection Head）
# =============================================================================
class ProjectionHead(nn.Module):
    """
    将 TargetNet 输出的特征向量映射为 128 维对比嵌入。

    输入：target_in_vec（224 维）→ MLP → 128 维归一化向量
    """

    def __init__(self, in_features: int = 224, hidden_dim: int = 512,
                 embed_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.BatchNorm1d(embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 224) — TargetNet 的 target_in_vec
        Returns:
            (B, 128) — L2 归一化嵌入向量
        """
        z = self.net(x)
        z = F.normalize(z, dim=-1)   # L2 normalize
        return z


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
        z = self.net(x)
        return F.normalize(z, dim=-1)


# =============================================================================
# 64-bit 质量感知哈希头
# =============================================================================
class StraightThroughSign(torch.autograd.Function):
    """前向输出 ±1，反向直通梯度，用于可微二值化。"""

    @staticmethod
    def forward(ctx, value: torch.Tensor) -> torch.Tensor:
        return torch.where(value >= 0, torch.ones_like(value), -torch.ones_like(value))

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output


class HashHead(nn.Module):
    """把 224 维质量特征映射为 hash_bits 维二值哈希。"""

    def __init__(self, in_features: int = 224, hidden_dim: int = 512,
                 hash_bits: int = 64, dropout: float = 0.2):
        super().__init__()
        self.hash_bits = hash_bits
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hash_bits),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# =============================================================================
# 质量感知投影头（带攻击类型条件）
# =============================================================================
class AttackAwareProjection(nn.Module):
    """
    攻击类型感知的投影头（可选）。

    攻击类型编码（8 维 one-hot）→ 与特征拼接 → 投影
    这样嵌入向量会包含"这是哪种攻击"的信息。
    """

    def __init__(self, in_features: int = 224, num_attacks: int = 8,
                 hidden_dim: int = 512, embed_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.attack_embed = nn.Embedding(num_attacks + 1, 32)  # +1 for unknown
        self.fc = nn.Sequential(
            nn.Linear(in_features + 32, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.BatchNorm1d(embed_dim),
        )

    def forward(self, x: torch.Tensor, attack_idx: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 224) — 特征向量
            attack_idx: (B,) — 攻击类型索引 0~7
        Returns:
            (B, 128) — 归一化嵌入
        """
        atk_emb = self.attack_embed(attack_idx.clamp(min=0, max=8))
        z = self.fc(torch.cat([x, atk_emb], dim=-1))
        return F.normalize(z, dim=-1)


# =============================================================================
# =============================================================================
# 多层次特征 Transformer 融合模块
# =============================================================================
class MultiScaleTransformerFusion(nn.Module):
    """
    把 ResNet layer1~layer4 的多层次特征图融合为一个全局质量向量。

    流程：
      1. 每一层特征图经自适应平均池化到 grid×grid（特征降维，控制注意力开销）；
      2. 1×1 投影到统一维度 d_model，并加上层级嵌入与位置嵌入；
      3. 拼接所有层级的 token，并在最前面加入 CLS token；
      4. 多层 Transformer 编码器做自注意力，建模长距离全局依赖；
      5. CLS 输出映射回 224 维，以残差形式加到原始 LDA 特征上。

    残差输出层零初始化：训练初期结果与原模型完全一致，避免破坏预训练权重；
    同时保证 DCNN 的局部细节信号不会被全局上下文覆盖。
    """

    def __init__(self, level_channels=(256, 512, 1024, 2048),
                 feat_dim: int = 224, d_model: int = 128, nhead: int = 4,
                 num_layers: int = 2, grid: int = 4, dropout: float = 0.1):
        super().__init__()
        self.grid = grid
        self.num_levels = len(level_channels)
        self.d_model = d_model

        # 每层：池化后的 1×1 投影 + LayerNorm，统一到 d_model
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
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.level_embed, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, feat_dim)
        # 零初始化：初始残差为 0，保持与预训练模型一致
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, feat_maps, base_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feat_maps : [layer1, layer2, layer3, layer4] 特征图列表
            base_feat : (B, feat_dim) 原始 LDA 拼接特征
        Returns:
            (B, feat_dim) 融合后的特征
        """
        tokens = []
        for i, (fm, proj) in enumerate(zip(feat_maps, self.level_proj)):
            x = self.pool(proj(fm))                       # (B, d, g, g)
            x = x.flatten(2).transpose(1, 2)              # (B, g*g, d)
            x = x + self.level_embed[:, i]                # 层级嵌入
            tokens.append(x)
        tokens = torch.cat(tokens, dim=1)                 # (B, L*g*g, d)

        cls = self.cls_token.expand(tokens.size(0), -1, -1)
        seq = torch.cat([cls, tokens], dim=1) + self.pos_embed
        seq = self.encoder(seq)
        cls_out = self.norm(seq[:, 0])                    # (B, d)

        return base_feat + self.out_proj(cls_out)


# =============================================================================
# 对比学习版超网络（核心模型）
# =============================================================================
class ContrastiveSelfAdaptNet(nn.Module):
    """
    带对比学习投影头的超网络 IQA 模型。

    支持三种输出模式（通过 forward 的 mode 参数切换）：
      - 'regression'  : 返回质量分（与原模型一致）
      - 'contrastive' : 返回嵌入向量（用于对比学习）
      - 'dual'        : 返回 (score, embedding) 元组（推荐）

    温度参数 τ（用于 InfoNCE Loss 中的相似度缩放）
    """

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
        """
        Args:
            embed_dim        : 嵌入向量维度
            hidden_proj_dim  : 投影头隐藏层维度
            dropout          : 投影头 Dropout
            use_attack_aware : 是否使用攻击类型感知投影头
            use_transformer  : 是否启用多层次特征 Transformer 融合模块
            transformer_layers / heads / grid : Transformer 编码器配置
            pretrained_path  : 预训练权重路径（用于加载已有超网络权重）
        """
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

        # 投影头
        self.use_attack_aware = use_attack_aware
        if use_attack_aware:
            self.proj_head = AttackAwareProjection(
                in_features=target_in_size,
                num_attacks=8,
                hidden_dim=hidden_proj_dim,
                embed_dim=embed_dim,
                dropout=dropout
            )
        else:
            self.proj_head = ProjectionHead(
                in_features=target_in_size,
                hidden_dim=hidden_proj_dim,
                embed_dim=embed_dim,
                dropout=dropout
            )

        self.embed_dim = embed_dim
        self.hash_bits = hash_bits
        self.hash_head = HashHead(
            in_features=target_in_size,
            hidden_dim=hash_hidden_dim,
            hash_bits=hash_bits,
            dropout=dropout,
        )
        self.temperature = nn.Parameter(torch.tensor(0.07), requires_grad=False)
        # 可学习的温度（可选，设为 True 后温度可学习）
        self.learnable_temp = False

        # 加载预训练权重（可选）
        if pretrained_path is not None:
            self.load_pretrained(pretrained_path)

    def load_pretrained(self, path: str, device=None):
        """从 pkl 文件加载预训练超网络权重。"""
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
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
        """手动设置温度参数。"""
        self.temperature.fill_(tau)

    def enable_learnable_temp(self):
        """开启可学习温度。"""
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
            dict: {
                'score'      : (B,) 质量分数（仅 mode != 'contrastive' 时有）
                'embedding'  : (B, 128) 归一化嵌入向量
                'feature'   : (B, 224) 原始特征向量
                'paras'     : 超网络输出字典（传递给 TargetNet）
            }
        """
        # 超网络前向
        paras = self.hypernet(img)
        feature = paras['target_in_vec'].squeeze(-1).squeeze(-1)   # (B, 224)

        # Transformer 多层次融合：把融合结果作为后续分支的共享特征
        if self.use_transformer:
            feature = self.transformer_fusion(paras['feat_maps'], feature)

        # TargetNet 质量打分（用于回归）
        # 超网络生成的权重与原模型一致，融合特征替换 target_in_vec 作为输入
        target_net = models.TargetNet(paras)
        target_in = feature.view(-1, feature.shape[1], 1, 1)
        score = target_net(target_in)                               # (B,)

        # 投影头：生成对比嵌入
        if self.use_attack_aware and attack_idx is not None:
            embedding = self.proj_head(feature, attack_idx)
        else:
            embedding = self.proj_head(feature)                    # (B, 128)
        hash_logits = self.hash_head(feature)                  # (B, hash_bits)
        hash_code = StraightThroughSign.apply(hash_logits)      # (B, hash_bits), ±1

        out = {
            'paras': paras,
            'feature': feature,
            'embedding': embedding,
            'hash_logits': hash_logits,
            'hash': hash_code,
        }

        if mode != 'contrastive':
            out['score'] = score

        return out

    def get_embedding(self, img: torch.Tensor, attack_idx: torch.Tensor = None) -> torch.Tensor:
        """快捷方法：只返回嵌入向量。"""
        out = self.forward(img, attack_idx=attack_idx, mode='contrastive')
        return out['embedding']

    def get_score(self, img: torch.Tensor) -> torch.Tensor:
        """快捷方法：只返回质量分。"""
        out = self.forward(img, mode='regression')
        return out['score']


# =============================================================================
# MoCo v3 风格动量队列（可选，用于大规模对比学习）
# =============================================================================
class MoCoV3Queue(nn.Module):
    """
    动量对比队列。

    用于：
      1. 大 batch 负样本（不需显存）
      2. 跨 epoch 负样本一致性
    """

    def __init__(self, embed_dim: int = 128, queue_size: int = 65536,
                 momentum: float = 0.999):
        super().__init__()
        self.register_buffer('queue', torch.randn(queue_size, embed_dim))
        self.queue = F.normalize(self.queue, dim=-1)
        self.register_buffer('queue_attack', torch.zeros(queue_size, dtype=torch.long))
        self.queue_size = queue_size
        self.momentum = momentum
        self.register_buffer('queue_ptr', torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys: torch.Tensor, attack_idx: torch.Tensor):
        """入队新一批 keys，移出最老的样本。"""
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr)

        if ptr + batch_size <= self.queue_size:
            self.queue[ptr:ptr + batch_size] = keys
            self.queue_attack[ptr:ptr + batch_size] = attack_idx
        else:
            # 环形缓冲区
            remaining = self.queue_size - ptr
            self.queue[ptr:] = keys[:remaining]
            self.queue_attack[ptr:] = attack_idx[:remaining]
            self.queue[:batch_size - remaining] = keys[remaining:]
            self.queue_attack[:batch_size - remaining] = attack_idx[remaining:]

        ptr = (ptr + batch_size) % self.queue_size
        self.queue_ptr[0] = ptr

    @torch.no_grad()
    def forward(self, keys: torch.Tensor, attack_idx: torch.Tensor = None):
        """
        Args:
            keys: (B, 128) 已归一化的 key 嵌入
            attack_idx: (B,) 攻击类型索引
        Returns:
            queue: 当前队列中所有嵌入
            queue_attack: 对应攻击类型
        """
        self._dequeue_and_enqueue(keys, attack_idx)
        return self.queue.clone(), self.queue_attack.clone()


# =============================================================================
# 快速测试
# =============================================================================
if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("=== 测试 ContrastiveSelfAdaptNet ===")
    model = ContrastiveSelfAdaptNet(
        embed_dim=128,
        use_attack_aware=False,
        pretrained_path=None
    ).to(device)

    print(f"  模型参数总数: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  投影头参数: {sum(p.numel() for p in model.proj_head.parameters()):,}")

    # 测试输入
    B, C, H, W = 8, 3, 224, 224
    dummy_img = torch.randn(B, C, H, W).to(device)

    # --- dual 模式 ---
    out = model(dummy_img, mode='dual')
    print(f"\n  dual 模式:")
    print(f"    score shape    : {out['score'].shape}")
    print(f"    embedding shape: {out['embedding'].shape}")
    print(f"    embedding L2   : {out['embedding'].norm(dim=-1).mean():.4f} (应接近1)")

    # --- contrastive 模式 ---
    out = model(dummy_img, mode='contrastive')
    print(f"\n  contrastive 模式:")
    print(f"    embedding shape: {out['embedding'].shape}")

    # --- regression 模式 ---
    out = model(dummy_img, mode='regression')
    print(f"\n  regression 模式:")
    print(f"    score shape    : {out['score'].shape}")
    print(f"    score range    : [{out['score'].min():.2f}, {out['score'].max():.2f}]")

    # --- 对比损失测试 ---
    from contrastive_losses import SupConLoss, TripletLoss, InfoNCELoss

    z = out['embedding']   # (B, 128)
    labels = torch.randint(0, 8, (B,))  # 8 种攻击类型

    loss_supcon = SupConLoss(temperature=0.07)(z, labels)
    loss_triplet = TripletLoss(margin=0.2)(z, labels)
    loss_infonce = InfoNCELoss(temperature=0.07)(z, labels)

    print(f"\n  对比损失测试:")
    print(f"    SupCon  Loss : {loss_supcon.item():.4f}")
    print(f"    Triplet Loss : {loss_triplet.item():.4f}")
    print(f"    InfoNCE Loss : {loss_infonce.item():.4f}")

    print("\n✅ 模型测试通过！")
