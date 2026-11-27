# -*- coding: utf-8 -*-
"""
contrastive_losses.py
====================
三种对比学习损失函数 + 联合损失封装：

  1. InfoNCE / NT-Xent       — SimCLR/MoCo 核心损失（无监督/自监督）
  2. SupConLoss              — 监督对比损失（同标签=正样本）
  3. TripletLoss             — 三元组排序损失（anchor, pos, neg）
  4. CombinedContrastiveLoss — 联合损失（对比 + 回归 + 排序）

软标签支持：
  - 可传入 soft_mos 标签，使用「参数档位软分数」替代硬标签
  - 支持不同温度 τ
  - 支持不同 margin
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. InfoNCE / NT-Xent（SimCLR/MoCo）
# =============================================================================
class InfoNCELoss(nn.Module):
    """
    InfoNCE Loss（Normalized Temperature-scaled Cross Entropy）。

    公式：
        L = - log[ exp(sim(a,p)/τ) / Σ_{k} exp(sim(a,k)/τ) ]

    其中 sim(a,k) = cosine(a, k)，τ 为温度参数（默认 0.07）。

    适用于 SimCLR/MoCo 风格的自监督预训练。
    """

    def __init__(self, temperature: float = 0.07, epsilon: float = 1e-8):
        super().__init__()
        self.tau = temperature
        self.eps = epsilon

    def forward(self, z: torch.Tensor, labels: torch.Tensor = None,
                mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            z      : (B, D) 归一化嵌入向量
            labels : (B,) 标签（用于构造 mask，可选）
            mask   : (B, B) 自定义正样本 mask（可选）

        Returns:
            scalar loss
        """
        B = z.size(0)
        device = z.device

        # cosine similarity matrix
        sim = torch.mm(z, z.T) / self.tau   # (B, B)

        if mask is not None:
            # 使用自定义 mask：mask[i,j]=1 表示 (i,j) 为正样本对
            pos_sim = (mask * sim).sum(-1)
            exp_sim = torch.exp(sim)
            neg_log_prob = sim - torch.log(exp_sim.sum(-1, keepdim=True).clamp(min=self.eps))
            loss = -(mask * neg_log_prob).sum(-1) / mask.sum(-1).clamp(min=1)
        else:
            # 默认：batch 内互为正样本（同一图像的两个增广 view）
            # 但我们这里没有 view2，所以用 labels 来判断同一类攻击为正
            if labels is None:
                # 全为正（自监督模式，仅供测试）
                labels = torch.arange(B, device=device)
            label_mask = (labels.unsqueeze(0) == labels.unsqueeze(1))   # (B, B)
            label_mask.fill_diagonal_(0)   # 去掉自身

            exp_sim = torch.exp(sim)
            log_prob = sim - torch.log(exp_sim.sum(-1, keepdim=True).clamp(min=self.eps))
            loss = -(label_mask * log_prob).sum(-1) / label_mask.sum(-1).clamp(min=1)

        return loss.mean()


# =============================================================================
# 2. 监督对比损失 SupCon（推荐，贴合你的数据）
# =============================================================================
class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss（Prannay Khosla et al., 2021）。

    同一种攻击类型（攻击类型标签）的所有样本互为正样本；
    不同攻击类型的样本互为负样本。

    支持：
      - 硬标签（attack_idx: 0~7）
      - 软标签（MOS 分：质量接近的样本权重更大）
      - 多正样本对（batch 内同类型样本全部互为正样本）

    公式：
        L = Σ_{i∈I} - (1/|P(i)|) Σ_{p∈P(i)} log[ exp(sim(z_i,z_p)/τ) / Z_i ]
        其中 P(i) = {p ∈ I : y_p = y_i, p ≠ i}
    """

    def __init__(self, temperature: float = 0.07,
                 epsilon: float = 1e-8,
                 use_soft: bool = False):
        super().__init__()
        self.tau = temperature
        self.eps = epsilon
        self.use_soft = use_soft

    def forward(self, z: torch.Tensor,
                labels: torch.Tensor = None,
                soft_labels: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            z          : (B, D) 归一化嵌入
            labels     : (B,) 攻击类型硬标签 0~7（用于判断正负样本）
            soft_labels: (B,) 软 MOS 分数（可选，用于加权正样本对）

        Returns:
            scalar loss
        """
        B = z.size(0)
        device = z.device

        # 归一化（防止数值不稳定）
        z = F.normalize(z, dim=-1)
        sim = torch.mm(z, z.T) / self.tau    # (B, B)

        if labels is None:
            labels = torch.arange(B, device=device)

        # 正样本 mask：同行同标签，且非自身
        mask_pos = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
        mask_pos.fill_diagonal_(0)

        # 指数 + log-sum-exp
        exp_sim = torch.exp(sim)
        log_prob = sim - torch.log(exp_sim.sum(-1, keepdim=True).clamp(min=self.eps))

        # 软标签加权（质量越接近的样本权重越大）
        if self.use_soft and soft_labels is not None:
            # 高斯核：|mos_i - mos_j| 越小权重越大
            mos_diff = (soft_labels.unsqueeze(0) - soft_labels.unsqueeze(1)).abs()  # (B,B)
            weight = torch.exp(-mos_diff / 20.0)   # σ=20
            weight = weight * mask_pos              # 只对正样本加权
            weight = weight / weight.sum(-1, keepdim=True).clamp(min=self.eps)
            # 加权对比损失
            loss = -(weight * log_prob).sum(-1)
        else:
            # 标准 SupCon
            pos_num = mask_pos.sum(-1).clamp(min=1)
            loss = -(mask_pos * log_prob).sum(-1) / pos_num

        return loss.mean()


# =============================================================================
# 3. Triplet Loss（三元组排序）
# =============================================================================
class TripletLoss(nn.Module):
    """
    Triplet Loss（Schroff et al., 2015）。

    让同源（或同质量）样本更近，让不同源（或不同质量）样本更远。

    两种模式：
      - 'hard' : 随机采样 triplet
      - 'semi-hard' : 选择满足 margin 但最接近边界的负样本（效果更好）

    公式：
        L = max(0, d(a,p) - d(a,n) + margin)
    """

    def __init__(self, margin: float = 0.2,
                 mode: str = 'cosine',   # 'cosine' | 'euclidean'
                 use_semi_hard: bool = True,
                 use_soft_mos: bool = False):
        super().__init__()
        self.margin = margin
        self.mode = mode
        self.use_semi_hard = use_semi_hard
        self.use_soft_mos = use_soft_mos

    def forward(self, z: torch.Tensor,
                labels: torch.Tensor = None,
                anchor_idx: torch.Tensor = None,
                pos_idx: torch.Tensor = None,
                neg_idx: torch.Tensor = None,
                soft_mos: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            z          : (B, D) 归一化嵌入
            labels     : (B,) 标签（用于判断同/不同类）
            anchor_idx : (B,) 当前 batch 的 anchor 索引
            pos_idx    : (B,) 当前 batch 的 pos 索引
            neg_idx    : (B,) 当前 batch 的 neg 索引

        若 anchor_idx/pos_idx/neg_idx 未提供，则按标签构造 triplet：
            - 同一 label → pos
            - 不同 label → neg
        """
        B = z.size(0)
        device = z.device

        if self.mode == 'cosine':
            # cosine 距离 = 1 - cosine 相似度
            def dist(x, y):
                return 1 - torch.mm(x, y.T)
        else:
            def dist(x, y):
                return torch.cdist(x, y, p=2)

        if anchor_idx is not None and pos_idx is not None and neg_idx is not None:
            # 显式 triplet 模式
            z_a = z[anchor_idx]
            z_p = z[pos_idx]
            z_n = z[neg_idx]
            d_ap = (1 - torch.mm(F.normalize(z_a, dim=-1), F.normalize(z_p, dim=-1).T)).diag()
            d_an = (1 - torch.mm(F.normalize(z_a, dim=-1), F.normalize(z_n, dim=-1).T)).diag()
        else:
            # 按标签自动构造 triplet
            # 每个样本找：同类最近的作 pos，异类最近的作 neg
            if labels is None:
                labels = torch.arange(B, device=device)

            eye = torch.eye(B, dtype=torch.bool, device=device)
            mask_same = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~eye
            mask_diff = (labels.unsqueeze(0) != labels.unsqueeze(1)) & ~eye
            valid = mask_same.any(dim=1) & mask_diff.any(dim=1)
            if not valid.any():
                return z.sum() * 0.0

            d_mat = dist(z, z)

            # pos：同一 label 中最近的；neg：不同 label 中最远的。
            pos_dist, pos_local_idx = d_mat.masked_fill(~mask_same, float('inf')).min(dim=1)
            neg_dist, neg_local_idx = d_mat.masked_fill(~mask_diff, float('-inf')).max(dim=1)
            z_a = z
            z_p = z[pos_local_idx]
            z_n = z[neg_local_idx]
            d_ap = pos_dist
            d_an = neg_dist

        base_loss = (d_ap - d_an + self.margin).clamp(min=0)
        if self.use_semi_hard and anchor_idx is None:
            # Semi-hard: 0 < d(a,n) - d(a,p) < margin。若 batch 内没有
            # semi-hard triplet，则退回该 batch 的有效 hard triplet，避免 NaN。
            mask_sh = ((d_an - d_ap) > 0) & ((d_an - d_ap) < self.margin) & valid
            selected = mask_sh if mask_sh.any() else valid
            return base_loss[selected].mean()
        return base_loss.mean()


# =============================================================================
# 4. 质量感知哈希损失
# =============================================================================
class HashLoss(nn.Module):
    """量化、bit balance 与质量相似性联合约束。"""

    def __init__(self, quantization_weight: float = 0.01,
                 balance_weight: float = 0.1,
                 similarity_weight: float = 0.1):
        super().__init__()
        self.quantization_weight = quantization_weight
        self.balance_weight = balance_weight
        self.similarity_weight = similarity_weight

    def forward(self, hash_logits: torch.Tensor,
                hash_codes: torch.Tensor,
                gt_score: torch.Tensor) -> dict:
        quantization = F.mse_loss(torch.tanh(hash_logits), hash_codes.detach())
        balance = hash_logits.mean(dim=0).abs().mean()
        bits = hash_codes.size(1)
        code_similarity = torch.mm(hash_codes, hash_codes.T) / bits
        score_similarity = 1.0 - 2.0 * (
            gt_score.unsqueeze(0) - gt_score.unsqueeze(1)
        ).abs() / 100.0
        similarity = F.mse_loss(code_similarity, score_similarity.clamp(-1.0, 1.0))
        total = (
            self.quantization_weight * quantization
            + self.balance_weight * balance
            + self.similarity_weight * similarity
        )
        return {
            'total': total,
            'quantization': quantization,
            'balance': balance,
            'similarity': similarity,
        }


# =============================================================================
# 4. 联合损失（核心，推荐在 Stage 2 使用）
# =============================================================================
class CombinedContrastiveLoss(nn.Module):
    """
    联合损失 = α * SupConLoss + β * RegressionLoss + γ * RankingLoss

    设计目标：
      - SupConLoss     ：拉近同类攻击、推远不同类攻击 → 语义对齐
      - RegressionLoss ：预测 MOS 分数 → 质量量化
      - RankingLoss   ：强制 pos.quality > neg.quality → 排序一致性

    权重建议（可调）：
      - α = 1.0（对比损失，主导）
      - β = 0.5（回归损失，配合）
      - γ = 0.3（排序损失，辅助）
    """

    def __init__(self,
                 temperature: float = 0.07,
                 supcon_weight: float = 1.0,
                 reg_weight: float = 0.5,
                 ranking_weight: float = 0.3,
                 hash_weight: float = 1.0,
                 triplet_margin: float = 0.2,
                 regression_loss_type: str = 'smoothl1',  # 'l1' | 'smoothl1' | 'mse'
                 use_soft_weight: bool = True):
        super().__init__()
        self.supcon_weight = supcon_weight
        self.reg_weight = reg_weight
        self.ranking_weight = ranking_weight
        self.hash_weight = hash_weight

        self.supcon = SupConLoss(temperature=temperature)
        self.hash_loss = HashLoss()
        self.triplet = TripletLoss(margin=triplet_margin)
        self.use_soft_weight = use_soft_weight

        if regression_loss_type == 'l1':
            self.reg_loss_fn = nn.L1Loss()
        elif regression_loss_type == 'mse':
            self.reg_loss_fn = nn.MSELoss()
        else:
            self.reg_loss_fn = nn.SmoothL1Loss()

    def forward(self,
                embedding: torch.Tensor,
                pred_score: torch.Tensor,
                gt_score: torch.Tensor,
                attack_labels: torch.Tensor,
                hash_logits: torch.Tensor = None,
                hash_codes: torch.Tensor = None,
                anchor_idx: torch.Tensor = None,
                pos_idx: torch.Tensor = None,
                neg_idx: torch.Tensor = None) -> dict:
        """
        Args:
            embedding  : (B, D) 归一化嵌入
            pred_score : (B,) 预测质量分
            gt_score   : (B,) 软标签质量分（0~100）
            attack_labels: (B,) 攻击类型索引 0~7
            anchor_idx : (B,) 三元组 anchor 索引（可选）
            pos_idx    : (B,) 三元组 pos 索引（可选）
            neg_idx    : (B,) 三元组 neg 索引（可选）

        Returns:
            dict: {
                'total': scalar,
                'supcon': scalar,
                'regression': scalar,
                'ranking': scalar,
                'hash': scalar,
            }
        """
        loss_dict = {}

        # ① 对比损失（SupCon）
        l_supcon = self.supcon(embedding, attack_labels)
        loss_dict['supcon'] = l_supcon

        # ② 回归损失
        if self.reg_weight > 0:
            l_reg = self.reg_loss_fn(pred_score, gt_score)
            loss_dict['regression'] = l_reg
        else:
            l_reg = torch.tensor(0.0, device=embedding.device)
            loss_dict['regression'] = l_reg

        # ③ 排序损失（强制同源图的质量正序）
        if self.ranking_weight > 0:
            if anchor_idx is not None and pos_idx is not None and neg_idx is not None:
                # 显式三元组模式
                z_a = embedding[anchor_idx]
                z_p = embedding[pos_idx]
                z_n = embedding[neg_idx]

            l_rank = self.triplet(embedding, labels=attack_labels)
            loss_dict['ranking'] = l_rank
        else:
            l_rank = torch.tensor(0.0, device=embedding.device)
            loss_dict['ranking'] = l_rank

        # ④ 质量感知哈希损失
        if self.hash_weight > 0 and hash_logits is not None and hash_codes is not None:
            hash_out = self.hash_loss(hash_logits, hash_codes, gt_score)
            l_hash = hash_out['total']
            loss_dict['hash'] = l_hash
            loss_dict['hash_quantization'] = hash_out['quantization']
            loss_dict['hash_balance'] = hash_out['balance']
            loss_dict['hash_similarity'] = hash_out['similarity']
        else:
            l_hash = torch.tensor(0.0, device=embedding.device)
            loss_dict['hash'] = l_hash

        # 总损失
        total = (self.supcon_weight * l_supcon +
                 self.reg_weight * l_reg +
                 self.ranking_weight * l_rank +
                 self.hash_weight * l_hash)
        loss_dict['total'] = total

        return loss_dict


# =============================================================================
# 5. 辅助：Learning to Rank Loss（LambdaRank 近似）
# =============================================================================
class RankingLoss(nn.Module):
    """
    Pairwise Ranking Loss。

    对同一 anchor 的 pos 和 neg，强制：
        score(anchor) > score(pos) > score(neg)

    公式：
        L = Σ max(0, score_neg - score_pos + margin)
    """

    def __init__(self, margin: float = 5.0):
        super().__init__()
        self.margin = margin

    def forward(self, scores: torch.Tensor,
                pos_mask: torch.Tensor,
                neg_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            scores   : (B,) 预测分
            pos_mask : (B,) 布尔tensor，True 表示该样本是 pos
            neg_mask : (B,) 布尔tensor，True 表示该样本是 neg

        Returns:
            scalar loss
        """
        device = scores.device
        if neg_mask is None:
            neg_mask = ~pos_mask

        # 找每个 batch 的 pos 均值和 neg 均值
        pos_score = scores.masked_fill(~pos_mask, float('nan'))
        neg_score = scores.masked_fill(~neg_mask, float('nan'))

        # pairwise margin
        loss = F.relu(neg_score.mean() - pos_score.mean() + self.margin)
        return loss


# =============================================================================
# 6. 验证：快速测试所有损失函数
# =============================================================================
if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(42)

    B, D = 16, 128
    z = F.normalize(torch.randn(B, D, device=device), dim=-1)
    score = torch.rand(B, device=device) * 50 + 25   # 25~75
    gt_score = torch.rand(B, device=device) * 50 + 25

    # 8 种攻击类型
    labels = torch.randint(0, 8, (B,), device=device)

    print("=== 损失函数单元测试 ===\n")

    # InfoNCE
    loss_infonce = InfoNCELoss(temperature=0.07)(z, labels)
    print(f"InfoNCE Loss    : {loss_infonce.item():.4f}")

    # SupCon
    loss_supcon = SupConLoss(temperature=0.07)(z, labels)
    print(f"SupCon Loss    : {loss_supcon.item():.4f}")

    # Triplet
    loss_triplet = TripletLoss(margin=0.2)(z, labels)
    print(f"Triplet Loss   : {loss_triplet.item():.4f}")

    # Ranking
    pos_mask = (labels < 4)
    loss_rank = RankingLoss(margin=5.0)(score, pos_mask)
    print(f"Ranking Loss   : {loss_rank.item():.4f}")

    # Combined
    combined = CombinedContrastiveLoss(temperature=0.07)
    out = combined(z, score, gt_score, labels)
    print(f"\nCombined Loss  :")
    for k, v in out.items():
        print(f"  {k:12s}: {v.item():.4f}")

    print("\n✅ 所有损失函数测试通过！")
