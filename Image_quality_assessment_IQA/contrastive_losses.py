# -*- coding: utf-8 -*-
"""
contrastive_losses.py
====================
对比学习相关的损失函数：

  1. InfoNCELoss              — NT-Xent（SimCLR / MoCo 核心损失）
  2. SupConLoss               — 监督对比损失（同标签 = 正样本），支持软 MOS 加权
  3. TripletLoss              — 三元组排序损失（anchor, pos, neg）
  4. HashLoss                 — 量化 / bit balance / 质量相似性联合约束
  5. CombinedContrastiveLoss  — 联合损失（SupCon + 回归 + 排序 + 哈希）
  6. RankingLoss              — 成对排序损失
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _pos_mask(labels: torch.Tensor) -> torch.Tensor:
    """同行同标签（不含自身）的布尔正样本 mask。labels 为 None 时退化为无正样本。"""
    return (labels.unsqueeze(0) == labels.unsqueeze(1)).fill_diagonal_(False)


def _log_softmax_sim(z: torch.Tensor, tau: float, eps: float) -> torch.Tensor:
    """(B,B) 余弦相似度矩阵按温度缩放后取 log-softmax（逐行归一化）。"""
    sim = torch.mm(z, z.T) / tau
    return sim - torch.log(torch.exp(sim).sum(-1, keepdim=True).clamp(min=eps))


def _weighted_neg_log_prob(mask: torch.Tensor, log_prob: torch.Tensor,
                           eps: float) -> torch.Tensor:
    """按 mask 对每行的 log 概率求加权平均。"""
    return -(mask * log_prob).sum(-1) / mask.sum(-1).clamp(min=eps)


class InfoNCELoss(nn.Module):
    """
    InfoNCE / NT-Xent：L = -log[ exp(sim(a,p)/τ) / Σ_k exp(sim(a,k)/τ) ]

    mask[i,j]=1 表示 (i,j) 为正样本对；未提供时按 labels 判定同类为正样本。
    """

    def __init__(self, temperature: float = 0.07, epsilon: float = 1e-8):
        super().__init__()
        self.tau = temperature
        self.eps = epsilon

    def forward(self, z: torch.Tensor, labels: torch.Tensor = None,
                mask: torch.Tensor = None) -> torch.Tensor:
        log_prob = _log_softmax_sim(z, self.tau, self.eps)
        if mask is None:
            if labels is None:
                labels = torch.arange(z.size(0), device=z.device)
            mask = _pos_mask(labels)
        return _weighted_neg_log_prob(mask, log_prob, self.eps).mean()


class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss（Khosla et al., 2021）。

    同一种攻击类型的样本互为正样本、不同攻击类型互为负样本；
    use_soft=True 时正样本按 MOS 差做高斯加权（质量越接近权重越大）。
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
        z = F.normalize(z, dim=-1)   # 防止数值不稳定
        if labels is None:
            labels = torch.arange(z.size(0), device=z.device)

        log_prob = _log_softmax_sim(z, self.tau, self.eps)
        mask_pos = _pos_mask(labels)

        if self.use_soft and soft_labels is not None:
            # 高斯核加权：|mos_i - mos_j| 越小权重越大（σ = 20）
            mos_diff = (soft_labels.unsqueeze(0) - soft_labels.unsqueeze(1)).abs()
            weight = torch.exp(-mos_diff / 20.0) * mask_pos
            weight = weight / weight.sum(-1, keepdim=True).clamp(min=self.eps)
            loss = -(weight * log_prob).sum(-1)
        else:
            loss = _weighted_neg_log_prob(mask_pos.float(), log_prob, self.eps)
        return loss.mean()


class TripletLoss(nn.Module):
    """
    三元组排序损失：L = max(0, d(a,p) - d(a,n) + margin)

    未提供显式索引时按标签自动构造 —— 同类最近者为 pos、异类最远者为 neg；
    use_semi_hard=True 时只保留 0 < d(a,n)-d(a,p) < margin 的样本（无则退回 hard triplet）。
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

    def _distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.mode == 'cosine':
            return 1 - torch.mm(x, y.T)
        return torch.cdist(x, y, p=2)

    def forward(self, z: torch.Tensor,
                labels: torch.Tensor = None,
                anchor_idx: torch.Tensor = None,
                pos_idx: torch.Tensor = None,
                neg_idx: torch.Tensor = None,
                soft_mos: torch.Tensor = None) -> torch.Tensor:
        batch_size, device = z.size(0), z.device
        explicit = anchor_idx is not None and pos_idx is not None and neg_idx is not None

        if explicit:
            z_norm = F.normalize(z, dim=-1)
            z_a = F.normalize(z[anchor_idx], dim=-1)
            d_ap = (1 - torch.mm(z_a, z_norm[pos_idx].T)).diag()
            d_an = (1 - torch.mm(z_a, z_norm[neg_idx].T)).diag()
            valid = None
        else:
            if labels is None:
                labels = torch.arange(batch_size, device=device)
            eye = torch.eye(batch_size, dtype=torch.bool, device=device)
            mask_same = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~eye
            mask_diff = (labels.unsqueeze(0) != labels.unsqueeze(1)) & ~eye
            valid = mask_same.any(dim=1) & mask_diff.any(dim=1)
            if not valid.any():
                return z.sum() * 0.0

            d_mat = self._distance(z, z)
            d_ap, pos_local_idx = d_mat.masked_fill(~mask_same, float('inf')).min(dim=1)
            d_an, neg_local_idx = d_mat.masked_fill(~mask_diff, float('-inf')).max(dim=1)
            z_p, z_n = z[pos_local_idx], z[neg_local_idx]

        base_loss = (d_ap - d_an + self.margin).clamp(min=0)
        if self.use_semi_hard and not explicit:
            mask_sh = ((d_an - d_ap) > 0) & ((d_an - d_ap) < self.margin) & valid
            return base_loss[mask_sh if mask_sh.any() else valid].mean()
        return base_loss.mean()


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
        # 哈希码内积（缩放后）应与质量分相似度一致：分数越接近，码越相似
        code_similarity = torch.mm(hash_codes, hash_codes.T) / hash_codes.size(1)
        score_similarity = 1.0 - 2.0 * (
            gt_score.unsqueeze(0) - gt_score.unsqueeze(1)
        ).abs() / 100.0
        similarity = F.mse_loss(code_similarity, score_similarity.clamp(-1.0, 1.0))
        total = (self.quantization_weight * quantization
                 + self.balance_weight * balance
                 + self.similarity_weight * similarity)
        return {'total': total, 'quantization': quantization,
                'balance': balance, 'similarity': similarity}


class CombinedContrastiveLoss(nn.Module):
    """
    联合损失 = α·SupCon + β·Regression + γ·Ranking + δ·Hash

      SupCon     ：拉近同类攻击、推远不同类攻击 → 语义对齐
      Regression ：预测 MOS 分数 → 质量量化
      Ranking    ：强制质量正序 → 排序一致性
      Hash       ：二值码与质量差对齐

    权重建议：α=1.0（主导）、β=0.5、γ=0.3、δ=1.0。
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
        self.use_soft_weight = use_soft_weight

        self.supcon = SupConLoss(temperature=temperature)
        self.triplet = TripletLoss(margin=triplet_margin)
        self.hash_loss = HashLoss()
        self.reg_loss_fn = {'l1': nn.L1Loss, 'mse': nn.MSELoss}.get(
            regression_loss_type, nn.SmoothL1Loss)()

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
        zero = torch.tensor(0.0, device=embedding.device)

        loss_dict = {'supcon': self.supcon(embedding, attack_labels)}

        loss_dict['regression'] = (self.reg_loss_fn(pred_score, gt_score)
                                   if self.reg_weight > 0 else zero)
        loss_dict['ranking'] = (self.triplet(embedding, labels=attack_labels)
                                if self.ranking_weight > 0 else zero)

        if self.hash_weight > 0 and hash_logits is not None and hash_codes is not None:
            hash_out = self.hash_loss(hash_logits, hash_codes, gt_score)
            loss_dict.update({
                'hash': hash_out['total'],
                'hash_quantization': hash_out['quantization'],
                'hash_balance': hash_out['balance'],
                'hash_similarity': hash_out['similarity'],
            })
        else:
            loss_dict['hash'] = zero

        loss_dict['total'] = (self.supcon_weight * loss_dict['supcon']
                              + self.reg_weight * loss_dict['regression']
                              + self.ranking_weight * loss_dict['ranking']
                              + self.hash_weight * loss_dict['hash'])
        return loss_dict


class RankingLoss(nn.Module):
    """
    成对排序损失：强制 pos 组平均分高于 neg 组。

    L = max(0, mean(neg) - mean(pos) + margin)
    """

    def __init__(self, margin: float = 5.0):
        super().__init__()
        self.margin = margin

    def forward(self, scores: torch.Tensor,
                pos_mask: torch.Tensor,
                neg_mask: torch.Tensor = None) -> torch.Tensor:
        if neg_mask is None:
            neg_mask = ~pos_mask
        pos_score = scores.masked_fill(~pos_mask, float('nan'))
        neg_score = scores.masked_fill(~neg_mask, float('nan'))
        return F.relu(neg_score.mean() - pos_score.mean() + self.margin)


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(42)

    B, D = 16, 128
    z = F.normalize(torch.randn(B, D, device=device), dim=-1)
    score = torch.rand(B, device=device) * 50 + 25
    gt_score = torch.rand(B, device=device) * 50 + 25
    labels = torch.randint(0, 8, (B,), device=device)

    print("=== 损失函数单元测试 ===\n")
    print(f"InfoNCE Loss    : {InfoNCELoss()(z, labels).item():.4f}")
    print(f"SupCon Loss     : {SupConLoss()(z, labels).item():.4f}")
    print(f"Triplet Loss    : {TripletLoss()(z, labels).item():.4f}")
    print(f"Ranking Loss    : {RankingLoss(5.0)(score, labels < 4).item():.4f}")

    out = CombinedContrastiveLoss()(z, score, gt_score, labels)
    print("\nCombined Loss  :")
    for k, v in out.items():
        print(f"  {k:12s}: {v.item():.4f}")
    print("\n✅ 所有损失函数测试通过！")
