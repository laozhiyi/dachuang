# -*- coding: utf-8 -*-
"""
train_contrastive.py
====================
基于对比学习的屏幕图像质量评价训练脚本。

支持两阶段训练：
  Stage 1 : SimCLR/MoCo 自监督预训练（不使用任何标签）
  Stage 2 : 监督微调（SupCon + 回归 + 排序联合损失）

使用方法：
  # 阶段 1：自监督预训练
  python train_contrastive.py --stage 1 --epochs 50 --batch_size 64

  # 阶段 2：监督微调（加载 Stage 1 权重）
  python train_contrastive.py --stage 2 --epochs 30 --batch_size 32
      --pretrained models/stage1_best.pth

  # 从头两阶段一起跑
  python train_contrastive.py --stage all --epochs_s1 50 --epochs_s2 30

评估：
  python train_contrastive.py --eval --model models/stage2_best.pth

关键设计：
  - 数据：screen_dataset.py（TripletDataset / SupConDataset / SimCLR2Dataset）
  - 模型：contrastive_models.py（ContrastiveSelfAdaptNet + ProjectionHead）
  - 损失：contrastive_losses.py（InfoNCE / SupCon / Triplet / Combined）
  - 指标：SRCC / PLCC（与现有框架一致）
  - 保存：超网络权重 + 投影头权重 + 完整模型
"""

import os
import sys
import argparse
import random
import datetime
import time
import json
import copy
from pathlib import Path

import numpy as np
import scipy.stats as stats
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # TensorBoard is optional for smoke runs.
    SummaryWriter = None

# 本项目模块
import models
import screen_dataset as datasets
from contrastive_models import ContrastiveSelfAdaptNet
from contrastive_losses import (InfoNCELoss, SupConLoss, TripletLoss,
                                 CombinedContrastiveLoss, RankingLoss)


# =============================================================================
# 全局配置
# =============================================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description='Screen IQA Contrastive Learning Training',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # ---- 基础配置 ----
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--device', type=str, default=None,
                        help='cuda:0 / cpu，默认自动检测')
    parser.add_argument('--data_root', type=str,
                        default='data/MyScreenDataset',
                        help='MyScreenDataset 根目录')
    parser.add_argument('--save_dir', type=str, default='./models_contrastive',
                        help='模型保存目录')
    parser.add_argument('--log_dir', type=str, default='./logs_contrastive',
                        help='TensorBoard 日志目录')
    parser.add_argument('--train_split', type=str, default='train',
                        choices=['train', 'val', 'test'], help='训练集划分')
    parser.add_argument('--color_mode', type=str, default='rgb_hsv',
                        choices=['rgb', 'rgb_hsv'], help='输入颜色模式')
    parser.add_argument('--hash_bits', type=int, default=64,
                        help='二值哈希位数')
    parser.add_argument('--hash_hidden_dim', type=int, default=512,
                        help='哈希头隐藏维度')
    parser.add_argument('--hash_weight', type=float, default=1.0,
                        help='哈希损失权重')
    parser.add_argument('--disable_ranking', action='store_true',
                        help='消融：关闭排序损失')
    parser.add_argument('--disable_contrastive', action='store_true',
                        help='消融：关闭 SupCon 对比损失')
    parser.add_argument('--disable_hash', action='store_true',
                        help='消融：关闭哈希损失')
    parser.add_argument('--max_train_batches', type=int, default=0,
                        help='调试/冒烟：每个 epoch 最多训练批次数，0=全部')
    parser.add_argument('--max_eval_batches', type=int, default=0,
                        help='调试/冒烟：每次评估最多批次数，0=全部')
    parser.add_argument('--metrics_json', type=str, default=None,
                        help='最终测试指标输出路径')

    # ---- 阶段配置 ----
    parser.add_argument('--stage', type=str, default='2',
                        choices=['1', '2', 'all'],
                        help='训练阶段：1=自监督预训练，2=监督微调，all=两阶段连续')
    parser.add_argument('--epochs_s1', type=int, default=50,
                        help='Stage 1 最大 epoch 数')
    parser.add_argument('--epochs_s2', type=int, default=30,
                        help='Stage 2 最大 epoch 数')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size（Stage 2 建议 32，Stage 1 可用 64）')
    parser.add_argument('--batch_size_s1', type=int, default=64,
                        help='Stage 1 batch size（可用更大的）')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='DataLoader worker 数')

    # ---- 学习率 ----
    parser.add_argument('--lr_s1', type=float, default=1e-4,
                        help='Stage 1 学习率')
    parser.add_argument('--lr_s2', type=float, default=2e-5,
                        help='Stage 2 学习率')
    parser.add_argument('--lr_ratio', type=int, default=10,
                        help='超网络部分 lr 倍数')
    parser.add_argument('--weight_decay', type=float, default=5e-4,
                        help='权重衰减')
    parser.add_argument('--warmup_epochs', type=int, default=5,
                        help='学习率预热 epoch 数')

    # ---- 模型配置 ----
    parser.add_argument('--embed_dim', type=int, default=128,
                        help='嵌入向量维度')
    parser.add_argument('--hidden_proj', type=int, default=512,
                        help='投影头隐藏层维度')
    parser.add_argument('--use_attack_aware', action='store_true',
                        help='使用攻击类型感知投影头')
    parser.add_argument('--use_transformer', action='store_true',
                        help='启用多层次特征 Transformer 融合模块')
    parser.add_argument('--transformer_layers', type=int, default=2,
                        help='Transformer 编码器层数')
    parser.add_argument('--transformer_heads', type=int, default=4,
                        help='Transformer 注意力头数')
    parser.add_argument('--transformer_grid', type=int, default=4,
                        help='每层特征池化后的 token 网格尺寸')
    parser.add_argument('--pretrained', type=str, default=None,
                        help='预训练模型路径（.pkl 或 .pth）')

    # ---- 损失权重 ----
    parser.add_argument('--supcon_weight', type=float, default=1.0,
                        help='SupCon 损失权重')
    parser.add_argument('--reg_weight', type=float, default=0.5,
                        help='回归损失权重')
    parser.add_argument('--ranking_weight', type=float, default=0.3,
                        help='排序损失权重')
    parser.add_argument('--temperature', type=float, default=0.07,
                        help='InfoNCE / SupCon 温度参数')
    parser.add_argument('--triplet_margin', type=float, default=0.2,
                        help='Triplet Loss margin')
    parser.add_argument('--use_soft_weight', action='store_true',
                        help='使用软标签加权')

    # ---- 数据增强 ----
    parser.add_argument('--img_size', type=int, default=224,
                        help='图像输入尺寸')
    parser.add_argument('--patch_num', type=int, default=25,
                        help='每张图的 patch 采样数（仅回归阶段）')

    # ---- 评估/推理 ----
    parser.add_argument('--eval', action='store_true',
                        help='评估模式（加载模型后跑测试）')
    parser.add_argument('--model', type=str, default=None,
                        help='评估时使用的模型路径')

    # ---- 其他 ----
    parser.add_argument('--print_freq', type=int, default=20,
                        help='打印频率（step）')
    parser.add_argument('--eval_freq', type=int, default=1,
                        help='验证频率（epoch）')
    parser.add_argument('--save_freq', type=int, default=5,
                        help='保存频率（epoch）')

    return parser.parse_args()


def set_seed(seed: int):
    """设置所有随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# =============================================================================
# Stage 1：SimCLR 自监督预训练
# =============================================================================
def train_stage1(model, train_loader, optimizer, scheduler,
                 device, log_writer, args, epoch_start=0):
    """
    Stage 1：SimCLR 风格自监督预训练。
    - 每个样本：同一图像 → 两种随机增广 → InfoNCE Loss
    - 不使用任何标签
    """
    model.train()
    loss_sum, steps = 0.0, 0
    infonce = InfoNCELoss(temperature=args.temperature).to(device)

    t_start = time.time()

    for step, batch in enumerate(train_loader):
        if args.max_train_batches and step >= args.max_train_batches:
            break
        img1 = batch['img1'].to(device)
        img2 = batch['img2'].to(device)

        # 前向（两个 view）
        out1 = model(img1, mode='contrastive')
        out2 = model(img2, mode='contrastive')
        z1, z2 = out1['embedding'], out2['embedding']

        # SimCLR NT-Xent：z1 与 z2 互为正样本
        # 构造 (z1, z2) 拼接 batch
        z = torch.cat([z1, z2], dim=0)   # (2B, D)
        # 正样本对：i 与 i+B 互为正样本（同一原始图的两个增广视图）
        B = z1.size(0)
        idx = torch.arange(B, device=device)
        mask = torch.zeros(2 * B, 2 * B, dtype=torch.bool, device=device)
        mask[idx, idx + B] = True
        mask[idx + B, idx] = True

        loss = infonce(z, mask=mask)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        loss_sum += loss.item()
        steps += 1

        if step % args.print_freq == 0:
            print(f"  [Stage1] Step {step}/{len(train_loader)} | "
                  f"Loss: {loss.item():.4f} | "
                  f"LR: {optimizer.param_groups[0]['lr']:.2e}")

    scheduler.step()
    avg_loss = loss_sum / max(steps, 1)
    elapsed = time.time() - t_start
    print(f"  [Stage1 Epoch] Avg Loss: {avg_loss:.4f} | "
          f"Time: {elapsed:.1f}s")

    return avg_loss


# =============================================================================
# Stage 2：监督微调（联合损失）
# =============================================================================
def train_stage2(model, train_loader, val_loader,
                 optimizer, scheduler, device,
                 log_writer, args,
                 epoch_start=0, best_srcc=0.0):
    """
    Stage 2：监督微调。
    - 数据：SupConDataset（三元组 + 软 MOS 标签）
    - 损失：CombinedContrastiveLoss（SupCon + L1 + Ranking）
    - 指标：SRCC / PLCC
    """
    model.train()
    loss_dict_sum = {'total': 0.0, 'supcon': 0.0,
                     'regression': 0.0, 'ranking': 0.0, 'hash': 0.0}
    steps = 0
    combined_loss = CombinedContrastiveLoss(
        temperature=args.temperature,
        supcon_weight=0.0 if args.disable_contrastive else args.supcon_weight,
        reg_weight=args.reg_weight,
        ranking_weight=0.0 if args.disable_ranking else args.ranking_weight,
        hash_weight=0.0 if args.disable_hash else args.hash_weight,
        triplet_margin=args.triplet_margin,
        use_soft_weight=args.use_soft_weight,
    ).to(device)

    t_start = time.time()

    for step, batch in enumerate(train_loader):
        if args.max_train_batches and step >= args.max_train_batches:
            break
        img_a = batch['anchor'].to(device)
        img_p = batch['pos'].to(device)
        img_n = batch['neg'].to(device)
        mos_a = batch['mos_a'].to(device)
        mos_p = batch['mos_p'].to(device)
        mos_n = batch['mos_n'].to(device)
        atk_p = batch['atk_p_idx'].to(device)
        atk_n = batch['atk_n_idx'].to(device)

        # 三张图拼接为一个 batch，统一过 backbone
        img_all = torch.cat([img_a, img_p, img_n], dim=0)   # (3B, 3, H, W)
        out = model(img_all, mode='dual')
        score_all = out['score']    # (3B,)
        emb_all = out['embedding']  # (3B, 128)

        # 切回 B 份
        B = img_a.size(0)
        score_a, score_p, score_n = score_all[:B], score_all[B:2*B], score_all[2*B:]
        emb_a, emb_p, emb_n = emb_all[:B], emb_all[B:2*B], emb_all[2*B:]

        # 攻击类型标签：anchor 与 pos 同类（同一攻击类型，保持原设计），
        # neg 使用数据集返回的真实攻击类型；neg 为原始图（无攻击，atk_n=-1）时映射到 8
        NO_ATTACK = 8
        atk_neg_label = torch.where(atk_n < 0, torch.full_like(atk_n, NO_ATTACK), atk_n)
        atk_labels = torch.cat([atk_p, atk_p, atk_neg_label], dim=0)  # (3B,)

        # GT 分数（合并 a/p/n）
        gt_scores = torch.cat([mos_a, mos_p, mos_n], dim=0)   # (3B,)

        # 联合损失
        loss_out = combined_loss(
            embedding=emb_all,
            pred_score=score_all,
            gt_score=gt_scores,
            attack_labels=atk_labels,
            hash_logits=out.get('hash_logits'),
            hash_codes=out.get('hash'),
        )

        loss_total = loss_out['total']
        optimizer.zero_grad()
        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        for k in loss_dict_sum:
            loss_dict_sum[k] += loss_out[k].item()
        steps += 1

        if step % args.print_freq == 0:
            print(f"  [Stage2] Step {step}/{len(train_loader)} | "
                  f"Total: {loss_out['total'].item():.4f} | "
                  f"SupCon: {loss_out['supcon'].item():.4f} | "
                  f"Reg: {loss_out['regression'].item():.4f} | "
                  f"Rank: {loss_out['ranking'].item():.4f}")

    scheduler.step()
    avg_losses = {k: v / max(steps, 1) for k, v in loss_dict_sum.items()}
    elapsed = time.time() - t_start

    # ---- 验证 ----
    val_srcc, val_plcc = evaluate(model, val_loader, device, args)
    print(f"  [Stage2 Epoch] Total: {avg_losses['total']:.4f} | "
          f"SupCon: {avg_losses['supcon']:.4f} | "
          f"Reg: {avg_losses['regression']:.4f} | "
          f"Rank: {avg_losses['ranking']:.4f} | "
          f"Val SRCC: {val_srcc:.4f} | PLCC: {val_plcc:.4f} | "
          f"Time: {elapsed:.1f}s")

    # ---- TensorBoard ----
    if log_writer:
        for k, v in avg_losses.items():
            log_writer.add_scalar(f'Loss/{k}', v, epoch_start)
        log_writer.add_scalar('Metric/val_srcc', val_srcc, epoch_start)
        log_writer.add_scalar('Metric/val_plcc', val_plcc, epoch_start)

    return avg_losses, val_srcc, val_plcc


# =============================================================================
# 评估
# =============================================================================
def evaluate(model, data_loader, device, args):
    """在 val/test 上评估 SRCC / PLCC；三元组三个视图都参与指标。"""
    model.eval()
    pred_scores = []
    gt_scores = []

    with torch.no_grad():
        for step, batch in enumerate(data_loader):
            if args.max_eval_batches and step >= args.max_eval_batches:
                break
            if isinstance(batch, dict):
                for image_key, mos_key in (
                    ('anchor', 'mos_a'), ('pos', 'mos_p'), ('neg', 'mos_n')
                ):
                    out = model(batch[image_key].to(device), mode='regression')
                    pred_scores.append(out['score'].cpu().numpy())
                    gt_scores.append(batch[mos_key].cpu().numpy())
            else:
                img, label = batch[0].to(device), batch[1].to(device)
                out = model(img, mode='regression')
                pred_scores.append(out['score'].cpu().numpy())
                gt_scores.append(label.cpu().numpy())

    pred_flat = np.concatenate(pred_scores)
    gt_flat = np.concatenate(gt_scores)

    # 按原始图分组（同一图多个 patch 取平均）
    # 这里简化处理，直接按顺序取平均
    n_patches = args.patch_num if hasattr(args, 'patch_num') else 1
    if n_patches > 1 and len(pred_flat) % n_patches == 0:
        pred_flat = np.mean(pred_flat.reshape(-1, n_patches), axis=1)
        gt_flat = np.mean(gt_flat.reshape(-1, n_patches), axis=1)

    srcc, _ = stats.spearmanr(pred_flat, gt_flat)
    plcc, _ = stats.pearsonr(pred_flat, gt_flat)

    model.train()
    return srcc, plcc


def compute_embedding_visualization(model, data_loader, device, max_samples=200):
    """
    提取嵌入向量，用于 t-SNE 可视化。
    返回 (embeddings, labels, paths) 用于前端绘图。
    """
    model.eval()
    embeddings = []
    labels = []
    paths = []
    count = 0

    with torch.no_grad():
        for batch in data_loader:
            if isinstance(batch, dict):
                img = batch['anchor'].to(device)
                lbl = batch['atk_p_idx'].numpy()
                path_list = batch.get('anchor_name', [''] * img.size(0))
            else:
                img, _ = batch[0].to(device), batch[1]
                lbl = np.zeros(img.size(0), dtype=np.int64)
                path_list = [''] * img.size(0)

            out = model(img, mode='contrastive')
            emb = out['embedding'].cpu().numpy()

            embeddings.append(emb)
            labels.append(lbl)
            paths.extend(path_list)
            count += img.size(0)

            if count >= max_samples:
                break

    all_emb = np.concatenate(embeddings, axis=0)
    all_lbl = np.concatenate(labels, axis=0)
    return all_emb[:count], all_lbl[:count], paths[:count]


# =============================================================================
# 主训练流程
# =============================================================================
def main(args):
    # ---- 设备 ----
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # ---- 种子 ----
    set_seed(args.seed)

    # ---- 目录 ----
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    log_writer = SummaryWriter(args.log_dir) if SummaryWriter is not None else None
    if log_writer is None:
        print('[WARN] tensorboard not installed; TensorBoard logging disabled')

    # ---- 构建模型 ----
    model = ContrastiveSelfAdaptNet(
        embed_dim=args.embed_dim,
        hidden_proj_dim=args.hidden_proj,
        hash_bits=args.hash_bits,
        hash_hidden_dim=args.hash_hidden_dim,
        use_attack_aware=args.use_attack_aware,
        use_transformer=args.use_transformer,
        transformer_layers=args.transformer_layers,
        transformer_heads=args.transformer_heads,
        transformer_grid=args.transformer_grid,
    ).to(device)

    print(f"[模型] 参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"[模型] 超网络参数量: {sum(p.numel() for p in model.hypernet.parameters()):,}")
    print(f"[模型] 投影头参数量: {sum(p.numel() for p in model.proj_head.parameters()):,}")

    # ---- 加载预训练权重（可选）----
    if args.pretrained:
        if args.pretrained.endswith('.pkl'):
            model.load_pretrained(args.pretrained, device)
        else:
            ckpt = torch.load(args.pretrained, map_location=device)
            state_dict = ckpt.get('model_state_dict', ckpt)
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            print(f"Loaded checkpoint from {args.pretrained}")
            if missing:
                print(f"  missing keys: {len(missing)}")
            if unexpected:
                print(f"  unexpected keys: {len(unexpected)}")

    # ==============================
    # Stage 1：自监督预训练
    # ==============================
    if args.stage in ['1', 'all']:
        print("\n" + "="*60)
        print("  STAGE 1: SimCLR 自监督预训练")
        print("="*60)

        # 数据：SimCLR2Dataset（全量图像 + 强增广）
        ds_simclr = datasets.ScreenSimCLR2Dataset(
            root=args.data_root,
            split=args.train_split,
            img_size=args.img_size,
            use_blur=True,
            color_mode=args.color_mode,
        )
        loader_simclr = DataLoader(
            ds_simclr,
            batch_size=args.batch_size_s1,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            collate_fn=datasets.simclr_collate_fn,
        )
        print(f"[Stage1] 数据集: {len(ds_simclr)} 张图, batch_size={args.batch_size_s1}")

        # 真正的 SimCLR 预训练：至少让骨干参与表征学习，而不是只训练
        # 冻结特征上的投影头。
        for p in model.parameters():
            p.requires_grad = True
        backbone_ids = {id(p) for p in model.hypernet.res.parameters()}
        backbone_params = [p for p in model.parameters() if id(p) in backbone_ids]
        head_params = [p for p in model.parameters() if id(p) not in backbone_ids]
        optimizer = torch.optim.Adam([
            {'params': backbone_params, 'lr': args.lr_s1 * 0.1},
            {'params': head_params, 'lr': args.lr_s1},
        ], weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs_s1)

        best_s1_loss = float('inf')

        for epoch in range(args.epochs_s1):
            print(f"\n[Stage1 Epoch {epoch+1}/{args.epochs_s1}]")
            avg_loss = train_stage1(
                model, loader_simclr, optimizer, scheduler,
                device, log_writer, args, epoch
            )

            if avg_loss < best_s1_loss:
                best_s1_loss = avg_loss
                save_path = os.path.join(args.save_dir, 'stage1_best.pth')
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'epoch': epoch,
                    'loss': avg_loss,
                }, save_path)
                print(f"  [OK] Stage1 Best loss={avg_loss:.4f} → {save_path}")

    # ==============================
    # Stage 2：监督微调
    # ==============================
    if args.stage in ['2', 'all']:
        for p in model.parameters():
            p.requires_grad = True

        print("\n" + "=" * 60)
        print("  STAGE 2: 监督微调（对比 + 回归 + 排序 + 哈希）")
        print("=" * 60)

        ds_train = datasets.ScreenTripletDataset(
            root=args.data_root, split=args.train_split,
            img_size=args.img_size, use_transform=True,
            same_source_neg=True, color_mode=args.color_mode,
        )
        ds_val = datasets.ScreenTripletDataset(
            root=args.data_root, split='val',
            img_size=args.img_size, use_transform=False,
            same_source_neg=True, color_mode=args.color_mode,
        )
        ds_test = datasets.ScreenTripletDataset(
            root=args.data_root, split='test',
            img_size=args.img_size, use_transform=False,
            same_source_neg=True, color_mode=args.color_mode,
        )
        loader_train = DataLoader(
            ds_train, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=True,
            collate_fn=datasets.triplet_collate_fn,
        )
        loader_val = DataLoader(
            ds_val, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
            collate_fn=datasets.triplet_collate_fn,
        )
        loader_test = DataLoader(
            ds_test, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
            collate_fn=datasets.triplet_collate_fn,
        )
        print(
            f"[Stage2] train={len(ds_train)}, val={len(ds_val)}, "
            f"test={len(ds_test)} triplets"
        )

        backbone_ids = {id(p) for p in model.hypernet.res.parameters()}
        backbone_params = [p for p in model.parameters() if id(p) in backbone_ids]
        head_params = [p for p in model.parameters() if id(p) not in backbone_ids]
        optimizer = torch.optim.Adam([
            {'params': backbone_params, 'lr': args.lr_s2},
            {'params': head_params, 'lr': args.lr_s2 * args.lr_ratio},
        ], weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[6, 12, 18], gamma=0.1
        )

        best_srcc = -1.0
        best_plcc = 0.0
        best_epoch = -1
        best_model_path = os.path.join(args.save_dir, 'stage2_best.pth')
        log_path = os.path.join(args.save_dir, 'training_log.csv')
        with open(log_path, 'w', encoding='utf-8') as log_file:
            log_file.write(
                'epoch,total,supcon,regression,ranking,hash,val_srcc,val_plcc\n'
            )

            for epoch in range(args.epochs_s2):
                print(f"\n[Stage2 Epoch {epoch+1}/{args.epochs_s2}]")
                avg_losses, val_srcc, val_plcc = train_stage2(
                    model, loader_train, loader_val,
                    optimizer, scheduler, device,
                    log_writer, args, epoch_start=epoch, best_srcc=best_srcc,
                )
                log_file.write(
                    f"{epoch + 1},{avg_losses['total']:.6f},"
                    f"{avg_losses['supcon']:.6f},{avg_losses['regression']:.6f},"
                    f"{avg_losses['ranking']:.6f},{avg_losses['hash']:.6f},"
                    f"{val_srcc:.6f},{val_plcc:.6f}\n"
                )
                log_file.flush()

                if np.isfinite(val_srcc) and val_srcc > best_srcc:
                    best_srcc = float(val_srcc)
                    best_plcc = float(val_plcc) if np.isfinite(val_plcc) else 0.0
                    best_epoch = epoch
                    torch.save({
                        'model_state_dict': model.state_dict(),
                        'epoch': epoch,
                        'val_srcc': best_srcc,
                        'val_plcc': best_plcc,
                        'hash_bits': args.hash_bits,
                        'color_mode': args.color_mode,
                        'args': vars(args),
                    }, best_model_path)
                    print(
                        f"  [BEST] Best val SRCC={best_srcc:.4f}, "
                        f"PLCC={best_plcc:.4f} -> {best_model_path}"
                    )

                if (epoch + 1) % args.save_freq == 0:
                    torch.save({
                        'model_state_dict': model.state_dict(),
                        'epoch': epoch,
                        'val_srcc': val_srcc,
                        'val_plcc': val_plcc,
                        'args': vars(args),
                    }, os.path.join(args.save_dir, f'stage2_epoch{epoch+1}.pth'))

        if os.path.exists(best_model_path):
            checkpoint = torch.load(best_model_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])

        test_srcc, test_plcc = evaluate(model, loader_test, device, args)
        metrics_path = args.metrics_json or 'reports/srcc_plcc.json'
        os.makedirs(os.path.dirname(os.path.abspath(metrics_path)), exist_ok=True)
        metrics = {
            'status': 'smoke' if args.max_train_batches or args.max_eval_batches else 'full',
            'model': 'ScreenHash-IQA',
            'hash_bits': args.hash_bits,
            'color_mode': args.color_mode,
            'train_split': args.train_split,
            'test_split': 'test',
            'best_epoch': best_epoch + 1 if best_epoch >= 0 else None,
            'best_val_srcc': best_srcc if best_srcc >= 0 else None,
            'best_val_plcc': best_plcc if np.isfinite(best_plcc) else None,
            'test_srcc': float(test_srcc) if np.isfinite(test_srcc) else None,
            'test_plcc': float(test_plcc) if np.isfinite(test_plcc) else None,
            'max_train_batches': args.max_train_batches,
            'max_eval_batches': args.max_eval_batches,
            'args': vars(args),
        }
        with open(metrics_path, 'w', encoding='utf-8') as handle:
            json.dump(metrics, handle, ensure_ascii=False, indent=2)
        print(f"\nMetrics -> {metrics_path}")
        print(f"Test SRCC={test_srcc:.4f}, PLCC={test_plcc:.4f}")

    # ---- 嵌入可视化（t-SNE）----
    if args.stage in ['2', 'all'] and not args.max_train_batches:
        print("\n生成 t-SNE 可视化数据...")
        ds_vis = datasets.ScreenTripletDataset(
            root=args.data_root,
            split='test',
            img_size=args.img_size,
            use_transform=False,
        )
        loader_vis = DataLoader(ds_vis, batch_size=args.batch_size,
                                shuffle=False,
                                collate_fn=datasets.triplet_collate_fn)

        embeddings, labels, paths = compute_embedding_visualization(
            model, loader_vis, device, max_samples=500
        )

        # 保存为 numpy 供前端使用
        np.save(os.path.join(args.save_dir, 'tsne_embeddings.npy'), embeddings)
        np.save(os.path.join(args.save_dir, 'tsne_labels.npy'), labels)

        # 简单的 2D t-SNE 降维（sklearn）
        try:
            from sklearn.manifold import TSNE
            tsne = TSNE(n_components=2, perplexity=30, random_state=args.seed)
            coords_2d = tsne.fit_transform(embeddings)
            np.save(os.path.join(args.save_dir, 'tsne_coords_2d.npy'), coords_2d)
            print(f"  t-SNE 坐标已保存（shape={coords_2d.shape}）")
        except ImportError:
            print("  sklearn 未安装，跳过 t-SNE（pip install scikit-learn）")

    print(f"\n[OK] 全部训练完成，模型保存在: {args.save_dir}")
    if log_writer is not None:
        log_writer.close()


# =============================================================================
# 评估模式
# =============================================================================
def eval_only(args):
    """加载模型，在测试集上评估。"""
    device = torch.device(args.device if args.device else
                          ('cuda' if torch.cuda.is_available() else 'cpu'))

    ckpt = torch.load(args.model, map_location=device)
    ckpt_args = ckpt.get('args', {}) if isinstance(ckpt, dict) else {}
    hash_bits = ckpt.get('hash_bits', ckpt_args.get('hash_bits', args.hash_bits))
    color_mode = ckpt.get('color_mode', ckpt_args.get('color_mode', args.color_mode))
    model = ContrastiveSelfAdaptNet(
        embed_dim=args.embed_dim,
        hash_bits=hash_bits,
        hash_hidden_dim=args.hash_hidden_dim,
        use_attack_aware=args.use_attack_aware,
        # 结构参数优先从 checkpoint 读取，保证与训练时一致
        use_transformer=bool(ckpt_args.get('use_transformer', args.use_transformer)),
        transformer_layers=int(ckpt_args.get('transformer_layers', args.transformer_layers)),
        transformer_heads=int(ckpt_args.get('transformer_heads', args.transformer_heads)),
        transformer_grid=int(ckpt_args.get('transformer_grid', args.transformer_grid)),
    ).to(device)

    state_dict = ckpt.get('model_state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"Loaded: {args.model}")
    if missing:
        print(f"  missing keys: {len(missing)}")
    if unexpected:
        print(f"  unexpected keys: {len(unexpected)}")

    ds_test = datasets.ScreenTripletDataset(
        root=args.data_root,
        split='test',
        img_size=args.img_size,
        use_transform=False,
        color_mode=color_mode,
    )
    loader_test = DataLoader(
        ds_test, batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers,
        collate_fn=datasets.triplet_collate_fn,
    )

    srcc, plcc = evaluate(model, loader_test, device, args)
    print(f"\n{'='*40}")
    print(f"  Test SRCC : {srcc:.4f}")
    print(f"  Test PLCC : {plcc:.4f}")
    print(f"{'='*40}")

    output_path = args.metrics_json or 'reports/srcc_plcc_eval.json'
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as handle:
        json.dump({
            'status': 'eval',
            'model_path': args.model,
            'hash_bits': hash_bits,
            'color_mode': color_mode,
            'test_srcc': float(srcc),
            'test_plcc': float(plcc),
            'max_eval_batches': args.max_eval_batches,
        }, handle, ensure_ascii=False, indent=2)
    print(f"Metrics -> {output_path}")
    return srcc, plcc


# =============================================================================
# 入口
# =============================================================================
if __name__ == '__main__':
    args = parse_args()

    if args.eval:
        eval_only(args)
    else:
        main(args)

