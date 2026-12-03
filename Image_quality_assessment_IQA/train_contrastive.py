# -*- coding: utf-8 -*-
"""
train_contrastive.py
====================
基于对比学习的屏幕图像质量评价训练脚本。

两阶段训练：
  Stage 1 : SimCLR 自监督预训练（不使用任何标签）
  Stage 2 : 监督微调（SupCon + 回归 + 排序 + 哈希 联合损失）

用法：
  python train_contrastive.py --stage 1 --epochs_s1 50 --batch_size_s1 64
  python train_contrastive.py --stage 2 --epochs_s2 30 --batch_size 32
  python train_contrastive.py --stage all --epochs_s1 50 --epochs_s2 30
  python train_contrastive.py --eval --model models_contrastive/stage2_best.pth

数据：screen_dataset.py   模型：contrastive_models.py
损失：contrastive_losses.py   指标：SRCC / PLCC
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import scipy.stats as stats
import torch
from torch.utils.data import DataLoader

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # TensorBoard is optional for smoke runs.
    SummaryWriter = None

import screen_dataset as datasets
from contrastive_losses import CombinedContrastiveLoss, InfoNCELoss
from contrastive_models import ContrastiveSelfAdaptNet, load_from_checkpoint

STAGES = ['1', '2', 'all']


# =============================================================================
# 命令行参数
# =============================================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description='Screen IQA Contrastive Learning Training',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    def add(default, name, help_text, **kwargs):
        parser.add_argument(f'--{name}', default=default, help=help_text, **kwargs)

    # ---- 基础配置 ----
    add(42, 'seed', '随机种子', type=int)
    add(None, 'device', 'cuda:0 / cpu，默认自动检测')
    add('data/MyScreenDataset', 'data_root', 'MyScreenDataset 根目录')
    add('./models_contrastive', 'save_dir', '模型保存目录')
    add('./logs_contrastive', 'log_dir', 'TensorBoard 日志目录')
    add('train', 'train_split', '训练集划分', choices=['train', 'val', 'test'])
    add('rgb_hsv', 'color_mode', '输入颜色模式', choices=['rgb', 'rgb_hsv'])
    add(64, 'hash_bits', '二值哈希位数', type=int)
    add(512, 'hash_hidden_dim', '哈希头隐藏维度', type=int)
    add(1.0, 'hash_weight', '哈希损失权重', type=float)
    # ---- 消融开关 ----
    add(False, 'disable_ranking', '消融：关闭排序损失', action='store_true')
    add(False, 'disable_contrastive', '消融：关闭 SupCon 对比损失', action='store_true')
    add(False, 'disable_hash', '消融：关闭哈希损失', action='store_true')
    add(0, 'max_train_batches', '调试/冒烟：每个 epoch 最多训练批次数，0=全部', type=int)
    add(0, 'max_eval_batches', '调试/冒烟：每次评估最多批次数，0=全部', type=int)
    add(None, 'metrics_json', '最终测试指标输出路径')

    # ---- 阶段配置 ----
    add('2', 'stage', '训练阶段：1=自监督预训练，2=监督微调，all=两阶段连续', choices=STAGES)
    add(50, 'epochs_s1', 'Stage 1 最大 epoch 数', type=int)
    add(30, 'epochs_s2', 'Stage 2 最大 epoch 数', type=int)
    add(32, 'batch_size', 'Batch size（Stage 2 建议 32）', type=int)
    add(64, 'batch_size_s1', 'Stage 1 batch size（可用更大的）', type=int)
    add(4, 'num_workers', 'DataLoader worker 数', type=int)

    # ---- 学习率 ----
    add(1e-4, 'lr_s1', 'Stage 1 学习率', type=float)
    add(2e-5, 'lr_s2', 'Stage 2 学习率', type=float)
    add(10, 'lr_ratio', '超网络部分 lr 倍数', type=int)
    add(5e-4, 'weight_decay', '权重衰减', type=float)
    add(5, 'warmup_epochs', '学习率预热 epoch 数', type=int)

    # ---- 模型配置 ----
    add(128, 'embed_dim', '嵌入向量维度', type=int)
    add(512, 'hidden_proj', '投影头隐藏层维度', type=int)
    add(False, 'use_attack_aware', '使用攻击类型感知投影头', action='store_true')
    add(False, 'use_transformer', '启用多层次特征 Transformer 融合模块', action='store_true')
    add(2, 'transformer_layers', 'Transformer 编码器层数', type=int)
    add(4, 'transformer_heads', 'Transformer 注意力头数', type=int)
    add(4, 'transformer_grid', '每层特征池化后的 token 网格尺寸', type=int)
    add(None, 'pretrained', '预训练模型路径（.pkl 或 .pth）')

    # ---- 损失权重 ----
    add(1.0, 'supcon_weight', 'SupCon 损失权重', type=float)
    add(0.5, 'reg_weight', '回归损失权重', type=float)
    add(0.3, 'ranking_weight', '排序损失权重', type=float)
    add(0.07, 'temperature', 'InfoNCE / SupCon 温度参数', type=float)
    add(0.2, 'triplet_margin', 'Triplet Loss margin', type=float)
    add(False, 'use_soft_weight', '使用软标签加权', action='store_true')

    # ---- 数据增强 ----
    add(224, 'img_size', '图像输入尺寸', type=int)
    add(25, 'patch_num', '每张图的 patch 采样数（仅回归阶段）', type=int)

    # ---- 评估/推理 ----
    add(False, 'eval', '评估模式（加载模型后跑测试）', action='store_true')
    add(None, 'model', '评估时使用的模型路径')

    # ---- 其他 ----
    add(20, 'print_freq', '打印频率（step）', type=int)
    add(1, 'eval_freq', '验证频率（epoch）', type=int)
    add(5, 'save_freq', '保存频率（epoch）', type=int)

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
# 公共工具
# =============================================================================
def build_model(args) -> ContrastiveSelfAdaptNet:
    """按命令行参数构造模型。"""
    return ContrastiveSelfAdaptNet(
        embed_dim=args.embed_dim,
        hidden_proj_dim=args.hidden_proj,
        hash_bits=args.hash_bits,
        hash_hidden_dim=args.hash_hidden_dim,
        use_attack_aware=args.use_attack_aware,
        use_transformer=args.use_transformer,
        transformer_layers=args.transformer_layers,
        transformer_heads=args.transformer_heads,
        transformer_grid=args.transformer_grid,
    )


def build_loader(dataset, batch_size, args, shuffle, collate_fn):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=args.num_workers, pin_memory=True,
                      collate_fn=collate_fn)


def param_groups(model, backbone_lr, head_lr):
    """把骨干（ResNet）与其余部分分成两组，便于分别设置学习率。"""
    backbone_ids = {id(p) for p in model.hypernet.res.parameters()}
    backbone = [p for p in model.parameters() if id(p) in backbone_ids]
    head = [p for p in model.parameters() if id(p) not in backbone_ids]
    return [{'params': backbone, 'lr': backbone_lr}, {'params': head, 'lr': head_lr}]


def save_checkpoint(model, args, path, **extra):
    """统一保存模型权重 + 结构与运行参数，便于之后直接从 checkpoint 重建。"""
    payload = {'model_state_dict': model.state_dict(), 'args': vars(args)}
    payload.update(extra)
    torch.save(payload, path)


def _batch_cap(loader, limit: int):
    """按 --max_*_batches 截断（0 表示不限制）。"""
    return range(len(loader)) if not limit else range(min(limit, len(loader)))


# =============================================================================
# Stage 1：SimCLR 自监督预训练
# =============================================================================
def train_stage1(model, train_loader, optimizer, scheduler,
                 device, log_writer, args, epoch_start=0):
    """同一图像两种随机增广 → InfoNCE，不使用任何标签。"""
    model.train()
    infonce = InfoNCELoss(temperature=args.temperature).to(device)
    loss_sum, steps = 0.0, 0
    t_start = time.time()

    for step, batch in enumerate(train_loader):
        if args.max_train_batches and step >= args.max_train_batches:
            break
        out1 = model(batch['img1'].to(device), mode='contrastive')
        out2 = model(batch['img2'].to(device), mode='contrastive')
        z1, z2 = out1['embedding'], out2['embedding']
        batch_size = z1.size(0)

        # z1 与 z2 拼接，i 与 i+B 互为正样本视图
        idx = torch.arange(batch_size, device=device)
        mask = torch.zeros(2 * batch_size, 2 * batch_size, dtype=torch.bool, device=device)
        mask[idx, idx + batch_size] = True
        mask[idx + batch_size, idx] = True
        loss = infonce(torch.cat([z1, z2], dim=0), mask=mask)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        loss_sum += loss.item()
        steps += 1
        if step % args.print_freq == 0:
            print(f"  [Stage1] Step {step}/{len(train_loader)} | "
                  f"Loss: {loss.item():.4f} | LR: {optimizer.param_groups[0]['lr']:.2e}")

    scheduler.step()
    avg_loss = loss_sum / max(steps, 1)
    print(f"  [Stage1 Epoch] Avg Loss: {avg_loss:.4f} | Time: {time.time() - t_start:.1f}s")
    return avg_loss


# =============================================================================
# Stage 2：监督微调（联合损失）
# =============================================================================
def train_stage2(model, train_loader, val_loader,
                 optimizer, scheduler, device,
                 log_writer, args,
                 epoch_start=0, best_srcc=0.0):
    """三元组三视图打包成一个 batch，用联合损失训练，并按 SRCC/PLCC 验证。"""
    model.train()
    loss_keys = ('total', 'supcon', 'regression', 'ranking', 'hash')
    loss_sums = dict.fromkeys(loss_keys, 0.0)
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
    no_attack = 8   # neg 为原始图（atk_n = -1）时映射到"无攻击"类别

    for step, batch in enumerate(train_loader):
        if args.max_train_batches and step >= args.max_train_batches:
            break
        batch_size = batch['anchor'].size(0)
        img_all = torch.cat([batch['anchor'], batch['pos'], batch['neg']], dim=0).to(device)
        out = model(img_all, mode='dual')

        atk_n = batch['atk_n_idx'].to(device)
        atk_labels = torch.cat([
            batch['atk_p_idx'].to(device), batch['atk_p_idx'].to(device),
            torch.where(atk_n < 0, torch.full_like(atk_n, no_attack), atk_n),
        ], dim=0)
        gt_scores = torch.cat([batch['mos_a'], batch['mos_p'], batch['mos_n']], dim=0).to(device)

        loss_out = combined_loss(
            embedding=out['embedding'],
            pred_score=out['score'],
            gt_score=gt_scores,
            attack_labels=atk_labels,
            hash_logits=out.get('hash_logits'),
            hash_codes=out.get('hash'),
        )

        optimizer.zero_grad()
        loss_out['total'].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        for key in loss_keys:
            loss_sums[key] += loss_out[key].item()
        steps += 1
        if step % args.print_freq == 0:
            print(f"  [Stage2] Step {step}/{len(train_loader)} | "
                  f"Total: {loss_out['total'].item():.4f} | "
                  f"SupCon: {loss_out['supcon'].item():.4f} | "
                  f"Reg: {loss_out['regression'].item():.4f} | "
                  f"Rank: {loss_out['ranking'].item():.4f}")

    scheduler.step()
    avg_losses = {k: v / max(steps, 1) for k, v in loss_sums.items()}
    elapsed = time.time() - t_start

    val_srcc, val_plcc = evaluate(model, val_loader, device, args)
    print(f"  [Stage2 Epoch] Total: {avg_losses['total']:.4f} | "
          f"SupCon: {avg_losses['supcon']:.4f} | "
          f"Reg: {avg_losses['regression']:.4f} | "
          f"Rank: {avg_losses['ranking']:.4f} | "
          f"Val SRCC: {val_srcc:.4f} | PLCC: {val_plcc:.4f} | "
          f"Time: {elapsed:.1f}s")

    if log_writer:
        for key, value in avg_losses.items():
            log_writer.add_scalar(f'Loss/{key}', value, epoch_start)
        log_writer.add_scalar('Metric/val_srcc', val_srcc, epoch_start)
        log_writer.add_scalar('Metric/val_plcc', val_plcc, epoch_start)

    return avg_losses, val_srcc, val_plcc


# =============================================================================
# 评估
# =============================================================================
def evaluate(model, data_loader, device, args):
    """在 val/test 上评估 SRCC / PLCC；三元组的三个视图都参与指标。"""
    model.eval()
    pred_scores, gt_scores = [], []

    with torch.no_grad():
        for step, batch in enumerate(data_loader):
            if args.max_eval_batches and step >= args.max_eval_batches:
                break
            if isinstance(batch, dict):
                views = (('anchor', 'mos_a'), ('pos', 'mos_p'), ('neg', 'mos_n'))
            else:
                views = ((0, 1),)
            for image_key, mos_key in views:
                out = model(batch[image_key].to(device), mode='regression')
                pred_scores.append(out['score'].cpu().numpy())
                gt_scores.append(batch[mos_key].cpu().numpy())

    pred_flat = np.concatenate(pred_scores)
    gt_flat = np.concatenate(gt_scores)

    # 同一图的多个 patch 取平均后再算相关性
    n_patches = getattr(args, 'patch_num', 1) or 1
    if n_patches > 1 and len(pred_flat) % n_patches == 0:
        pred_flat = np.mean(pred_flat.reshape(-1, n_patches), axis=1)
        gt_flat = np.mean(gt_flat.reshape(-1, n_patches), axis=1)

    srcc, _ = stats.spearmanr(pred_flat, gt_flat)
    plcc, _ = stats.pearsonr(pred_flat, gt_flat)
    model.train()
    return srcc, plcc


def compute_embedding_visualization(model, data_loader, device, max_samples=200):
    """提取嵌入向量，供 t-SNE 可视化使用，返回 (embeddings, labels, paths)。"""
    model.eval()
    embeddings, labels, paths = [], [], []
    count = 0
    with torch.no_grad():
        for batch in data_loader:
            if isinstance(batch, dict):
                img = batch['anchor'].to(device)
                lbl = batch['atk_p_idx'].numpy()
                path_list = batch.get('anchor_name', [''] * img.size(0))
            else:
                img = batch[0].to(device)
                lbl = np.zeros(img.size(0), dtype=np.int64)
                path_list = [''] * img.size(0)

            embeddings.append(model(img, mode='contrastive')['embedding'].cpu().numpy())
            labels.append(lbl)
            paths.extend(path_list)
            count += img.size(0)
            if count >= max_samples:
                break

    return (np.concatenate(embeddings, axis=0)[:count],
            np.concatenate(labels, axis=0)[:count],
            paths[:count])


# =============================================================================
# 主训练流程
# =============================================================================
def run_stage1(model, device, log_writer, args) -> str:
    """Stage 1 训练，返回最优权重路径。"""
    print("\n" + "=" * 60)
    print("  STAGE 1: SimCLR 自监督预训练")
    print("=" * 60)

    ds_simclr = datasets.ScreenSimCLR2Dataset(
        root=args.data_root, split=args.train_split, img_size=args.img_size,
        use_blur=True, color_mode=args.color_mode,
    )
    loader = build_loader(ds_simclr, args.batch_size_s1, args, True,
                          datasets.simclr_collate_fn)
    print(f"[Stage1] 数据集: {len(ds_simclr)} 张图, batch_size={args.batch_size_s1}")

    # 真正的 SimCLR：骨干也参与表征学习，只给较小的学习率，而不是整体冻结
    for p in model.parameters():
        p.requires_grad = True
    optimizer = torch.optim.Adam(
        param_groups(model, args.lr_s1 * 0.1, args.lr_s1), weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs_s1)

    save_path = os.path.join(args.save_dir, 'stage1_best.pth')
    best_loss = float('inf')
    for epoch in range(args.epochs_s1):
        print(f"\n[Stage1 Epoch {epoch + 1}/{args.epochs_s1}]")
        avg_loss = train_stage1(model, loader, optimizer, scheduler,
                                device, log_writer, args, epoch)
        if avg_loss < best_loss:
            best_loss = avg_loss
            save_checkpoint(model, args, save_path, epoch=epoch, loss=avg_loss)
            print(f"  [OK] Stage1 Best loss={avg_loss:.4f} → {save_path}")
    return save_path


def run_stage2(model, device, log_writer, args) -> tuple:
    """Stage 2 训练 + 测试集评估，返回 (test_srcc, test_plcc)。"""
    for p in model.parameters():
        p.requires_grad = True
    print("\n" + "=" * 60)
    print("  STAGE 2: 监督微调（对比 + 回归 + 排序 + 哈希）")
    print("=" * 60)

    def triplet_split(split, use_transform):
        return datasets.ScreenTripletDataset(
            root=args.data_root, split=split, img_size=args.img_size,
            use_transform=use_transform, same_source_neg=True,
            color_mode=args.color_mode,
        )

    ds_train = triplet_split(args.train_split, True)
    loader_train = build_loader(ds_train, args.batch_size, args, True,
                                datasets.triplet_collate_fn)
    loaders = {}
    for split in ('val', 'test'):
        loaders[split] = build_loader(triplet_split(split, False), args.batch_size,
                                      args, False, datasets.triplet_collate_fn)
    print(f"[Stage2] train={len(ds_train)}, val={len(loaders['val'].dataset)}, "
          f"test={len(loaders['test'].dataset)} triplets")

    optimizer = torch.optim.Adam(
        param_groups(model, args.lr_s2, args.lr_s2 * args.lr_ratio),
        weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[6, 12, 18], gamma=0.1)

    best_srcc, best_plcc, best_epoch = -1.0, 0.0, -1
    best_model_path = os.path.join(args.save_dir, 'stage2_best.pth')
    log_path = os.path.join(args.save_dir, 'training_log.csv')
    with open(log_path, 'w', encoding='utf-8') as log_file:
        log_file.write('epoch,total,supcon,regression,ranking,hash,val_srcc,val_plcc\n')

        for epoch in range(args.epochs_s2):
            print(f"\n[Stage2 Epoch {epoch + 1}/{args.epochs_s2}]")
            avg_losses, val_srcc, val_plcc = train_stage2(
                model, loader_train, loaders['val'],
                optimizer, scheduler, device, log_writer, args,
                epoch_start=epoch, best_srcc=best_srcc,
            )
            log_file.write(
                f"{epoch + 1},{avg_losses['total']:.6f},{avg_losses['supcon']:.6f},"
                f"{avg_losses['regression']:.6f},{avg_losses['ranking']:.6f},"
                f"{avg_losses['hash']:.6f},{val_srcc:.6f},{val_plcc:.6f}\n"
            )
            log_file.flush()

            if np.isfinite(val_srcc) and val_srcc > best_srcc:
                best_srcc = float(val_srcc)
                best_plcc = float(val_plcc) if np.isfinite(val_plcc) else 0.0
                best_epoch = epoch
                save_checkpoint(model, args, best_model_path, epoch=epoch,
                                val_srcc=best_srcc, val_plcc=best_plcc,
                                hash_bits=args.hash_bits, color_mode=args.color_mode)
                print(f"  [BEST] Best val SRCC={best_srcc:.4f}, "
                      f"PLCC={best_plcc:.4f} -> {best_model_path}")

            if (epoch + 1) % args.save_freq == 0:
                save_checkpoint(model, args,
                                os.path.join(args.save_dir, f'stage2_epoch{epoch + 1}.pth'),
                                epoch=epoch, val_srcc=val_srcc, val_plcc=val_plcc)

    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path, map_location=device)['model_state_dict'])

    test_srcc, test_plcc = evaluate(model, loaders['test'], device, args)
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
    return test_srcc, test_plcc


def export_tsne(model, device, args) -> None:
    """导出嵌入向量与 t-SNE 2D 坐标，供前端可视化。"""
    print("\n生成 t-SNE 可视化数据...")
    ds_vis = datasets.ScreenTripletDataset(
        root=args.data_root, split='test', img_size=args.img_size, use_transform=False)
    loader = DataLoader(ds_vis, batch_size=args.batch_size, shuffle=False,
                        collate_fn=datasets.triplet_collate_fn)
    embeddings, labels, _ = compute_embedding_visualization(model, loader, device, max_samples=500)

    np.save(os.path.join(args.save_dir, 'tsne_embeddings.npy'), embeddings)
    np.save(os.path.join(args.save_dir, 'tsne_labels.npy'), labels)
    try:
        from sklearn.manifold import TSNE
        coords_2d = TSNE(n_components=2, perplexity=30,
                         random_state=args.seed).fit_transform(embeddings)
        np.save(os.path.join(args.save_dir, 'tsne_coords_2d.npy'), coords_2d)
        print(f"  t-SNE 坐标已保存（shape={coords_2d.shape}）")
    except ImportError:
        print("  sklearn 未安装，跳过 t-SNE（pip install scikit-learn）")


def main(args):
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Using device: {device}")
    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    log_writer = SummaryWriter(args.log_dir) if SummaryWriter is not None else None
    if log_writer is None:
        print('[WARN] tensorboard not installed; TensorBoard logging disabled')

    model = build_model(args).to(device)
    print(f"[模型] 参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"[模型] 超网络参数量: {sum(p.numel() for p in model.hypernet.parameters()):,}")
    print(f"[模型] 投影头参数量: {sum(p.numel() for p in model.proj_head.parameters()):,}")

    if args.pretrained:
        if args.pretrained.endswith('.pkl'):
            model.load_pretrained(args.pretrained, device)
        else:
            checkpoint = torch.load(args.pretrained, map_location=device)
            result = model.load_state_dict(
                checkpoint.get('model_state_dict', checkpoint), strict=False)
            print(f"Loaded checkpoint from {args.pretrained}")
            if result.missing_keys:
                print(f"  missing keys: {len(result.missing_keys)}")
            if result.unexpected_keys:
                print(f"  unexpected keys: {len(result.unexpected_keys)}")

    if args.stage in ('1', 'all'):
        run_stage1(model, device, log_writer, args)
    if args.stage in ('2', 'all'):
        run_stage2(model, device, log_writer, args)
        if not args.max_train_batches:
            export_tsne(model, device, args)

    print(f"\n[OK] 全部训练完成，模型保存在: {args.save_dir}")
    if log_writer is not None:
        log_writer.close()


# =============================================================================
# 评估模式
# =============================================================================
def eval_only(args):
    """加载模型，在测试集上评估。"""
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    checkpoint = torch.load(args.model, map_location=device)
    ckpt_args = checkpoint.get('args', {}) if isinstance(checkpoint, dict) else {}
    hash_bits = checkpoint.get('hash_bits', ckpt_args.get('hash_bits', args.hash_bits))
    color_mode = checkpoint.get('color_mode', ckpt_args.get('color_mode', args.color_mode))

    # 结构参数优先从 checkpoint 读取，保证与训练时一致
    model, n_missing, n_unexpected = load_from_checkpoint(
        checkpoint, device=device, report=True)
    print(f"Loaded: {args.model}")
    if n_missing:
        print(f"  missing keys: {n_missing}")
    if n_unexpected:
        print(f"  unexpected keys: {n_unexpected}")

    ds_test = datasets.ScreenTripletDataset(
        root=args.data_root, split='test', img_size=args.img_size,
        use_transform=False, color_mode=color_mode)
    loader_test = DataLoader(ds_test, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers,
                             collate_fn=datasets.triplet_collate_fn)

    srcc, plcc = evaluate(model, loader_test, device, args)
    print(f"\n{'=' * 40}\n  Test SRCC : {srcc:.4f}\n  Test PLCC : {plcc:.4f}\n{'=' * 40}")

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


if __name__ == '__main__':
    cli_args = parse_args()
    eval_only(cli_args) if cli_args.eval else main(cli_args)
