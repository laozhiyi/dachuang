# -*- coding: utf-8 -*-
"""
SCID数据集测试脚本
用于在SCID数据集上测试图像质量评估模型并生成效果图
"""

import os
import sys
import random
import numpy as np
import datetime
import warnings
import argparse

import matplotlib
matplotlib.use('Agg')  # 使用非GUI后端，避免在服务器上出现问题
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import curve_fit

import torch
import torchvision
from PIL import Image
import cv2 as cv

import models
import data_loader

warnings.filterwarnings("ignore")


def logistic_func(X, beta1, beta2, beta3, beta4, beta5):
    """
    逻辑斯蒂函数，用于拟合预测分数和主观分数
    """
    logistic = beta1 / (1.0 + np.exp(-beta2 * (X - beta3))) + beta4 * X + beta5
    return logistic


def nonlinear_mapping(pred_scores, MOS):
    """
    非线性映射，使预测分数与主观分数对齐
    """
    initial_beta = [np.max(MOS), 1, np.mean(pred_scores), 0, np.mean(MOS)]
    
    try:
        popt, _ = curve_fit(logistic_func, pred_scores, MOS, p0=initial_beta, maxfev=10000)
        mapped_scores = logistic_func(pred_scores, *popt)
    except:
        mapped_scores = pred_scores
    
    return mapped_scores


def plot_scatter(mos, pred, srcc, plcc, save_path, title='IQA Prediction Results'):
    """
    绘制预测分数 vs 主观分数散点图
    """
    plt.figure(figsize=(10, 10))
    
    # 绘制散点
    plt.scatter(mos, pred, alpha=0.5, s=50, c='steelblue', edgecolors='white', linewidth=0.5)
    
    # 拟合线
    z = np.polyfit(mos, pred, 1)
    p = np.poly1d(z)
    x_line = np.linspace(min(mos), max(mos), 100)
    plt.plot(x_line, p(x_line), 'r--', linewidth=2, label=f'Fitted Line (y={z[0]:.3f}x+{z[1]:.3f})')
    
    # 理想对角线
    plt.plot([min(mos), max(mos)], [min(mos), max(mos)], 'k:', alpha=0.5, label='Ideal (y=x)')
    
    plt.xlabel('Subjective Score (MOS)', fontsize=14)
    plt.ylabel('Predicted Score', fontsize=14)
    plt.title(f'{title}\nSRCC={srcc:.4f}, PLCC={plcc:.4f}', fontsize=16)
    plt.legend(loc='upper left', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Scatter plot saved to: {save_path}')


def plot_histogram(mos, pred, save_path):
    """
    绘制分数分布直方图
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # MOS分布
    axes[0].hist(mos, bins=30, color='steelblue', alpha=0.7, edgecolor='white')
    axes[0].set_xlabel('MOS Score', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title('MOS Score Distribution', fontsize=14)
    axes[0].grid(True, alpha=0.3)
    
    # 预测分数分布
    axes[1].hist(pred, bins=30, color='coral', alpha=0.7, edgecolor='white')
    axes[1].set_xlabel('Predicted Score', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title('Predicted Score Distribution', fontsize=14)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Histogram saved to: {save_path}')


def plot_residuals(mos, pred, save_path):
    """
    绘制残差图
    """
    residuals = pred - mos
    
    plt.figure(figsize=(10, 6))
    plt.scatter(pred, residuals, alpha=0.5, s=50, c='steelblue', edgecolors='white')
    plt.axhline(y=0, color='r', linestyle='--', linewidth=2)
    plt.xlabel('Predicted Score', fontsize=14)
    plt.ylabel('Residual (Predicted - MOS)', fontsize=14)
    plt.title('Residual Plot', fontsize=16)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Residual plot saved to: {save_path}')


def test_scid(config):
    """
    在SCID数据集上测试模型
    """
    print('=' * 60)
    print('Testing on SCID Dataset')
    print('=' * 60)
    
    # 设置GPU
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    
    # 数据集路径 (从demo/Image_quality_assessment_IQA到IQA_dataset)
    folder_path = '../../IQA_dataset/data/SCID/'
    
    # 图片数量 (SCID有1800张失真图像)
    img_num = list(range(0, config.num_test_images))
    
    # 存放结果
    srcc_all = []
    plcc_all = []
    all_predictions = []
    all_mos = []
    
    for i in range(config.train_test_num):
        print(f'\nRound {i + 1}/{config.train_test_num}')
        print('-' * 40)
        
        # 随机打乱并划分
        random.shuffle(img_num)
        test_index = img_num[0:int(round(0.8 * len(img_num)))]  # 80% 测试
        
        # 加载数据
        test_loader = data_loader.DataLoader(
            'scid', folder_path, test_index, 
            config.patch_size, config.test_patch_num, istrain=False)
        test_data = test_loader.get_data()
        
        # 加载模型
        device = torch.device('cuda:0' if torch.cuda.device_count() > 0 else 'cpu')
        model = models.SelfAdapt_Net(16, 112, 224, 112, 56, 28, 14, 7).to(device)
        model.load_state_dict(torch.load(config.pretrained_model, map_location=device))
        model.train(False)
        
        # 测试
        pred_scores = []
        gt_scores = []
        
        # 获取测试数据总数
        total_batches = len(test_data)
        
        for batch_idx, (img, label) in enumerate(test_data):
            # 更新进度条
            if batch_idx % 10 == 0 or batch_idx == total_batches - 1:
                print(f'\r  Processing: [{batch_idx+1}/{total_batches}]', end='', flush=True)
            
            img = torch.tensor(img.to(device=device))
            label = torch.tensor(label.to(device=device))
            
            paras = model(img)
            model_target = models.TargetNet(paras).to(device)
            model_target.train(False)
            pred = model_target(paras['target_in_vec'])
            
            pred_scores.append(float(pred.item()))
            gt_scores = gt_scores + label.cpu().tolist()
        
        print()  # 换行
        
        # 计算每个图像的平均分数
        pred_scores = np.mean(np.reshape(np.array(pred_scores), (-1, config.test_patch_num)), axis=1)
        gt_scores = np.mean(np.reshape(np.array(gt_scores), (-1, config.test_patch_num)), axis=1)
        
        # 保存结果
        all_predictions.extend(pred_scores.tolist())
        all_mos.extend(gt_scores.tolist())
        
        # 计算相关系数
        srcc, _ = stats.spearmanr(pred_scores, gt_scores)
        plcc, _ = stats.pearsonr(pred_scores, gt_scores)
        
        print(f'Test SRCC: {srcc:.4f}, PLCC: {plcc:.4f}')
        srcc_all.append(srcc)
        plcc_all.append(plcc)
    
    # 打印最终结果
    print('\n' + '=' * 60)
    print('Final Results')
    print('=' * 60)
    print(f'Mean SRCC: {np.mean(srcc_all):.4f} ± {np.std(srcc_all):.4f}')
    print(f'Mean PLCC: {np.mean(plcc_all):.4f} ± {np.std(plcc_all):.4f}')
    
    # 创建输出目录
    output_dir = config.output_dir
    os.makedirs(output_dir, exist_ok=True)
    
    # 绘制效果图
    mos_array = np.array(all_mos)
    pred_array = np.array(all_predictions)
    
    # 1. 散点图
    plot_scatter(mos_array, pred_array, 
                 np.mean(srcc_all), np.mean(plcc_all),
                 os.path.join(output_dir, 'scid_scatter_plot.png'),
                 'SCID Dataset - IQA Prediction Results')
    
    # 2. 直方图
    plot_histogram(mos_array, pred_array,
                   os.path.join(output_dir, 'scid_histogram.png'))
    
    # 3. 残差图
    plot_residuals(mos_array, pred_array,
                   os.path.join(output_dir, 'scid_residuals.png'))
    
    # 保存数值结果
    results_file = os.path.join(output_dir, 'scid_results.txt')
    with open(results_file, 'w', encoding='utf-8') as f:
        f.write('SCID Dataset Test Results\n')
        f.write('=' * 50 + '\n\n')
        f.write(f'Mean SRCC: {np.mean(srcc_all):.4f} ± {np.std(srcc_all):.4f}\n')
        f.write(f'Mean PLCC: {np.mean(plcc_all):.4f} ± {np.std(plcc_all):.4f}\n')
        f.write(f'Median SRCC: {np.median(srcc_all):.4f}\n')
        f.write(f'Median PLCC: {np.median(plcc_all):.4f}\n')
        f.write(f'RMSE: {np.sqrt(np.mean((pred_array - mos_array) ** 2)):.4f}\n')
        f.write(f'MAE: {np.mean(np.abs(pred_array - mos_array)):.4f}\n')
        f.write(f'\nNumber of test images: {len(pred_array)}\n')
        f.write(f'Pretrained model: {config.pretrained_model}\n')
    
    print(f'\nResults saved to: {results_file}')
    print(f'\nAll plots saved to: {output_dir}')
    
    # 保存详细预测结果
    detail_file = os.path.join(output_dir, 'scid_predictions_detail.csv')
    with open(detail_file, 'w', encoding='utf-8') as f:
        f.write('MOS,Predicted,Residual\n')
        for mos, pred in zip(all_mos, all_predictions):
            f.write(f'{mos:.4f},{pred:.4f},{pred-mos:.4f}\n')
    print(f'Detailed predictions saved to: {detail_file}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test IQA model on SCID dataset')
    parser.add_argument('--pretrained_model', type=str, 
                        default='pretrained/koniq_pretrained.pkl',
                        help='Path to pretrained model')
    parser.add_argument('--test_patch_num', type=int, default=25,
                        help='Number of patches to test per image')
    parser.add_argument('--patch_size', type=int, default=224,
                        help='Crop size for testing')
    parser.add_argument('--train_test_num', type=int, default=1,
                        help='Number of test rounds')
    parser.add_argument('--num_test_images', type=int, default=100,
                        help='Number of images to test')
    parser.add_argument('--output_dir', type=str, default='./scid_results',
                        help='Directory to save results')
    
    config = parser.parse_args()
    
    start_time = datetime.datetime.now()
    test_scid(config)
    end_time = datetime.datetime.now()
    print(f'\nTotal execution time: {end_time - start_time}')
