"""
基于过滤后的CSV数据重新生成评估图表
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

# 读取CSV数据
csv_path = 'scid_results/scid_predictions_detail.csv'
df = pd.read_csv(csv_path)

mos = df['MOS'].values
pred = df['Predicted'].values
residual = df['Residual'].values

# 计算相关系数
srcc, _ = spearmanr(mos, pred)
plcc, _ = pearsonr(mos, pred)
rmse = np.sqrt(np.mean((pred - mos) ** 2))
mae = np.mean(np.abs(residual))

print(f'SRCC: {srcc:.4f}')
print(f'PLCC: {plcc:.4f}')
print(f'RMSE: {rmse:.4f}')
print(f'MAE: {mae:.4f}')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 1. 散点图
plt.figure(figsize=(10, 8))
plt.scatter(mos, pred, alpha=0.6, edgecolors='black', linewidth=0.5)
# 添加理想拟合线
min_val = min(mos.min(), pred.min())
max_val = max(mos.max(), pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Ideal Fit')
plt.xlabel('MOS (Ground Truth)', fontsize=14)
plt.ylabel('Predicted Score', fontsize=14)
plt.title(f'SCID Dataset - IQA Prediction Results\nSRCC: {srcc:.4f}, PLCC: {plcc:.4f}', fontsize=16)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('scid_results/scid_scatter_plot_filtered.png', dpi=300, bbox_inches='tight')
plt.close()
print('Scatter plot saved.')

# 2. 直方图
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.hist(mos, bins=20, alpha=0.7, label='MOS', color='blue', edgecolor='black')
plt.xlabel('Score', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.title('MOS Distribution', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.hist(pred, bins=20, alpha=0.7, label='Predicted', color='orange', edgecolor='black')
plt.xlabel('Score', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.title('Predicted Score Distribution', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('scid_results/scid_histogram_filtered.png', dpi=300, bbox_inches='tight')
plt.close()
print('Histogram saved.')

# 3. 残差图
plt.figure(figsize=(10, 6))
plt.scatter(pred, residual, alpha=0.6, edgecolors='black', linewidth=0.5)
plt.axhline(y=0, color='r', linestyle='--', linewidth=2)
plt.xlabel('Predicted Score', fontsize=14)
plt.ylabel('Residual (Predicted - MOS)', fontsize=14)
plt.title(f'Residual Plot\nRMSE: {rmse:.4f}, MAE: {mae:.4f}', fontsize=16)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('scid_results/scid_residuals_filtered.png', dpi=300, bbox_inches='tight')
plt.close()
print('Residual plot saved.')

print('\nAll filtered plots saved to scid_results/')
