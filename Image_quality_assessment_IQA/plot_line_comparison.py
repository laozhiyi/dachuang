"""
曲线对比图：MOS vs Predicted
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 读取CSV数据
csv_path = 'scid_results/scid_predictions_detail.csv'
df = pd.read_csv(csv_path)

mos = df['MOS'].values
pred = df['Predicted'].values
x = np.arange(len(mos))

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

plt.figure(figsize=(16, 6))
plt.plot(x, mos, 'b-o', label='MOS (Ground Truth)', linewidth=1.5, markersize=4, alpha=0.8)
plt.plot(x, pred, 'r-s', label='Predicted', linewidth=1.5, markersize=4, alpha=0.8)

plt.xlabel('Image Index', fontsize=14)
plt.ylabel('Score', fontsize=14)
plt.title('MOS vs Predicted Score Comparison', fontsize=16)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('scid_results/scid_line_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print('Line comparison plot saved to scid_results/scid_line_comparison.png')
