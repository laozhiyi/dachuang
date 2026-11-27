# ScreenHash-IQA 更新说明

本文件记录 2026-11-27 的重构结果。旧的 `Readme.md` 仍保留原始背景材料；当前可运行流程以本文件为准。

## 已实现

1. **source-disjoint 数据划分**
   - `data/splits/train.json`：139 张原图 / 4726 张失真图
   - `data/splits/val.json`：30 张原图 / 1020 张失真图
   - `data/splits/test.json`：30 张原图 / 1020 张失真图
   - 同一原图及其全部 34 张失真图只属于一个 split。

2. **数据泄漏修复**
   - `screen_dataset.py` 优先读取 `data/splits/*.json`。
   - Stage 1 的 `ScreenSimCLR2Dataset` 只使用当前 split，test 不再进入预训练。

3. **训练修复与 ScreenHash 双头**
   - 修复 Stage 2 每个 epoch 重建 optimizer、导致 scheduler 失效的问题。
   - Stage 2 使用 train 训练、val 选择最佳模型、test 只做最终评估。
   - 模型新增 64-bit hash head、Straight-Through 二值化和 `HashLoss`。
   - 支持排序损失、对比损失、哈希损失、RGB/RGB+HSV 消融开关。

4. **后端真实接口**
   - `GET /api/health`
   - `GET /api/models`
   - `GET /api/info`
   - `POST /api/analyze`
   - `POST /api/analyze/batch`
   - `POST /api/hash/compare`

5. **前端真实调用**
   - 质量评估、批量处理、哈希分析均调用后端。
   - 删除随机质量分、固定假历史结果和模拟模型加载。
   - 历史记录使用 `localStorage` 保存真实分析结果。
   - 模型列表从 `/api/models` 获取。

## 校验

```powershell
# 数据划分完整性
python scripts/check_split.py

# 单元测试
python -m unittest discover -s tests -v

# 后端接口冒烟
python scripts/smoke_api.py
```

## 现有验证产物

- `models_contrastive/smoke/stage1_best.pth`
- `models_contrastive/smoke/stage2_best.pth`
- `models_contrastive/smoke/training_log.csv`
- `reports/baseline_metrics.json`
- `reports/baseline_metrics.md`
- `reports/hash_metrics.json`
- `reports/hash_metrics.md`
- `reports/ablation.md`
- `reports/srcc_plcc.json`

> `smoke` 产物只验证训练和评估链路，不用于论文结论。当前环境只有 CPU，未执行完整的 50/30 epoch 正式训练。

## 正式训练

建议在有 GPU 的环境中运行：

```powershell
python train_contrastive.py `
  --stage all `
  --epochs_s1 50 `
  --epochs_s2 30 `
  --batch_size 16 `
  --batch_size_s1 32 `
  --num_workers 4 `
  --save_dir models_contrastive `
  --log_dir logs_contrastive `
  --metrics_json reports/srcc_plcc.json
```

正式训练完成后，`models_contrastive/stage2_best.pth` 会被后端模型注册表自动发现，并优先作为默认 ScreenHash 模型。

## 基线、哈希指标和消融

```powershell
# 现有 KonIQ/HyperIQA 基线
python scripts/evaluate_baseline.py --num-crops 1 --device cpu

# 新模型哈希指标
python scripts/evaluate_hash.py `
  --model models_contrastive/stage2_best.pth `
  --device cpu

# 五个消融配置（--smoke 只用于验证命令）
python scripts/run_ablation.py --execute --smoke
```

正式实验时应去掉 `--smoke`，并使用 GPU 和完整 train/val/test。

## 启动系统

```powershell
# 终端 1：后端
cd Image_quality_assessment_IQA
python app.py

# 终端 2：前端
cd front-end-template
npm run dev
```

后端默认优先选择非 smoke 的 ScreenHash 模型；如果没有正式训练权重，会回退到 `pretrained/koniq_pretrained.pkl`，此时返回的 64-bit hash 是后端计算的 pHash 基线，不是深度学习哈希。
