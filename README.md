# 屏幕图像哈希质量评价系统（ScreenHash-IQA）

> 状态：**后端 + 单体网页已打通，前端为 Flask 内置模板**（不依赖独立 Vue 工程）。
> 本文档描述的是**当前代码的真实状态**，与旧版文档（提到 FastAPI / Vue 3 / localhost:3000）不一致的地方以本文为准。

---

## 项目简介

面向**屏幕内容图像**的无参考质量评价（NR-IQA）系统。在 HyperIQA 超网络架构基础上加入**对比学习**分支与**质量感知哈希**分支，一次前向同时输出：

- **质量分数**（0~100）
- **64 位二进制哈希码**（质量信息已编码进哈希，可用于基于哈希的高效检索）

配套一个 Flask 单体 Web 服务，页面与接口同源，一个进程即可跑起来。

| 层 | 技术栈 |
|---|---|
| 后端 | Python + Flask + PyTorch + OpenCV |
| 页面 | Flask Jinja2 模板（`templates/index.html`、`templates/admin.html`），原生 JS + CSS |

---

## 快速开始

### 1. 环境

```bash
conda create -n iqa python=3.10 -y && conda activate iqa

# PyTorch 必须单独装（清华镜像不提供这些版本）
pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 \
    --index-url https://download.pytorch.org/whl/cu118
#   没有显卡就把 cu118 改成 cpu

# 其余依赖
pip install -r Image_quality_assessment_IQA/requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 2. 模型权重

仓库不含权重（GitHub 单文件上限 100 MB，权重约 105 MB/个）。拿到 `iqa_weights.rar` 后解压到 `Image_quality_assessment_IQA/` 目录下：

| 文件 | 大小 | 用途 | 是否必需 |
|---|---:|---|---|
| `models_contrastive/stage2_best.pth` | 106 MB | ScreenHash-IQA 主模型，质量分数 + 64 位质量感知哈希 | **必需** |
| `pretrained/koniq_pretrained.pkl` | 105 MB | KonIQ 通用 IQA 基线，用于对比实验 | 可选 |

**只放主模型网页端就能完整运行**，只是模型下拉框少一项。代码会自动扫描 `models_contrastive/` 与 `pretrained/`，无需手动指定。

详细的放置位置、解压命令与验证方法见 [`Image_quality_assessment_IQA/pretrained/模型安装.txt`](Image_quality_assessment_IQA/pretrained/模型安装.txt)。

### 3. 启动

```bash
cd Image_quality_assessment_IQA
python app.py
```

| 地址 | 用途 |
|---|---|
| <http://127.0.0.1:5000/> | 用户端：上传图片 → 质量评分 + 哈希 |
| <http://127.0.0.1:5000/admin> | 管理端：批量检测、报告流转、导出 |
| <http://127.0.0.1:5000/api/health> | 健康检查（返回设备、默认模型、模型数量） |

远程服务器需做端口转发：

```powershell
ssh -p 31224 -L 5000:localhost:5000 root@<server>
```

---

## 系统架构

```
                      浏览器
                        │
                        ▼
┌───────────────────────────────────────────────────┐
│           Flask 单体服务 (app.py)                 │
│   http://127.0.0.1:5000                          │
│  ┌────────────────┐   ┌──────────────────────┐   │
│  │ templates/     │   │  /api/analyze        │   │
│  │  index.html    │   │  /api/analyze/batch  │   │
│  │  admin.html    │   │  /api/hash/compare   │   │
│  │  （页面与接口  │   │  /api/models /info   │   │
│  │    同源，无需  │   │  /api/admin/*        │   │
│  │    跨域配置）  │   └──────────┬───────────┘   │
│  └────────────────┘              │               │
│                    ┌─────────────▼────────────┐  │
│                    │   iqa_predictor.py       │  │
│                    │   ScreenHashPredictor    │  │
│                    │   IQAPredictor(legacy)   │  │
│                    └─────────────┬────────────┘  │
└──────────────────────────────────┼───────────────┘
                                   │
                                   ▼
┌───────────────────────────────────────────────────┐
│  contrastive_models.py                           │
│  ContrastiveSelfAdaptNet                         │
│    ├── ResNet-50 + LDA 局部失真感知  → 224 维特征 │
│    ├── 超网络 (SelfAdapt_Net) → 动态生成权重       │
│    ├── TargetNet          → 质量分数 (0~100)      │
│    ├── ProjectionHead     → 128 维对比嵌入        │
│    └── HashHead           → 64 位二值哈希         │
└───────────────────────────────────────────────────┘
```

### 模型结构要点

- **超网络**：不直接输出分数，而是**生成 TargetNet 五层全连接的权重与偏置**（224→112→56→28→14→1），实现「每张图一套评价网络」
- **LDA 模块**：挂在 ResNet-50 四个 stage 后，提取局部失真描述子，弥补屏幕图像失真的局部性
- **哈希头**：`StraightThroughSign` 前向硬二值化、反向梯度直通，可微训练
- **哈希损失**由三部分组成：量化误差 + 位均衡 + **哈希相似度与质量相似度对齐**（把质量信息编进哈希的关键）

---

## 核心功能

### 用户端

- 图片上传（jpg / jpeg / png / bmp，单张 ≤ 20 MB）
- 质量分数（0~100）与等级划分（卓越 / 良好 / 一般 / 较差）
- 64 位哈希：hex 串与二进制串同时展示
- 哈希对比：任意两个哈希的汉明距离与相似度
- 批量评估

### 管理端

- 批量检测（≤ 200 张/次）
- 报告生成与状态流转（待处理 / 已优化 / 已替换 / 已忽略）
- 报告导出
- 汇总统计

### 训练与评估脚本

| 脚本 | 作用 |
|---|---|
| `train_contrastive.py` | 两阶段训练（Stage 1 自监督预训练 / Stage 2 监督微调） |
| `scripts/build_splits.py` | 生成 source-disjoint 数据划分（`data/splits/*.json`） |
| `scripts/check_split.py` | 校验划分无泄漏 |
| `scripts/evaluate_hash.py` | 哈希指标：mAP、汉明分离度、位均衡、SRCC/PLCC |
| `scripts/evaluate_baseline.py` | KonIQ 基线评估，产出对比表 |
| `scripts/run_ablation.py` | 消融实验编排（full / no_ranking / no_contrastive / no_hash / rgb） |
| `scripts/smoke_api.py` | 接口冒烟测试 |
| `tests/test_pipeline.py` | 端到端流程测试 |

---

## 当前实测性能

| 指标 | ScreenHash-IQA | KonIQ 基线 | 提升 |
|---|---:|---:|---:|
| 测试集 SRCC | **0.3939** | 0.1420 | +177% |
| 测试集 PLCC | **0.4045** | 0.1664 | +143% |

其他：

| 指标 | 数值 |
|---|---:|
| 验证集 SRCC / PLCC | 0.4646 / 0.4650 |
| 哈希位均衡误差 | 0.3790 |
| 同源 / 异源汉明距离 | 19.65 / 26.92 |
| 汉明分离度 | 7.27 |
| 检索 mAP | 0.2837 |

> **标签说明**：以上标签为从失真文件名推导的**伪 MOS**（`soft_mos_from_filename`），非真实主观评分分数；不同攻击类型的档位量纲并不完全一致，这是当前性能的主要上限来源。
>
> 完整结果见 [`Image_quality_assessment_IQA/reports/`](Image_quality_assessment_IQA/reports/)。

### 已知问题

1. **Stage 1 预训练权重未被 Stage 2 使用**（`pretrained: null`），加上 `--pretrained models_contrastive/stage1_best.pth` 通常还能提升
2. **损失量级失衡**：regression ≈ 11.7、supcon ≈ 6.5、hash ≈ 0.045，三者量级差三个数量级，hash 项实际贡献极小
3. **消融实验当前配置为 1 epoch 冒烟参数**，正式消融需用与主训练一致的 `epochs_s2=30 / batch_size=32`
4. `evaluate_hash.py` 的评估口径与训练时不完全一致，其 SRCC/PLCC 与 `reports/srcc_plcc.json` 不可直接对比

---

## 项目结构

```
IQA/
├── README.md                                  # 本文件
│
├── Image_quality_assessment_IQA/              # 主工程
│   ├── app.py                                 # Flask 入口（页面 + 接口）
│   ├── iqa_predictor.py                       # 预测器封装（ScreenHash / legacy）
│   ├── contrastive_models.py                  # ContrastiveSelfAdaptNet
│   ├── contrastive_losses.py                  # SupCon / Triplet / Hash / 联合损失
│   ├── models.py                              # SelfAdapt_Net 超网络、TargetNet、ResNet+LDA
│   ├── screen_dataset.py                      # 三元组 / SupCon / SimCLR2 数据集
│   ├── train_contrastive.py                   # 两阶段训练脚本
│   ├── templates/
│   │   ├── index.html                         # 用户端页面
│   │   └── admin.html                         # 管理端页面
│   ├── scripts/                               # 划分 / 评估 / 消融 / 冒烟
│   ├── tests/test_pipeline.py
│   ├── models_contrastive/                    # 训练产物（git 忽略）
│   ├── pretrained/                            # 权重（git 忽略，仅保留说明文件）
│   ├── reports/                               # 评估结果
│   ├── data/                                  # 数据集（git 忽略）
│   ├── requirements.txt
│   ├── QUICKSTART.md                          # 快速开始与故障排查
│   └── pretrained/模型安装.txt                 # 权重放置说明
│
└── front-end-template/                        # 独立 Vue 前端（未接入，当前不使用）
```

---

## 训练流程

```bash
cd Image_quality_assessment_IQA

# Stage 1：自监督预训练（SimCLR2 + InfoNCE）
python train_contrastive.py --stage 1 --epochs_s1 50 --batch_size_s1 64

# Stage 2：监督微调（SupCon + 回归 + 排序 + 哈希）
python train_contrastive.py --stage 2 --epochs_s2 30 --batch_size 32 \
    --pretrained models_contrastive/stage1_best.pth

# 两阶段连续
python train_contrastive.py --stage all
```

### 评估

```bash
# 哈希指标 + mAP + 汉明分离度
python scripts/evaluate_hash.py --model models_contrastive/stage2_best.pth --device cuda

# KonIQ 基线（用于对比表）
python scripts/evaluate_baseline.py --model pretrained/koniq_pretrained.pkl --device cuda

# 训练脚本内置评估
python train_contrastive.py --eval --model models_contrastive/stage2_best.pth --device cuda
```

---

## 后续计划

| 方向 | 说明 |
|---|---|
| 接入 Stage 1 预训练 | 当前 `pretrained: null`，是收益最高的单项改进 |
| 重标定损失权重 | 让三项损失量级可比，释放哈希分支的学习能力 |
| 正式消融实验 | 用与主训练一致的参数重跑五个变体 |
| 攻击感知投影头 | `use_attack_aware=True`，让嵌入向量携带失真类型信息 |
| 接入真实主观评分 | 当前伪 MOS 量纲不统一，是性能天花板 |
| 跨数据集验证 | SCID 等真实 MOS 数据集适配 |
| 分布式推理 | 模型蒸馏为静态 CNN，缓解超网络参数量带来的延迟 |
