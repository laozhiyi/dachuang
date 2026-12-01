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

## 对比学习在代码中的位置

本项目的对比学习**不是附加的实验分支，而是训练主线的核心**。它分布在四个文件、两个训练阶段中。

### 总览

| 位置 | 文件 | 作用 |
|---|---|---|
| **投影头** | `contrastive_models.py` → `ProjectionHead` | 把 224 维质量特征映射为 128 维 L2 归一化嵌入 |
| **Stage 1 损失** | `contrastive_losses.py` → `InfoNCELoss` | SimCLR NT-Xent，自监督预训练 |
| **Stage 2 损失** | `contrastive_losses.py` → `SupConLoss` | 监督对比，按攻击类型构造正负样本对 |
| **联合损失** | `contrastive_losses.py` → `CombinedContrastiveLoss` | SupCon + 回归 + 排序 + 哈希 的加权组合 |
| **Stage 1 数据** | `screen_dataset.py` → `ScreenSimCLR2Dataset` | 同一图像生成两个强增广视图 |
| **训练循环** | `train_contrastive.py` → `train_stage1` / `train_stage2` | 组合损失计算与反向传播 |

### 1. 投影头 —— 对比学习的载体

`contrastive_models.py` 的 `ProjectionHead` 是唯一新增的可学习结构：

```46:66:c:\Users\Administrator\Desktop\dachuang\BRCD-xin\IQA\Image_quality_assessment_IQA\contrastive_models.py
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
```

结构为 `Linear(224,512) → BN → ReLU → Dropout → Linear(512,128) → BN → L2 归一化`，输出 128 维单位向量。

可选的 `AttackAwareProjection` 会额外拼接攻击类型嵌入（`nn.Embedding(9, 32)`），让嵌入向量携带「这是哪种失真」的信息，通过 `--use_attack_aware` 开启（当前默认关闭）。

### 2. Stage 1 —— SimCLR 自监督预训练（InfoNCE）

`train_stage1()` 中，同一张图的两个增广视图互为正样本：

```209:227:c:\Users\Administrator\Desktop\dachuang\BRCD-xin\IQA\Image_quality_assessment_IQA\train_contrastive.py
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
```

关键点：

- 使用 `mode='contrastive'`，只走投影头不激活质量分支，**此阶段完全不用任何标签**
- 拼接成 `(2B, D)` 后用 mask 标定正样本对，`InfoNCELoss` 支持传入自定义 mask
- 温度 τ 默认 0.07（`--temperature`）
- 数据来自 `ScreenSimCLR2Dataset`，同一图像两种随机增强（模糊概率 0.5）

### 3. Stage 2 —— SupCon 监督对比（主损失）

`CombinedContrastiveLoss` 的第一项，权重默认 1.0（最大）：

```369:370:c:\Users\Administrator\Desktop\dachuang\BRCD-xin\IQA\Image_quality_assessment_IQA\contrastive_losses.py
        # ① 对比损失（SupCon）
        l_supcon = self.supcon(embedding, attack_labels)
        loss_dict['supcon'] = l_supcon
```

SupCon（Khosla et al., 2021）与 SimCLR 的区别在于**正样本由标签定义而非视图配对**：同一种失真类型的样本互为正样本，不同类型互为负样本。

```132:135:c:\Users\Administrator\Desktop\dachuang\BRCD-xin\IQA\Image_quality_assessment_IQA\contrastive_losses.py
        # 正样本 mask：同行同标签，且非自身
        mask_pos = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
        mask_pos.fill_diagonal_(0)
```

`attack_labels` 来自数据集中返回的攻击类型索引（0~7：jpegqual / crops / blur / noise / brightness / contrast / paint / hybrid），由 `train_contrastive.py` 拼接 `atk_p`、`atk_p`、`atk_neg_label` 得到。

### 4. 联合损失 —— 对比学习与其他目标共存

```407:412:c:\Users\Administrator\Desktop\dachuang\BRCD-xin\IQA\Image_quality_assessment_IQA\contrastive_losses.py
        total = (self.supcon_weight * l_supcon +
                 self.reg_weight * l_reg +
                 self.ranking_weight * l_rank +
                 self.hash_weight * l_hash)
```

| 项 | 权重 | 实测量级 | 作用 |
|---|---:|---:|---|
| **SupCon** | **1.0** | **~6.5** | **对比学习：同类失真拉近、异类推远** |
| Regression | 0.5 | ~11.7 | 拟合伪 MOS 分数 |
| Ranking (Triplet) | 0.3 | ~0.03 | 同源图质量序约束 |
| Hash | 1.0 | ~0.045 | 哈希量化 + 均衡 + 质量相似度对齐 |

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
│    ├── MultiScaleTransformerFusion（可选）        │
│    │     layer1~4 多尺度 token → 自注意力融合     │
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

## 多尺度 Transformer 融合（可选，实验中）

ResNet 的 layer1~layer4 分别捕捉像素级细节、局部结构、区域语义和全局语义，但原模型只对各层做独立池化，层与层、区域与区域之间的关系没有建模。`contrastive_models.py` 中的 `MultiScaleTransformerFusion` 用于补上这一环。

### 数据流

1. `models.py` 的 `ResNet` 与 `SelfAdapt_Net` 额外输出 `feat_maps`（四层特征图列表）。
2. 每层特征图经 1×1 卷积投影到 `d_model=128`，再自适应平均池化到 `grid×grid`（默认 4×4），控制注意力的计算量。
3. 加入层级嵌入与位置嵌入，拼接 4 × 16 = 64 个区域 token，并在最前面加一个 CLS token。
4. 经 2 层 `TransformerEncoder`（4 头自注意力）编码，取 CLS 输出。
5. CLS 经线性层映射回 224 维，以**残差**形式加到原始 LDA 特征上，作为超网络、TargetNet、投影头与哈希头的共享输入。

### 设计要点

- **残差输出层零初始化**：初始时融合输出与原特征一致，不破坏预训练权重。
- **默认关闭**（`use_transformer=False`）：现有 `stage2_best.pth` 的结构不变，可直接加载。
- **结构参数随权重保存**：训练时 `--use_transformer`、`--transformer_layers`、`--transformer_heads`、`--transformer_grid` 会写入 checkpoint 的 `args`，推理和评估据此重建模型。
- **开启后需重新训练**：融合模块会改变网络结构，旧权重不能用于开启 Transformer 的模型。

### 使用方式

```bash
# 训练时开启（会生成新的权重，建议使用独立 save_dir）
python train_contrastive.py --stage 2 --use_transformer \
    --transformer_layers 2 --transformer_heads 4 --transformer_grid 4 \
    --save_dir models_contrastive/transformer
```

消融脚本 `scripts/run_ablation.py` 已包含 `with_transformer` 变体，用于与基线对比。

> **状态**：模块已实现并接入训练、推理和评估流程，结构测试见 `tests/test_transformer_fusion.py`。**其对 SRCC/PLCC 的实际提升尚未通过完整训练验证**，本文"当前实测性能"一节仍对应无 Transformer 的模型。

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
| `scripts/run_ablation.py` | 消融实验编排（full / no_ranking / no_contrastive / no_hash / with_transformer / rgb） |
| `scripts/smoke_api.py` | 接口冒烟测试 |
| `tests/test_pipeline.py` | 端到端流程测试 |
| `tests/test_transformer_fusion.py` | Transformer 融合模块的形状、零初始化与前向测试 |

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
│   ├── contrastive_models.py                  # ContrastiveSelfAdaptNet、MultiScaleTransformerFusion
│   ├── contrastive_losses.py                  # SupCon / Triplet / Hash / 联合损失
│   ├── models.py                              # SelfAdapt_Net 超网络、TargetNet、ResNet+LDA
│   ├── screen_dataset.py                      # 三元组 / SupCon / SimCLR2 数据集
│   ├── train_contrastive.py                   # 两阶段训练脚本
│   ├── templates/
│   │   ├── index.html                         # 用户端页面
│   │   └── admin.html                         # 管理端页面
│   ├── scripts/                               # 划分 / 评估 / 消融 / 冒烟
│   ├── tests/test_pipeline.py
│   ├── tests/test_transformer_fusion.py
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
