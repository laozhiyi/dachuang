# 图像质量自适应评价（IQA）

本代码参考了 HyperIQA 的代码与思想，并对其进行调试、更改，添加可视化界面和 HSV 空间融合。

如需要数据集，可以自行下载，实在找不到也可以通过邮箱联系。

---

## 项目结构总览

```
Image_quality_assessment_IQA/
│
├── 📁 models/                      # 预训练模型权重目录
│   └── resnet50-19c8e357.pth       # ResNet-50 ImageNet预训练权重
│
├── 📁 pretrained/                  # 训练好的模型权重目录
│   ├── koniq_pretrained.pkl       # KonIQ-10k预训练权重
│   ├── livec_model.pkl            # LIVE_Challenge微调权重
│   └── 模型链接.txt                # 权重下载链接
│
├── 📁 selfdata/                    # 自定义测试图片目录
│   ├── 5blur.jpg                   # 示例：模糊图片
│   ├── 40blur.jpg                  # 示例：严重模糊图片
│   └── T_05.jpg                    # 图标文件
│
├── 📁 .idea/                       # PyCharm IDE配置（可忽略）
│
├── 📄 models.py                    # ⭐ 核心模型定义（最重要）
├── 📄 NQSIQASolver.py              # ⭐ 训练/测试求解器
├── 📄 data_loader.py               # 数据加载模块
├── 📄 folders.py                   # 数据集封装类
├── 📄 train_test_IQA.py            # ⭐ 训练/测试入口
├── 📄 main_UI.py                   # ⭐ GUI可视化界面入口
├── 📄 IQA_single_image.py          # 单张图片预测脚本
├── 📄 IQA_folder.py                # 文件夹批量预测脚本
├── 📄 test.py                      # 测试脚本
├── 📄 PyQt_UI.py                   # PyQt5界面代码
├── 📄 PyQt_UI.ui                   # Qt Designer界面设计文件
├── 📄 Readme.md                    # 项目说明文档
├── 📄 Note.txt                     # 笔记文件
└── 📄 selfdata_Score.txt           # 批量预测结果输出
```

---

## 核心文件详解

### 1️⃣ `models.py` - 神经网络模型定义（最重要）

定义了完整的 HyperIQA 模型架构：

| 类名 | 作用 |
|------|------|
| `SelfAdapt_Net` | **自适应质量评价网络** - 主模型，输入图像，输出质量分数 |
| `TargetNet` | **目标网络** - 动态生成的全连接网络 |
| `TargetFC` | **自适应全连接层** - 支持每张图片使用不同权重 |
| `ResNetBackbone` | **ResNet-50 骨干网络** - 特征提取器 |
| `Bottleneck` | **残差块** - ResNet 的基本单元 |
| `resnet50_backbone()` | ResNet-50 工厂函数，支持加载预训练权重 |

**核心思想**：超网络（HyperNet）根据输入图像动态生成目标网络的权重，实现"一图一网络"的自适应评价。

---

### 2️⃣ `NQSIQASolver.py` - 训练与测试求解器

负责模型的训练和测试流程：

| 方法 | 作用 |
|------|------|
| `__init__()` | 初始化数据加载器、模型、优化器 |
| `train()` | 训练循环，包含前向传播、损失计算、反向传播 |
| `test()` | 测试评估，计算 SROCC 和 PLCC 指标 |

**训练策略**：
- ResNet backbone 使用较低学习率（迁移学习）
- HyperNet 部分使用较高学习率（从头训练）
- 使用 SmoothL1Loss 损失函数

---

### 3️⃣ `train_test_IQA.py` - 训练/测试入口

支持命令行参数配置：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--dataset` | live | 数据集：live, csiq, tid2013, livec, koniq-10k, cid2013 |
| `--train_test_num` | 3 | 训练测试重复次数 |
| `--epochs` | 10 | 训练轮数 |
| `--batch_size` | 96 | 批大小 |
| `--patch_size` | 224 | 输入图像尺寸 |
| `--lr` | 2e-5 | 学习率 |

**运行示例**：
```bash
# 在 LIVE 数据集上训练测试
python train_test_IQA.py --dataset live --train_test_num 3

# 在 KonIQ-10k 数据集上训练
python train_test_IQA.py --dataset koniq-10k --epochs 20
```

---

### 4️⃣ `main_UI.py` - GUI可视化界面（推荐使用）

基于 PyQt5 的图形化界面，操作流程：

```
┌─────────────────────────────────────────────────────────┐
│  [选择模型] → [模型初始化] → [打开图像] → [开始预测]     │
└─────────────────────────────────────────────────────────┘
```

**功能特点**：
- 自动检测 GPU/CPU
- 支持加载 `.pkl` / `.pt` 模型权重
- RGB + HSV 双通道融合预测（HSV权重0.2）
- 随机裁剪3次取平均，稳定预测结果
- 质量分数范围：0~100（分数越高，质量越好）

---

### 5️⃣ `data_loader.py` - 数据加载模块

统一管理不同数据集的加载：

| 类/函数 | 作用 |
|---------|------|
| `DataLoader` | 数据加载器，支持训练/测试两种模式 |
| 不同数据集的 transforms | LIVE/CSIQ/TID2013/LIVEChallenge 使用标准 transform |
| KonIQ-10k 特殊处理 | 先 resize 到 512x384 再裁剪 |

**数据增强**（训练集）：
- 随机水平翻转
- 随机裁剪到 224x224
- 归一化处理

---

### 6️⃣ `folders.py` - 数据集封装

将不同格式的数据集统一封装为 PyTorch Dataset：

| 类名 | 对应数据集 | 说明 |
|------|-----------|------|
| `LIVEFolder` | LIVE | 经典IQA数据集，29张原图，982张失真图 |
| `LIVEChallengeFolder` | LIVE_Challenge | 大规模真实失真数据集 |
| `CSIQFolder` | CSIQ | 30张原图，6种失真类型 |
| `Koniq_10kFolder` | KonIQ-10k | 10073张真实场景图片 |
| `TID2013Folder` | TID2013 | 3000张图片，24种失真类型 |
| `CID2013Folder` | CID2013 | 场景感知图像质量 |

**HSV 空间融合**：每个数据集加载时都进行 RGB + HSV 融合（权重0.2），增强颜色感知能力。

---

### 7️⃣ `IQA_single_image.py` - 单张图片预测脚本

快速测试单张图片的脚本，直接输出质量分数。

**修改方式**：修改 `img_path` 变量指定图片路径，修改 `model_path` 指定模型权重。

---

### 8️⃣ `IQA_folder.py` - 文件夹批量预测

批量评估文件夹内所有图片的质量分数。

**输出**：生成 `{文件夹名}_Score.txt`，包含每张图片的名称和分数。

---

## 技术要点

### 核心模型：SelfAdapt_Net

```
输入图像 (224×224)
       ↓
┌──────┴──────┐
│             │
↓             ↓
ResNet-50    LDA模块
骨干网络     (局部失真感知)
    │             │
    └──────┬──────┘
           ↓
      超网络 (HyperNet)
      动态生成权重
           ↓
      目标网络 (TargetNet)
      质量预测分数 (0~100)
```

### HSV 空间融合

将图像转换到 HSV 空间进行处理：
- **H通道**：固定为240（增强色彩一致性）
- **S通道**：保留原始饱和度
- **V通道**：保留原始明度

融合公式：`blend(RGB, HSV, 0.2)`

### 评估指标

| 指标 | 说明 | 理想值 |
|------|------|--------|
| SROCC | Spearman秩相关系数（预测单调性） | 接近1 |
| PLCC | Pearson线性相关系数（预测准确性） | 接近1 |

---

## 快速开始

### 方式一：GUI 可视化界面（推荐）

```bash
python main_UI.py
```

操作步骤：
1. **选择模型** → 点击"选择模型"，从 `./pretrained/` 目录加载权重
2. **模型初始化** → 点击"模型初始化"，将模型加载到 GPU/CPU
3. **打开图像** → 点击"打开图像"，选择待评估的图片
4. **开始预测** → 点击"开始预测"，获取质量分数

---

### 方式二：命令行模式

```bash
# 训练+测试
python train_test_IQA.py --dataset live --train_test_num 3

# 单张图片预测
python IQA_single_image.py

# 批量文件夹预测
python IQA_folder.py
```

---

## 数据集配置

数据集需放置在 `../IQA_dataset/data/` 目录下：

```
../IQA_dataset/data/
├── LIVE/
│   ├── jpgs/           # 图片文件
│   ├──抖动.txt         # 图片列表和分数
│   └── ...
├── CSIQ/
├── TID2013/
├── LIVE_Challenge/
├── KonIQ-10k/
└── CID2013/
```

数据集下载链接：
- [LIVE](https://live.ece.utexas.edu/research/Quality/)
- [CSIQ](https://cse.ust.ca/~touvat/dataset/csiq-download/)
- [TID2013](https://www.ponomarenko.info/tid2013.htm)
- [KonIQ-10k](https://database.mmsp-kn.de/koniq-10k-database.html)
