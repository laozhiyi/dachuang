# 屏幕图像哈希质量评价系统（ScreenHash-IQA）

## 项目简介

本项目是基于深度学习的屏幕图像哈希质量评价系统，包含前端界面与后端推理服务。通过接入深度学习模型，实现对屏幕内容图像的哈希生成与质量评估，为用户提供便捷、高效的图像质量分析服务。

**前端技术栈**：Vue 3 + Vite + Element Plus + Tailwind CSS + Axios
**后端技术栈**：Python + Flask + PyTorch + OpenCV

---

## 快速开始（网页端）

```bash
# 1. 环境
conda create -n iqa python=3.10 -y && conda activate iqa
pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 \
    --index-url https://download.pytorch.org/whl/cu118      # 无显卡改用 cu118 -> cpu
pip install -r Image_quality_assessment_IQA/requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 2. 模型权重（仓库不含大文件，需另行下载，见下方「模型权重放置说明」）

# 3. 启动
cd Image_quality_assessment_IQA
python app.py
```

浏览器打开 <http://127.0.0.1:5000/>（用户端） 或 <http://127.0.0.1:5000/admin>（管理端）。

完整说明与故障排查见 [`Image_quality_assessment_IQA/QUICKSTART.md`](Image_quality_assessment_IQA/QUICKSTART.md)。

---

## 模型权重放置说明

GitHub 单文件上限 100 MB，而权重约 105 MB/个，因此**仓库不包含权重文件**。请拿到 `iqa_weights.rar`（约 195 MB，内含两个模型）后解压放到正确位置。

### 压缩包内容

| 文件 | 大小 | 用途 | 是否必需 |
|---|---:|---|---|
| `models_contrastive/stage2_best.pth` | 106 MB | ScreenHash-IQA 主模型，输出质量分数 + 64 位质量感知哈希（网页端默认使用） | **必需** |
| `pretrained/koniq_pretrained.pkl` | 105 MB | KonIQ 通用 IQA 基线，用于对比实验（其哈希为传统 pHash，非质量感知哈希） | 可选 |

**只放主模型 `stage2_best.pth` 网页端就能完整运行** —— 质量评分、64 位哈希、批量评估、哈希对比全部正常，只是模型下拉框里少了 KonIQ 基线这一项。网页端代码会自动扫描 `models_contrastive/` 和 `pretrained/` 两个目录，无需手动指定用哪个模型。

压缩包已保留目录结构，解压后无需手动移动文件。

### 怎么拿到压缩包

- **方式一（推荐）**：直接向项目维护者索取 `iqa_weights.rar`（微信文件传输、U 盘、课程群文件等均可，无需网盘中转）
- **方式二**：若手头已有原始权重文件，可自行打包：

  ```bash
  # Windows
  & "C:\Program Files\WinRAR\Rar.exe" a -m1 -ibck iqa_weights.rar ^
      "models_contrastive\stage2_best.pth" "pretrained\koniq_pretrained.pkl"

  # Linux / macOS
  zip -r iqa_weights.zip \
      models_contrastive/stage2_best.pth pretrained/koniq_pretrained.pkl
  ```

  注意不要加 `-ep1` 之类的「不保存目录」选项，否则解压后文件平铺在根目录，程序就找不到权重了。

### 放置位置

把 `iqa_weights.rar` 解压到 `Image_quality_assessment_IQA/` 目录下，也就是与 `app.py` 同级的位置。

**正确：**

```
IQA/
└── Image_quality_assessment_IQA/
    ├── app.py
    ├── models.py
    ├── requirements.txt
    ├── iqa_weights.rar              <- 压缩包放在这里
    ├── models_contrastive/
    │   └── stage2_best.pth          <- 解压出来的主模型
    └── pretrained/
        └── koniq_pretrained.pkl      <- 解压出来的基线模型
```

**错误：**

```
IQA/
├── stage2_best.pth                  <- 位置错了，程序找不到
└── koniq_pretrained.pkl
```

### 解压命令

Windows（WinRAR / 7-Zip）：在 `Image_quality_assessment_IQA/` 目录下右键 `iqa_weights.rar`，选择「解压到当前文件夹」，确认 `models_contrastive/` 与 `pretrained/` 两个文件夹出现在同级。

Windows（PowerShell）：

```powershell
cd "路径\IQA\Image_quality_assessment_IQA"
& "C:\Program Files\WinRAR\UnRAR.exe" x iqa_weights.rar
```

Linux / macOS：

```bash
cd 路径/IQA/Image_quality_assessment_IQA
unrar x iqa_weights.rar        # 需要 unrar
# 或
7z x iqa_weights.rar           # 需要 p7zip
apt-get install -y unrar || apt-get install -y p7zip-full   # 没有时先装
```

### 验证是否放对

```bash
cd Image_quality_assessment_IQA
python -c "import os; print('主模型:', os.path.exists('models_contrastive/stage2_best.pth')); \
            print('基线  :', os.path.exists('pretrained/koniq_pretrained.pkl'))"
```

两行都应输出 `True`。启动后访问 <http://127.0.0.1:5000/api/health>，期望看到 `default_model: stage2_best`、`default_model_kind: screenhash`。若显示 `legacy`，说明主模型没放对位置。

> 压缩包体积与两个原始文件基本相同 —— `.pth` / `.pkl` 本身已是压缩格式，再压缩几乎无收益。
> 缺少 `stage2_best.pth` 时网页仍可启动，但只有 KonIQ 基线可用。
> 另有一个 `pretrained/livec_model.pkl`（LIVE 数据集权重），仅被 `IQA_single_image.py` 与 `IQA_folder.py` 两个旧命令行脚本引用，不参与网页端运行，故未收录进压缩包。

---

### 当前实测性能

| 指标 | ScreenHash-IQA | KonIQ 基线 |
|---|---:|---:|
| 测试集 SRCC | **0.3939** | 0.1420 |
| 测试集 PLCC | **0.4045** | 0.1664 |

> 标签为从失真文件名推导的伪 MOS，非真实主观分数。

---

## 核心功能

### 1. 图像上传与预览
- 支持拖拽上传图像文件（JPG、PNG、BMP）
- 实时预览上传的图像
- 支持多图像批量上传
- 图像基本信息展示（分辨率、文件大小）

### 2. 哈希生成与分析
- 感知哈希（pHash）：基于DCT变换的哈希算法
- 差异哈希（dHash）：基于像素差异的哈希算法
- 平均哈希（aHash）：基于均值比较的哈希算法
- 深度哈希（Deep Hash）：基于卷积神经网络的哈希特征
- 哈希相似度对比（汉明距离计算）
- 哈希指纹可视化展示

### 3. 质量评分展示（对接真实 IQA 模型）
- 基于超网络架构的自适应图像质量评估
- 图像质量分数预测（0-100分）
- 质量等级划分（优/良/中/差）
- 质量分布直方图展示
- 多图像质量对比柱状图

### 4. 模型管理
- 本地模型权重选择与加载
- 模型初始化状态监控
- 多模型切换支持

### 5. 批量处理
- 批量图像导入
- 批量哈希生成
- 批量质量评估（对接后端 API）
- 评估结果导出（CSV/JSON格式）

---

## 系统架构

```
┌─────────────────────────────────────────────────┐
│                   前端 (Vue 3)                   │
│   http://localhost:3000                          │
│   ┌──────────────────┐  ┌──────────────────┐   │
│   │  哈希分析模块      │  │  质量评估模块      │   │
│   │  HashAnalysis    │  │  QualityEval     │   │
│   └────────┬─────────┘  └────────┬─────────┘   │
│            │                    │              │
│            └────────┬───────────┘              │
│                     │ /api                    │
└─────────────────────┼──────────────────────────┘
                      │ HTTP (代理)
                      ▼
┌─────────────────────────────────────────────────┐
│              后端 (FastAPI)                     │
│   http://localhost:5000                          │
│   ┌──────────────────┐                          │
│   │  /api/predict    │ ← 上传图像，获取质量分数    │
│   │  /api/predict/batch │ ← 批量评估             │
│   │  /api/info       │ ← 服务状态                │
│   └────────┬─────────┘                          │
│            │                                    │
│   ┌────────▼─────────┐                          │
│   │  IQAPredictor    │ ← PyTorch 模型推理       │
│   │  (超网络架构)     │                          │
│   └──────────────────┘                          │
└─────────────────────────────────────────────────┘
```

---

## 项目结构

```
demo/
├── README.md                        # 本文件
│
├── Image_quality_assessment_IQA/   # IQA 后端服务
│   ├── app.py                      # FastAPI 主入口
│   ├── iqa_predictor.py             # 预测器封装模块
│   ├── models.py                    # 神经网络模型定义
│   ├── main_UI.py                   # PyQt5 GUI 入口
│   ├── IQA_single_image.py          # 单图预测脚本
│   ├── IQA_folder.py                # 批量文件夹预测脚本
│   ├── data_loader.py               # 数据加载模块
│   ├── folders.py                   # 数据集封装
│   ├── requirements.txt             # Python 依赖
│   ├── pretrained/                  # 预训练模型权重
│   │   ├── livec_model.pkl
│   │   └── koniq_pretrained.pkl
│   └── selfdata/                    # 测试图像目录
│
└── front-end-template/             # 前端项目
    ├── index.html
    ├── package.json
    ├── vite.config.js               # 包含 /api 代理配置
    │
    └── src/
        ├── App.vue
        ├── main.js
        │
        ├── api/                     # API 接口层
        │   ├── index.js             # Axios 配置
        │   ├── mock.js              # Mock 接口
        │   └── iqaApi.js            # IQA 后端 API 调用
        │
        ├── components/              # 公共组件
        │   ├── ImageUploader.vue    # 图像上传组件
        │   ├── ImagePreview.vue     # 图像预览组件
        │   ├── HashDisplay.vue      # 哈希显示组件
        │   ├── HashVisualization.vue # 哈希可视化组件
        │   ├── QualityScore.vue     # 质量分数环形图
        │   ├── ResultChart.vue      # 结果图表组件
        │   ├── ModelSelector.vue    # 模型选择器
        │   ├── HomeHeader.vue       # 顶部导航
        │   └── HomeFooter.vue       # 底部页脚
        │
        ├── stores/                  # Pinia 状态管理
        │   ├── auth.js             # 认证状态
        │   ├── image.js            # 图像状态
        │   ├── model.js            # 模型状态
        │   └── yuanqi.js           # 腾讯元器配置
        │
        ├── utils/                   # 工具函数
        │   ├── hashUtils.js        # 哈希计算
        │   ├── imageUtils.js       # 图像处理
        │   └── formatUtils.js       # 格式化工具
        │
        └── views/                   # 页面视图
            ├── HomeView.vue         # 首页布局
            ├── LoginView.vue        # 登录页
            ├── screen/
            │   ├── ChatView.vue         # 智能对话
            │   ├── HashAnalysisView.vue # 哈希分析
            │   ├── QualityEvalView.vue  # 质量评估（对接后端）
            │   ├── BatchProcessView.vue # 批量处理
            │   └── ResultsView.vue      # 结果查看
            └── home/
                ├── Dashboard.vue    # 仪表盘
                └── HomeContent.vue  # 首页内容
```

---

## 快速开始

### 前置环境

| 依赖 | 版本要求 |
|------|---------|
| Node.js | 17.0 及以上 |
| Python | 3.8 及以上 |
| pip | 最新版 |

---

### 1. 启动后端服务（IQA 推理服务）

```bash
# 进入后端目录
cd demo/Image_quality_assessment_IQA

# 安装 Python 依赖
pip install -r requirements.txt

# 启动 FastAPI 服务（默认端口 5000）
python app.py
```

服务启动后访问：
- API 文档：http://localhost:5000/docs
- 健康检查：http://localhost:5000/

---

### 2. 启动前端

```bash
# 进入前端目录
cd demo/front-end-template

# 安装依赖
npm install

# 启动开发服务器
npm run dev
```

前端启动后访问 **http://localhost:3000**，使用测试账号登录后进入"质量评估"页面。

---

### 3. 测试账号

| 用户名 | 密码 |
|--------|------|
| test | 123456 |

---

## IQA 后端 API

### 接口列表

| 接口 | 方法 | 说明 |
|------|------|------|
| `GET /` | GET | 服务健康检查 |
| `GET /api/info` | GET | 获取服务端信息（设备、模型等） |
| `GET /api/models` | GET | 获取可用模型列表 |
| `POST /api/predict` | POST | 上传单张图像进行质量评估 |
| `POST /api/predict/batch` | POST | 批量上传图像进行评估（最多10张） |

### 预测接口示例

**请求**：
```bash
curl -X POST "http://localhost:5000/api/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@/path/to/image.jpg"
```

**响应**：
```json
{
  "success": true,
  "filename": "image.jpg",
  "score": 78.32,
  "time": 1.234,
  "device": "cuda:0"
}
```

---

## 功能模块说明

### 质量评估模块（QualityEvalView.vue）

图像质量评估页面，接入真实 IQA 后端模型：

- **图像预览区**：展示待评估的图像
- **质量评分区**：
  - 质量分数展示（0-100分，基于超网络推理）
  - 质量等级指示（优/良/中/差）
  - 分数置信度展示
- **详细分析区**：
  - 纹理清晰度评分
  - 色彩保真度评分
  - 对比度评分
  - 噪声水平评分
- **结果对比**：
  - 多图像质量对比柱状图
  - 质量分数分布直方图

### 哈希分析模块（HashAnalysisView.vue）

- 多种哈希算法支持（pHash/dHash/aHash）
- 哈希指纹十六进制字符串展示
- 哈希相似度热力图可视化
- 汉明距离计算

### 批量处理模块（BatchProcessView.vue）

- 批量导入图像列表
- 批量质量评估（通过后端 API）
- 进度实时监控
- 结果批量导出（CSV/JSON）

---

## 哈希算法说明

### 感知哈希（pHash）
基于离散余弦变换（DCT）的哈希算法，对图像进行缩放、DCT变换、提取低频系数，生成64位哈希指纹。对图像缩放、压缩具有较好的鲁棒性。

### 差异哈希（dHash）
基于相邻像素差异的哈希算法。将图像缩放到特定尺寸，比较相邻像素的亮度差异，生成二进制哈希字符串。计算速度快，适用于快速相似度检测。

### 平均哈希（aHash）
基于像素均值比较的哈希算法。将图像缩放到固定尺寸，计算所有像素的平均值，生成与平均值的比较结果。算法简单，但鲁棒性相对较弱。

---

## IQA 模型说明

本系统使用基于**超网络（HyperNet）**的自适应图像质量评估架构：

- **超网络（SelfAdapt_Net）**：以输入图像为条件，动态生成目标质量评价网络的权重参数，实现"一图一网络"
- **目标网络（TargetNet）**：基于超网络生成的权重，执行质量分数预测
- **特征提取**：采用 ResNet-50 骨干网络提取图像深度特征
- **RGB+HSV 融合**：融合 RGB 空间和 HSV 空间的特征，提升对色彩和饱和度变化的感知能力

质量评分范围为 0~100，分数越高表示图像质量越好。

---

## 质量评分标准

| 分数范围 | 质量等级 | 说明 |
|----------|----------|------|
| 80-100 | 优 | 图像质量极佳，几乎无失真 |
| 60-79 | 良 | 图像质量良好，轻微失真 |
| 40-59 | 中 | 图像质量一般，明显失真 |
| 0-39 | 差 | 图像质量较差，严重失真 |

---

## 重要提示

1. **后端必须启动**：质量评估功能需要先启动 IQA 后端服务（`python app.py`），否则前端将提示服务未启动
2. **GPU 加速**：后端支持 CUDA 加速（推荐），无 GPU 时自动使用 CPU 运行
3. **模型权重**：确保 `pretrained/livec_model.pkl` 存在，后端启动时会自动加载
4. **图像格式**：支持 JPG、PNG、BMP 格式，建议单张图像不超过 10MB
5. **浏览器兼容性**：建议使用 Chrome 90+、Firefox 88+、Edge 90+ 浏览器访问

---

**最后更新于**：2026年10月18日 星期日

---

# 基于对比学习的屏幕图像质量评价系统设计与实现

> 本节作为新增章节，承接上文基本 IQA 系统的 README 内容，描述如何在该工程上进一步引入**对比学习（Contrastive Learning）**机制，提升屏幕内容图像在 **数据稀缺 + 失真类型多 + 主观 MOS 缺失** 场景下的质量评估性能。

---

## 1. 总体目标

在已有 `demo/Image_quality_assessment_IQA/` 工程基础上，新增一条 **"对比学习 + 监督微调"** 训练链路，并最终在 `iqa_predictor.py` / `app.py` 中对外暴露同一组推理接口。

| 目标 | 描述 |
|------|------|
| ① 自监督预训练 | 利用无标签的 `image_attack/` 失真图，训练对 JPEG/模糊/裁剪/亮度等失真鲁棒的表征 |
| ② 监督对比微调 | 在伪 MOS（由 `screen_dataset.py::soft_mos_from_filename` 生成）上微调回归头 |
| ③ 排序一致性 | 引入排序损失，让模型对失真强度的预测与人类直觉一致 |
| ④ 评估与替换 | 用 SRCC/PLCC 评估，达到阈值后把权重替换 `pretrained/` 中的模型 |

---

## 2. 关键新增文件

| 文件 | 行数级 | 作用 |
|------|--------|------|
| `screen_dataset.py` | 400+ | `TripletDataset` / `SupConDataset` / `SimCLR2Dataset`，含伪 MOS |
| `contrastive_models.py` | 380+ | `ContrastiveSelfAdaptNet`（超网络 + 对比表征） |
| `contrastive_losses.py` | 200+ | `InfoNCE` / `SupCon` / `Triplet` / `Combined` / `Ranking` |
| `train_contrastive.py` | 660+ | 两阶段训练、TensorBoard、SRCC/PLCC 评估 |

这 4 个文件**已实现并通过单元测试**（在 `myenv` 下可正常 import 并跑通 dummy batch）。

---

## 3. 实施步骤

### Step 1：环境与依赖

```powershell
# 激活已有 conda 环境（已验证可用 myenv）
conda activate myenv

# 关键依赖（若未安装）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install numpy scipy pillow scikit-learn tensorboard tqdm
```

环境就绪检查（已通过）：

```powershell
python -c "import torch, torchvision, ultralytics; print('CUDA:', torch.cuda.is_available())"
```

### Step 2：准备数据

数据根目录：

```
demo/Image_quality_assessment_IQA/
└── data/
    └── MyScreenDataset/
        ├── image/            # 199 张原始屏幕图
        ├── image_attack/     # 6766 张失真图
        └── gnd.json          # 训练/测试划分
```

`screen_dataset.py` 会：
- 扫描 `image_attack/`，按文件名解析 **攻击类型 + 强度档位**（参考 `data/MyScreenDataset/攻击类型和参数.md`）
- 调用 `soft_mos_from_filename(path)` 自动生成 0~1 的伪 MOS
- 输出 `(anchor, positive, negative)` 或 `(x1, x2, label)` 供对比损失

### Step 3：单元冒烟测试（已完成）

```powershell
cd "c:\Users\Administrator\Desktop\dachuang\demo\Image_quality_assessment_IQA"
python -c "import screen_dataset, contrastive_models, contrastive_losses; print('all import OK')"
```

预期：`all import OK`，无报错（已通过）。

### Step 4：两阶段训练

**Stage 1 — SimCLR 自监督预训练**（无标签）

```powershell
python train_contrastive.py --stage 1 --epochs 50 --batch_size 64 ^
    --save_dir ./models_contrastive --log_dir ./logs_contrastive
```

- 损失：`InfoNCE`
- 输出：`models_contrastive/stage1_best.pth`（超网络 + 投影头）

**Stage 2 — 监督对比 + 回归 + 排序联合微调**

```powershell
python train_contrastive.py --stage 2 --epochs 30 --batch_size 32 ^
    --pretrained models_contrastive/stage1_best.pth ^
    --save_dir ./models_contrastive
```

- 损失：`SupCon + L1 + Ranking`（联合）
- 输出：`models_contrastive/stage2_best.pth`

**一键两阶段**

```powershell
python train_contrastive.py --stage all --epochs_s1 50 --epochs_s2 30 --batch_size 32
```

### Step 5：可视化与评估

```powershell
# TensorBoard
tensorboard --logdir logs_contrastive

# 评估 SRCC / PLCC
python train_contrastive.py --eval --model models_contrastive/stage2_best.pth
```

通过准则（参考值，可按论文调整）：
- **SRCC ≥ 0.85**（Spearman 排序一致性）
- **PLCC ≥ 0.88**（Pearson 线性一致性）

### Step 6：替换推理端权重

将 `models_contrastive/stage2_best.pth` 复制为：

```
demo/Image_quality_assessment_IQA/pretrained/contrastive_iqa.pkl
```

`iqa_predictor.py` 中加一行加载分支（若尚未接入）：

```python
if cfg["model_kind"] == "contrastive":
    from contrastive_models import ContrastiveSelfAdaptNet
    model = ContrastiveSelfAdaptNet(...)
    model.load_state_dict(torch.load("pretrained/contrastive_iqa.pkl"))
```

### Step 7：端到端冒烟（后端 + 前端）

```powershell
# 终端 1：启动后端
cd demo/Image_quality_assessment_IQA
python app.py        # http://localhost:5000

# 终端 2：启动前端
cd demo/front-end-template
npm install
npm run dev          # http://localhost:3000
```

进入「质量评估」页面 → 上传一张屏幕截图 → 验证返回 score 来自对比学习模型。

---

## 4. 指标与验收标准

| 维度 | 指标 | 目标 |
|------|------|------|
| 训练 | 损失收敛 | Stage1 InfoNCE < 1.0；Stage2 总损 < 0.3 |
| 评估 | SRCC | ≥ 0.85 |
| 评估 | PLCC | ≥ 0.88 |
| 推理 | 单图延迟 | CPU < 200ms；GPU < 30ms |
| 部署 | 权重大小 | ≤ 200MB |
| 论文 | 对比基线 | 比 SOTA 在 MyScreenDataset 上 SRCC 提升 ≥ 0.03 |

---

## 5. 论文 / 毕设对应章节

| 章节 | 内容 |
|------|------|
| 第三章「相关技术」 | 对比学习（SimCLR / MoCo / SupCon）、超网络 |
| 第四章「系统设计」 | 总体架构图、数据流图、模块划分 |
| 第五章「实现」 | 4 个新增文件、关键代码片段、训练曲线 |
| 第六章「实验与分析」 | SRCC/PLCC、消融实验（去掉排序/对比）、可视化 |
| 第七章「总结与展望」 | 后续可接 MAE 预训练、跨数据集迁移 |

---

## 6. 风险点与缓解

| 风险 | 影响 | 缓解 |
|------|------|------|
| 伪 MOS 与真实分布偏差 | Stage2 训练上限受限 | 后续接入 SCID 真实 MOS 微调最后一层 |
| 6766 张图 GPU 显存紧张 | 训练中断 | 用 `--batch_size 16` + 梯度累积 `--accum 4` |
| 失真类型不均衡 | 排序损失震荡 | `WeightedRandomSampler` 按失真类型均衡采样 |
| 超网络参数量大 | 推理慢 | 蒸馏：将 `SelfAdapt_Net` 蒸馏成静态 CNN |


---

## 2026-11-27：可复现实验与 ScreenHash 系统更新

详细说明见 [`Image_quality_assessment_IQA/README_UPDATE.md`](Image_quality_assessment_IQA/README_UPDATE.md)。

已加入 source-disjoint 数据划分、泄漏检查、Stage 2 optimizer/scheduler 修复、64-bit 哈希头、`/api/analyze`、`/api/hash/compare`、真实前端调用和 smoke 验证产物。正式训练命令、评估命令和 caveat 均记录在更新说明中。
