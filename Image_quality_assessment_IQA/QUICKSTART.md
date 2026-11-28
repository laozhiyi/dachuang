# ============================================================
# 快速开始：从零跑起 ScreenHash-IQA 网页端
# ============================================================
# 适用对象：clone 本仓库后想直接运行网页（`python app.py`）的人
# 前提：已安装 Python 3.10+ 与 Anaconda / Miniconda
#
# ------------------------------------------------------------
# 第 1 步：创建环境并安装依赖
# ------------------------------------------------------------
#   conda create -n iqa python=3.10 -y
#   conda activate iqa
#
#   # 先单独装 PyTorch（走官方源，清华镜像没有这些版本）
#   pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 \
#       --index-url https://download.pytorch.org/whl/cu118
#   #   没有显卡就把上面的 cu118 改成 cpu
#
#   # 再装其余依赖
#   pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
#
# ------------------------------------------------------------
# 第 2 步：准备模型权重（仓库里不含大文件，必须另行获取）
# ------------------------------------------------------------
#   向项目维护者索取 iqa_weights.rar（约 195 MB），解压到
#   Image_quality_assessment_IQA/ 目录下。压缩包已保留目录结构：
#
#     Image_quality_assessment_IQA/
#     ├── app.py
#     ├── iqa_weights.rar
#     ├── models_contrastive/stage2_best.pth    (~106 MB, ScreenHash-IQA 主模型，必需)
#     └── pretrained/koniq_pretrained.pkl        (~105 MB, KonIQ 通用基线，可选)
#
#   只放 stage2_best.pth 网页端也能完整运行，基线仅用于多一个下拉选项。
#   详细的放置位置与解压命令见 pretrained/模型安装.txt
#
#   缺少 stage2_best.pth 时网页仍能启动，但只有 KonIQ 基线可用。
#
# ------------------------------------------------------------
# 第 3 步：启动网页
# ------------------------------------------------------------
#   python app.py
#
#   浏览器打开：
#     用户端   http://127.0.0.1:5000/
#     管理端   http://127.0.0.1:5000/admin
#
#   自检接口：http://127.0.0.1:5000/api/health
#   期望返回：{"success": true, "default_model": "stage2_best",
#              "default_model_kind": "screenhash", "device": "cuda"}
#
# ------------------------------------------------------------
# 常见问题
# ------------------------------------------------------------
# Q: 报错 No module named 'scipy' / 'flask'
# A: 依赖没装全，重新执行第 1 步的 pip install -r requirements.txt
#
# Q: 报错 torch==2.1.0 找不到版本
# A: torch 必须单独用官方源安装，见第 1 步
#
# Q: 页面能打开但提示「未找到可用模型权重」
# A: 模型文件没放对位置，见第 2 步
#
# Q: 上传图片报 500
# A: 看终端 traceback；多半是权重与代码版本不匹配，重新下载权重
#
# Q: 推理很慢
# A: 当前是 CPU 推理（约 1~2 秒/张）。有 CUDA 环境会自动走 GPU
# ============================================================
