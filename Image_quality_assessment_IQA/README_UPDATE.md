
## 当前后端模型

- `koniq_pretrained`：旧版 HyperIQA/KonIQ 基线，状态 `available`。
- `screenhash_smoke`：本次生成的 64-bit 双头模型 smoke checkpoint，状态 `smoke`，可用于验证前端和接口，不应用于质量结论。

正式训练生成 `models_contrastive/stage2_best.pth` 后，后端会自动将其作为默认 ScreenHash 模型。
