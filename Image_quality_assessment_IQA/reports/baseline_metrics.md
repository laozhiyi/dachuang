# Baseline Metrics

- Baseline: `pretrained/koniq_pretrained.pkl`
- Status: **full**
- Test split: `data/splits/test.json`
- Images: 1050
- Num crops: 1

| Metric | Value |
|---|---:|
| SRCC | 0.1420 |
| PLCC | 0.1664 |
| MAE | 18.9139 |
| RMSE | 24.0936 |

## Notes

- Labels are pseudo-MOS derived from distortion filenames, not subjective MOS.
- This baseline is the legacy HyperIQA/KonIQ model, not a screen-content-specific model.
