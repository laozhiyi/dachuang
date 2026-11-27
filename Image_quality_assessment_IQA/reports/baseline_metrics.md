# Baseline Metrics

- Baseline: `pretrained/koniq_pretrained.pkl`
- Status: **smoke_subset**
- Test split: `data/splits/test.json`
- Images: 40
- Num crops: 1

| Metric | Value |
|---|---:|
| SRCC | 0.0476 |
| PLCC | 0.0167 |
| MAE | 23.2265 |
| RMSE | 27.1699 |

## Notes

- Labels are pseudo-MOS derived from distortion filenames, not subjective MOS.
- This baseline is the legacy HyperIQA/KonIQ model, not a screen-content-specific model.
- This run is a subset/smoke result and must not be reported as final experiment results.
