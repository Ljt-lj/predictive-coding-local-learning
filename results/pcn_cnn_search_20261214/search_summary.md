# PCN-CNN hyperparameter search summary

- T_infer: `50`
- epochs / trial: `8`
- grid: `lr_learn=[0.001, 0.003, 0.005]`, `T_learn=[16, 32, 64]`
- CNN warmup best test: `0.9862`

| rank | lr_learn | T_learn | best_test_acc | best_epoch | run_id |
|------|----------|---------|---------------|------------|--------|
| 1 | 0.001 | 16 | 0.972 | 1 | `pcn_cnn_lr0p001_tl16_t50_20261214_110823` |
| 2 | 0.001 | 32 | 0.9713 | 1 | `pcn_cnn_lr0p001_tl32_t50_20261214_111103` |
| 3 | 0.003 | 16 | 0.9692 | 1 | `pcn_cnn_lr0p003_tl16_t50_20261214_111715` |
| 4 | 0.001 | 64 | 0.9688 | 1 | `pcn_cnn_lr0p001_tl64_t50_20261214_111357` |
| 5 | 0.003 | 32 | 0.9685 | 1 | `pcn_cnn_lr0p003_tl32_t50_20261214_111956` |
| 6 | 0.005 | 16 | 0.9674 | 3 | `pcn_cnn_lr0p005_tl16_t50_20261214_112653` |
| 7 | 0.005 | 32 | 0.9664 | 6 | `pcn_cnn_lr0p005_tl32_t50_20261214_113051` |
| 8 | 0.003 | 64 | 0.9632 | 2 | `pcn_cnn_lr0p003_tl64_t50_20261214_112248` |
| 9 | 0.005 | 64 | 0.9608 | 1 | `pcn_cnn_lr0p005_tl64_t50_20261214_113638` |

## Best trial

- lr_learn = **0.001**
- T_learn = **16**
- best_test_acc = **0.972**

Longer retrain example:

```bash
python scripts/run_pcn_cnn.py --config configs/cloud_pcn_cnn.yaml --device cuda --lr-learn 0.001 --T-learn 16 --epochs 16
```
