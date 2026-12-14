# 魔搭（ModelScope）AMD / ROCm 实例运行指南

适用镜像示例：`ubuntu22.04-rocm7.2.3-py312-torch2.12.0-...`  
该环境是 **AMD GPU + ROCm**，不是 NVIDIA CUDA。PyTorch ROCm 版仍通过 `torch.cuda` / 设备名 `cuda` 访问显卡。

---

## 0. 启动实例

在魔搭控制台点击「启动」，等状态变为运行中，再打开终端。

---

## 1. 拉取仓库

```bash
git clone https://github.com/Ljt-lj/predictive-coding-local-learning.git
cd predictive-coding-local-learning
```

若仓库尚无已推送最新代码，也可上传/同步本地目录到实例后再 `cd` 进去。

---

## 2. 安装依赖（关键：不要重装 torch）

镜像已预装 ROCm 版 PyTorch。只装实验额外依赖：

```bash
python -c "import torch; print(torch.__version__, 'cuda?', torch.cuda.is_available(), 'hip=', getattr(torch.version,'hip',None))"
pip install -r requirements-platform.txt
```

**禁止**执行 `pip install torch` / `pip install -r requirements.txt`（会把 ROCm 轮子盖成 CPU/CUDA 轮子，显卡就废了）。

---

## 3. 确认显卡可见

```bash
python scripts/check_device.py
```

期望看到类似：

- `cuda_available=True`
- `backend=rocm/hip (...)`
- `matmul_ok=True`
- 最后一行 `OK`

若失败：检查是否误装了 CPU 版 torch；可重开实例或重装镜像环境。

---

## 4. 冒烟测试（建议先跑）

```bash
python scripts/smoke_test.py --device cuda
# 或：python scripts/smoke_test.py --device rocm
```

`--device rocm` / `gpu` / `hip` 在本项目里都会映射到 `cuda` 设备。

---

## 5. 完整实验（推荐）

一键：BP + PCN(T=20/50/100) + 出图：

```bash
python scripts/run_all.py --cloud --device cuda
```

`--cloud` 使用更大 `batch_size=512`、`num_workers=4` 的配置，更适合这台大显存实例。

可选缩短 epoch：

```bash
python scripts/run_all.py --cloud --device cuda --epochs 5
```

断点续跑（中断后接着训，已完成的组会跳过）：

```bash
python scripts/run_all.py --cloud --device cuda --resume
# 或单独：
python scripts/run_pcn.py --config configs/cloud_pcn_t50.yaml --device cuda --resume
tail -f runs/<run_id>/train.log
```

分步跑也可以：

```bash
python scripts/run_bp.py  --config configs/cloud_bp.yaml --device cuda
python scripts/run_pcn.py --config configs/cloud_pcn_t20.yaml --device cuda
python scripts/run_pcn.py --config configs/cloud_pcn_t50.yaml --device cuda
python scripts/run_pcn.py --config configs/cloud_pcn_t100.yaml --device cuda
python scripts/make_figures.py --runs-dir runs --out-dir figures
```

---

## 6. 结果在哪

| 路径 | 内容 |
|------|------|
| `runs/<run_id>/` | `metrics.json`、`history.csv`、`energy.csv`、`model.pt` |
| `figures/` | PPT 用四张图 |

下载回本地后放进 PPT 即可。

---

## 7. 小 CNN + lr / T_learn 搜索（进阶）

`pcn-torch` 本身是全连接 PCN。本仓库的 CNN 方案是：

1. 用小型 CNN（16→32 channels）做 BP warmup，学到可分特征  
2. 冻结 CNN，在特征上训练 PCN  
3. 对 `lr_learn × T_learn` 做 3×3 网格搜索（默认 9 组）

先拉最新代码并确认依赖：

```bash
cd predictive-coding-local-learning
git pull
pip install -r requirements-platform.txt
python scripts/check_device.py
```

**推荐：直接跑搜索（云端）：**

```bash
python scripts/run_pcn_cnn_search.py --config configs/cloud_pcn_cnn_search.yaml --device cuda
```

可选冒烟（子集 + 少 trial）：

```bash
python scripts/run_pcn_cnn_search.py --config configs/cloud_pcn_cnn_search.yaml --device cuda \
  --train-subset 4000 --test-subset 1000 --epochs 3 --max-trials 2
```

搜索结束后看：

- `runs/pcn_cnn_search_*/search_summary.md`
- `runs/pcn_cnn_search_*/search_results.csv`

用最优超参加长重训：

```bash
python scripts/run_pcn_cnn.py --config configs/cloud_pcn_cnn.yaml --device cuda \
  --lr-learn 0.003 --T-learn 32 --epochs 16
```

（把 `0.003` / `32` 换成 summary 里的 best。）

---

## 8. 更深纯 MLP-PCN（无 BP/CNN）

在 `[512,256,128]` 上对 `lr_learn × lr_infer` 做 2×2 搜索（默认 4 组）：

```bash
# CPU
nohup python scripts/run_pcn_deep_search.py --config configs/pcn_deep_search.yaml \
  > pcn_deep_search.log 2>&1 &
tail -f pcn_deep_search.log
```

冒烟：

```bash
python scripts/run_pcn_deep_search.py --config configs/pcn_deep_search.yaml \
  --train-subset 4000 --test-subset 1000 --epochs 2 --max-trials 1
```

完成后看 `runs/pcn_deep_search_*/search_summary.md`。已完成 trial 默认跳过（稳定目录名）。

---

## 常见问题

1. **`torch.cuda.is_available() == False`**  
   多半重装了错误的 torch。不要用 `requirements.txt` 装 torch。

2. **PCN 仍然偏慢**  
   正常：每个 batch 有推理迭代。可先 `--epochs 5`，或先只跑 `cloud_pcn_t50`。

3. **设备名为什么是 cuda？**  
   ROCm 版 PyTorch 的兼容层如此设计，不是装错成 NVIDIA 驱动。
