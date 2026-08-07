# DeepShield v2.0 — Kaggle Training Time Estimates

## Your Hardware Comparison

| Spec | Your Local (GTX 980M) | Kaggle P100 | Speedup |
|------|----------------------|-------------|---------|
| VRAM | 8 GB | 16 GB | 2x |
| Batch Size | 8 | 16 | 2x |
| Accum Steps | 4 | 2 | - |
| Effective Batch | 32 | 32 | Same |
| CUDA Cores | ~1536 | ~3584 | ~2.3x |
| Memory Bandwidth | ~192 GB/s | ~732 GB/s | ~3.8x |

**Expected speedup: 2-3x faster on P100 vs GTX 980M**

---

## Per-Model Training Time (Kaggle P100)

| Model | Backbone | Parameters | Epochs | Time per Epoch | Total Time |
|-------|----------|------------|--------|----------------|------------|
| **EfficientNet-B4** | efficientnet_b4 | ~19M | 15 | ~6-8 min | **~1.5 - 2.0 hours** |
| **Xception** | xception | ~23M | 15 | ~7-9 min | **~1.8 - 2.3 hours** |
| **ViT-B/16** | vit_base_patch16_224 | ~86M | 15 | ~9-12 min | **~2.3 - 3.0 hours** |
| **ConvNeXt-Base** | convnext_base | ~89M | 15 | ~8-10 min | **~2.0 - 2.5 hours** |

**Total for all 4 models: ~7.5 - 10 hours**

> Note: Early stopping may trigger before 15 epochs if val_AUC plateaus,
> potentially saving 1-2 hours per model.

---

## Kaggle GPU Quota (20 hours/week)

| Scenario | Time Needed | Within Quota? |
|----------|-------------|---------------|
| Train all 4 models (NB02) | ~8-10h | YES (1 session) |
| Train 2 models at a time | ~4-5h x 2 | YES (2 sessions) |
| Preprocessing (NB00) | ~3-5h | YES |
| Ensemble (NB03) | ~30 min | YES |
| **Everything in one week** | ~12-16h total | YES |

**Strategy:** Run NB02 (all models) in one long session, or split into 2 sessions if worried about timeouts.

---

## Time-Saving Tips

1. **Use NB02 (train all at once)** instead of NB01 x4 — saves setup overhead
2. **Enable early stopping** — already configured with patience=5
3. **Skip temporal model** for first run — single-frame models are faster
4. **Use mixed precision** — already enabled, saves ~40% VRAM and ~20% time
5. **Don't compute validation every epoch** — currently every epoch, but you could change to every 2 epochs

---

## What to Download After Training

From `/kaggle/working/checkpoints/`:

```
efficientnetb4_best.pt   (~90 MB)
xception_best.pt         (~85 MB)
vit_best.pt              (~350 MB)
convnext_best.pt         (~350 MB)
ensemble_config.pt       (~2 KB)
model_registry.json      (~1 KB)
```

**Total download: ~875 MB**

Place all `.pt` files in your local `DeepShield/checkpoints/` folder.
The API will auto-detect them on startup.
