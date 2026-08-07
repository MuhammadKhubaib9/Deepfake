# DeepShield NB02 — Train ALL Models Sequentially on Kaggle P100
# This notebook trains every enabled model in config.yaml model_registry.
# Run once, download all .pt files afterward.

import os
import sys
import torch
import json
from pathlib import Path

# ─────────────────────────────────────────
# KAGGLE PATHS
# ─────────────────────────────────────────
NPZ_DIR = "/kaggle/input/deepshield-npz/npz/"
CKPT_DIR = Path("/kaggle/working/checkpoints")
CKPT_DIR.mkdir(exist_ok=True)
LOG_DIR = Path("/kaggle/working/logs")
LOG_DIR.mkdir(exist_ok=True)

sys.path.append("/kaggle/working")

# ─────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────
from src.config import config, get_device
from src.models import build_model, save_model_meta
from src.data import get_dataloader
from src.training import DeepShieldTrainer

# ─────────────────────────────────────────
# VERIFY GPU
# ─────────────────────────────────────────
print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ─────────────────────────────────────────
# DISCOVER MODELS TO TRAIN
# ─────────────────────────────────────────
model_registry = config.get("model_registry", {})
models_to_train = [
    (mid, mcfg) for mid, mcfg in model_registry.items()
    if mcfg.get("enabled", True)
]

print(f"\nModels to train: {len(models_to_train)}")
for mid, mcfg in models_to_train:
    print(f"  - {mid}: {mcfg['name']} ({mcfg['backbone']})")

# ─────────────────────────────────────────
# SHARED DATA LOADERS
# ─────────────────────────────────────────
print(f"\nLoading data from: {NPZ_DIR}")
if not os.path.exists(NPZ_DIR):
    raise FileNotFoundError(f"Upload NPZ dataset as 'deepshield-npz'")

train_loader = get_dataloader(
    NPZ_DIR, split="train",
    batch_size=config.get("training.batch_size", 16),
    num_workers=config.get("training.num_workers", 2),
    use_temporal=False, pin_memory=True
)
val_loader = get_dataloader(
    NPZ_DIR, split="val",
    batch_size=config.get("training.batch_size", 16) * 2,
    num_workers=config.get("training.num_workers", 2),
    use_temporal=False, pin_memory=True
)

# ─────────────────────────────────────────
# TRAIN EACH MODEL
# ─────────────────────────────────────────
DEVICE = get_device()
results = {}

train_cfg = {
    "lr": config.get("training.lr", 1e-4),
    "lr_backbone": config.get("training.lr_backbone", 1e-5),
    "weight_decay": config.get("training.weight_decay", 1e-4),
    "epochs": config.get("training.epochs", 15),
    "steps_per_epoch": len(train_loader),
    "accum_steps": config.get("training.accum_steps", 2),
    "mixed_precision": config.get("training.mixed_precision", True),
    "warmup_epochs": config.get("training.warmup_epochs", 2),
    "early_stopping": config.get("training.early_stopping", {"enabled": True, "patience": 5})
}

for model_id, model_cfg in models_to_train:
    print(f"\n{'='*60}")
    print(f"Training: {model_cfg['name']} ({model_id})")
    print(f"{'='*60}")
    
    # Clear cache between models
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Build model
    model = build_model(
        model_cfg["backbone"],
        use_temporal=False,
        backbone_dim=model_cfg["backbone_dim"],
        drop_rate=model_cfg.get("drop_rate", 0.3)
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total_params:,}")
    
    # Train
    trainer = DeepShieldTrainer(
        model, train_cfg, device=DEVICE,
        checkpoint_dir=str(CKPT_DIR), log_dir=str(LOG_DIR)
    )
    
    history = trainer.fit(
        train_loader, val_loader,
        epochs=train_cfg["epochs"],
        use_temporal=False, model_name=model_id
    )
    
    # Save with metadata
    ckpt_path = CKPT_DIR / f"{model_id}_best.pt"
    save_model_meta(
        ckpt_path=str(ckpt_path),
        model_id=model_id,
        backbone=model_cfg["backbone"],
        backbone_dim=model_cfg["backbone_dim"],
        name=model_cfg["name"],
        description=model_cfg.get("description", ""),
        use_temporal=False,
        trained_on="kaggle_p100",
        epochs_trained=trainer.epoch + 1
    )
    
    results[model_id] = {
        "name": model_cfg["name"],
        "best_auc": trainer.best_auc,
        "epochs_trained": trainer.epoch + 1,
        "parameters": total_params,
        "file": str(ckpt_path),
        "file_size_mb": ckpt_path.stat().st_size / 1e6
    }
    
    print(f"\nSaved: {ckpt_path} ({results[model_id]['file_size_mb']:.1f} MB)")
    print(f"Best AUC: {trainer.best_auc:.4f}")

# ─────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────
print(f"\n{'='*60}")
print("ALL MODELS TRAINED")
print(f"{'='*60}")

for model_id, res in results.items():
    print(f"{model_id:15s} | AUC: {res['best_auc']:.4f} | {res['file_size_mb']:.1f} MB")

# Save summary
summary_path = CKPT_DIR / "training_summary.json"
with open(summary_path, "w") as f:
    json.dump(results, f, indent=2)

print(f"\nSummary saved: {summary_path}")
print("\n>>> Download ALL files from /kaggle/working/checkpoints/")
print(">>> Place them in your local DeepShield/checkpoints/ folder")
