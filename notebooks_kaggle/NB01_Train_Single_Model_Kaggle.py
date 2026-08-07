# DeepShield NB01 — Train Any Single Model on Kaggle P100
# Usage: Set MODEL_ID below, then run all cells.
# The trained checkpoint is saved to /kaggle/working/checkpoints/
# Download the .pt file after training completes.

import os
import sys
import torch
import numpy as np
from pathlib import Path

# ─────────────────────────────────────────
# CONFIG — Change only this line
# ─────────────────────────────────────────
MODEL_ID = "efficientnetb4"   # Options: efficientnetb4, xception, vit, convnext
# Or add your own in config.yaml model_registry

# ─────────────────────────────────────────
# KAGGLE PATHS
# ─────────────────────────────────────────
NPZ_DIR = "/kaggle/input/deepshield-npz/npz/"   # Upload your NPZ dataset as "deepshield-npz"
CKPT_DIR = Path("/kaggle/working/checkpoints")
CKPT_DIR.mkdir(exist_ok=True)
LOG_DIR = Path("/kaggle/working/logs")
LOG_DIR.mkdir(exist_ok=True)

# Add project src to path
sys.path.append("/kaggle/working")  # If you upload src/ as a dataset
# Or clone from GitHub:
# !git clone https://github.com/MuhammadKhubaib9/Deepfake.git /kaggle/working/deepshield
# sys.path.append("/kaggle/working/deepshield")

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
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Device: {get_device()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# ─────────────────────────────────────────
# LOAD MODEL CONFIG FROM REGISTRY
# ─────────────────────────────────────────
model_registry = config.get("model_registry", {})
if MODEL_ID not in model_registry:
    raise ValueError(f"MODEL_ID '{MODEL_ID}' not in config.yaml model_registry. "
                     f"Available: {list(model_registry.keys())}")

model_cfg = model_registry[MODEL_ID]
print(f"\nTraining model: {model_cfg['name']}")
print(f"Backbone: {model_cfg['backbone']}")
print(f"Backbone dim: {model_cfg['backbone_dim']}")

# ─────────────────────────────────────────
# BUILD MODEL
# ─────────────────────────────────────────
model = build_model(
    model_cfg["backbone"],
    use_temporal=False,  # Set True if you want temporal model
    backbone_dim=model_cfg["backbone_dim"],
    drop_rate=model_cfg.get("drop_rate", 0.3)
)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nTotal parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")

# ─────────────────────────────────────────
# TRAINING CONFIG (Kaggle P100 optimized)
# ─────────────────────────────────────────
# P100 has 16GB VRAM — we can use larger batch size than local GTX 980M
train_cfg = {
    "lr": config.get("training.lr", 1e-4),
    "lr_backbone": config.get("training.lr_backbone", 1e-5),
    "lr_temporal": config.get("training.lr_temporal", 1e-4),
    "weight_decay": config.get("training.weight_decay", 1e-4),
    "epochs": config.get("training.epochs", 15),
    "steps_per_epoch": 200,  # Estimate — will auto-adjust
    "accum_steps": config.get("training.accum_steps", 2),  # P100: 2 (effective batch 32)
    "mixed_precision": config.get("training.mixed_precision", True),
    "warmup_epochs": config.get("training.warmup_epochs", 2),
    "early_stopping": config.get("training.early_stopping", {"enabled": True, "patience": 5})
}

print(f"\nTraining config:")
print(f"  Batch size: {config.get('training.batch_size', 16)}")
print(f"  Accum steps: {train_cfg['accum_steps']}")
print(f"  Effective batch: {config.get('training.batch_size', 16) * train_cfg['accum_steps']}")
print(f"  Epochs: {train_cfg['epochs']}")
print(f"  LR (head): {train_cfg['lr']}")
print(f"  LR (backbone): {train_cfg['lr_backbone']}")
print(f"  Mixed precision: {train_cfg['mixed_precision']}")

# ─────────────────────────────────────────
# DATA LOADERS
# ─────────────────────────────────────────
print(f"\nLoading data from: {NPZ_DIR}")

if not os.path.exists(NPZ_DIR):
    raise FileNotFoundError(
        f"NPZ directory not found: {NPZ_DIR}\n"
        f"Please upload your NPZ shards as a Kaggle Dataset named 'deepshield-npz'"
    )

train_loader = get_dataloader(
    NPZ_DIR, 
    split="train", 
    batch_size=config.get("training.batch_size", 16),
    num_workers=config.get("training.num_workers", 2),
    use_temporal=False,
    pin_memory=config.get("training.pin_memory", True)
)

val_loader = get_dataloader(
    NPZ_DIR, 
    split="val", 
    batch_size=config.get("training.batch_size", 16) * 2,  # Larger val batch
    num_workers=config.get("training.num_workers", 2),
    use_temporal=False,
    pin_memory=config.get("training.pin_memory", True)
)

print(f"Train batches: {len(train_loader)}")
print(f"Val batches: {len(val_loader)}")

# ─────────────────────────────────────────
# TRAIN
# ─────────────────────────────────────────
DEVICE = get_device()

trainer = DeepShieldTrainer(
    model, 
    train_cfg, 
    device=DEVICE,
    checkpoint_dir=str(CKPT_DIR), 
    log_dir=str(LOG_DIR)
)

history = trainer.fit(
    train_loader, 
    val_loader, 
    epochs=train_cfg["epochs"],
    use_temporal=False, 
    model_name=MODEL_ID
)

print(f"\n{'='*50}")
print(f"Training complete!")
print(f"Best val AUC: {trainer.best_auc:.4f}")
print(f"{'='*50}")

# ─────────────────────────────────────────
# SAVE WITH METADATA (for auto-discovery)
# ─────────────────────────────────────────
ckpt_path = CKPT_DIR / f"{MODEL_ID}_best.pt"

save_model_meta(
    ckpt_path=str(ckpt_path),
    model_id=MODEL_ID,
    backbone=model_cfg["backbone"],
    backbone_dim=model_cfg["backbone_dim"],
    name=model_cfg["name"],
    description=model_cfg.get("description", ""),
    use_temporal=False,
    trained_on="kaggle_p100",
    epochs_trained=trainer.epoch + 1
)

print(f"\nCheckpoint with metadata saved: {ckpt_path}")
print(f"File size: {ckpt_path.stat().st_size / 1e6:.1f} MB")

# ─────────────────────────────────────────
# ALSO SAVE AS .pt FOR EASY DOWNLOAD
# ─────────────────────────────────────────
# Kaggle allows downloading /kaggle/working/ files
print("\n>>> Download this file from the Kaggle output:")
print(f">>>   {ckpt_path.name}")
print(">>> Then place it in your local DeepShield/checkpoints/ folder")

# Save training history as JSON for reference
import json
history_path = CKPT_DIR / f"{MODEL_ID}_history.json"
with open(history_path, "w") as f:
    json.dump(history, f, indent=2)
print(f"History saved: {history_path}")
