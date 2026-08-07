# DeepShield NB03 — Ensemble Evaluation on Kaggle
# Run after training all models. Evaluates ensemble and saves config.

import os
import sys
import torch
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

sys.path.append("/kaggle/working")

from src.config import get_device
from src.models import build_model, discover_checkpoints, generate_model_registry_json
from src.data import get_dataloader

# ─────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────
NPZ_DIR = "/kaggle/input/deepshield-npz/npz/"
CKPT_DIR = Path("/kaggle/working/checkpoints")

# ─────────────────────────────────────────
# DISCOVER MODELS
# ─────────────────────────────────────────
DEVICE = get_device()
print(f"Device: {DEVICE}")

models_info = discover_checkpoints(str(CKPT_DIR))
print(f"\nFound {len(models_info)} model(s):")
for m in models_info:
    print(f"  - {m['name']}: AUC={m['val_auc']:.4f}")

if len(models_info) == 0:
    raise RuntimeError(f"No checkpoints found in {CKPT_DIR}")

# ─────────────────────────────────────────
# LOAD MODELS
# ─────────────────────────────────────────
models = []
weights = {}

for info in models_info:
    print(f"\nLoading {info['model_id']}...")
    model = build_model(
        info["backbone"],
        use_temporal=info.get("use_temporal", False),
        backbone_dim=info["backbone_dim"]
    ).to(DEVICE)
    
    ckpt = torch.load(info["path"], map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    models.append(model)
    
    # Weight by val_auc
    weights[info["model_id"]] = info["val_auc"]
    print(f"  Loaded. AUC: {info['val_auc']:.4f}")

# Normalize weights
total_auc = sum(weights.values())
weights = {k: v/total_auc for k, v in weights.items()}
print(f"\nEnsemble weights:")
for k, v in weights.items():
    print(f"  {k}: {v:.4f}")

# ─────────────────────────────────────────
# EVALUATE
# ─────────────────────────────────────────
val_loader = get_dataloader(
    NPZ_DIR, split="val",
    batch_size=32, num_workers=2,
    use_temporal=False, pin_memory=True
)

all_labels = []
all_probs = []
all_model_probs = {m["model_id"]: [] for m in models_info}

with torch.no_grad():
    for batch in val_loader:
        img = batch["image"].to(DEVICE)
        dct = batch["dct"].to(DEVICE)
        lm = batch["landmark"].to(DEVICE)
        labels = batch["label"].numpy()
        
        ensemble_prob = np.zeros(len(labels))
        
        for i, (model, info) in enumerate(zip(models, models_info)):
            logits = model(img, dct, lm)
            prob = torch.sigmoid(logits).cpu().numpy()
            all_model_probs[info["model_id"]].extend(prob)
            ensemble_prob += weights[info["model_id"]] * prob
        
        all_probs.extend(ensemble_prob)
        all_labels.extend(labels)

all_probs = np.array(all_probs)
all_labels = np.array(all_labels)

# Metrics
auc = roc_auc_score(all_labels, all_probs)
acc = accuracy_score(all_labels, (all_probs >= 0.5).astype(int))
f1 = f1_score(all_labels, (all_probs >= 0.5).astype(int), zero_division=0)

print(f"\n{'='*50}")
print(f"ENSEMBLE RESULTS")
print(f"{'='*50}")
print(f"AUC:  {auc:.4f}")
print(f"Acc:  {acc:.4f}")
print(f"F1:   {f1:.4f}")

# Per-model metrics
print(f"\nPer-Model Performance:")
for model_id, probs in all_model_probs.items():
    probs = np.array(probs)
    m_auc = roc_auc_score(all_labels, probs)
    m_acc = accuracy_score(all_labels, (probs >= 0.5).astype(int))
    print(f"  {model_id:15s} | AUC: {m_auc:.4f} | Acc: {m_acc:.4f}")

# ─────────────────────────────────────────
# SAVE ENSEMBLE CONFIG
# ─────────────────────────────────────────
ensemble_config = {
    "weights": weights,
    "models": [{k: v for k, v in m.items() if k != "path"} for m in models_info],
    "ensemble_auc": auc,
    "ensemble_acc": acc,
    "ensemble_f1": f1,
    "n_models": len(models_info)
}

ensemble_path = CKPT_DIR / "ensemble_config.pt"
torch.save(ensemble_config, ensemble_path)
print(f"\nEnsemble config saved: {ensemble_path}")

# Also save as JSON for readability
ensemble_json = CKPT_DIR / "ensemble_config.json"
import json
with open(ensemble_json, "w") as f:
    json.dump(ensemble_config, f, indent=2)
print(f"Ensemble JSON saved: {ensemble_json}")

# Generate model registry
registry = generate_model_registry_json(str(CKPT_DIR), str(CKPT_DIR / "model_registry.json"))

print("\n>>> Download ALL files from /kaggle/working/checkpoints/")
print(">>> Place them in your local DeepShield/checkpoints/ folder")
print(">>> The system will auto-detect and use them!")
