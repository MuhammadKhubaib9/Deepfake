# NB05 — Ensemble Evaluation
import sys
sys.path.append("..")

import torch
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score

from src.config import get_device
from src.models import build_model
from src.data import get_dataloader

DEVICE = get_device()
NPZ_DIR = "../npz"
CKPT_DIR = Path("../checkpoints")

# Load all models
model_names = {
    "efficientnetb4": "efficientnet_b4",
    "xception": "xception",
    "vit": "vit_base_patch16_224",
    "convnext": "convnext_base"
}

models = {}
weights = {}

for name, backbone in model_names.items():
    ckpt_path = CKPT_DIR / f"{name}_best.pt"
    if not ckpt_path.exists():
        print(f"Missing: {ckpt_path}")
        continue
    
    model = build_model(backbone, use_temporal=False).to(DEVICE)
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    models[name] = model
    weights[name] = ckpt.get("auc", 0.5)
    print(f"Loaded {name}: AUC={weights[name]:.4f}")

# Normalize weights
total = sum(weights.values())
weights = {k: v/total for k, v in weights.items()}

# Evaluate
val_loader = get_dataloader(NPZ_DIR, "val", batch_size=16, num_workers=4)

all_labels = []
all_probs = []

with torch.no_grad():
    for batch in val_loader:
        img = batch["image"].to(DEVICE)
        dct = batch["dct"].to(DEVICE)
        lm = batch["landmark"].to(DEVICE)
        labels = batch["label"].numpy()
        
        # Weighted soft voting
        ensemble_prob = np.zeros(len(labels))
        for name, model in models.items():
            logits = model(img, dct, lm)
            prob = torch.sigmoid(logits).cpu().numpy()
            ensemble_prob += weights[name] * prob
        
        all_probs.extend(ensemble_prob)
        all_labels.extend(labels)

auc = roc_auc_score(all_labels, all_probs)
acc = ((np.array(all_probs) >= 0.5) == np.array(all_labels)).mean()
print(f"\nEnsemble AUC: {auc:.4f}")
print(f"Ensemble Acc: {acc:.4f}")

# Save ensemble config
torch.save({
    "weights": weights,
    "model_names": list(model_names.keys()),
    "ensemble_auc": auc
}, CKPT_DIR / "ensemble_config.pt")
print("Saved ensemble_config.pt")
