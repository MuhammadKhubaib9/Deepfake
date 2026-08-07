"""FastAPI inference service for DeepShield — Auto-detects models from checkpoints.

Usage:
    1. Place any number of *_best.pt checkpoint files in checkpoints/
    2. Run: python api.py
    3. The system auto-discovers models and builds ensemble
    4. To add a model: drop a new .pt file in checkpoints/ and restart
    5. To remove a model: delete the .pt file and restart

Each checkpoint MUST contain 'model_meta' with backbone info.
If metadata is missing, the system attempts to infer from filename.
"""
import os
import sys
import torch
import numpy as np
import cv2
from pathlib import Path
from typing import List, Dict, Optional
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import warnings

# Add project root to path
_PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.append(str(_PROJECT_ROOT))

from src.config import get_device
from src.models import (
    build_model, 
    discover_checkpoints, 
    load_model_from_checkpoint,
    BACKBONE_REGISTRY
)

app = FastAPI(title="DeepShield Inference API v2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
DEVICE = get_device()
CKPT_DIR = Path(__file__).parent.parent / "checkpoints"

print(f"DeepShield Inference API")
print(f"Device: {DEVICE}")
print(f"Checkpoint dir: {CKPT_DIR}")

# ─────────────────────────────────────────
# AUTO-DISCOVER MODELS
# ─────────────────────────────────────────
_models = []
_models_info = []
_ensemble_weights = {}

def reload_models():
    """Scan checkpoints/ and load all available models."""
    global _models, _models_info, _ensemble_weights
    
    _models = []
    _models_info = []
    _ensemble_weights = {}
    
    if not CKPT_DIR.exists():
        print(f"WARNING: Checkpoint directory not found: {CKPT_DIR}")
        print("Create it and place .pt checkpoint files inside.")
        return
    
    # Discover checkpoints
    discovered = discover_checkpoints(str(CKPT_DIR))
    
    if len(discovered) == 0:
        print(f"WARNING: No checkpoints found in {CKPT_DIR}")
        print("Expected files: *_best.pt with model_meta in checkpoint")
        return
    
    print(f"\nDiscovered {len(discovered)} model(s):")
    
    for info in discovered:
        try:
            model, loaded_info = load_model_from_checkpoint(info["path"], DEVICE)
            _models.append(model)
            _models_info.append(loaded_info)
            print(f"  [OK] {loaded_info['name']} (AUC: {loaded_info['val_auc']:.4f})")
        except Exception as e:
            print(f"  [FAIL] {info.get('name', info['path'])}: {e}")
    
    if len(_models) == 0:
        print("ERROR: No models could be loaded!")
        return
    
    # Compute ensemble weights (proportional to val_auc)
    total_auc = sum(m["val_auc"] for m in _models_info)
    for info in _models_info:
        _ensemble_weights[info["model_id"]] = info["val_auc"] / total_auc if total_auc > 0 else 1.0 / len(_models_info)
    
    print(f"\nEnsemble ready with {len(_models)} model(s)")
    print(f"Weights: { {k: f'{v:.3f}' for k, v in _ensemble_weights.items()} }")

# Load on startup
reload_models()

# ─────────────────────────────────────────
# PREPROCESSING
# ─────────────────────────────────────────
def preprocess_image(image_bytes: bytes):
    """Preprocess uploaded image for inference."""
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image")
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    
    # Normalize
    norm = (img.astype(np.float32) / 255.0 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    norm = np.transpose(norm, (2, 0, 1))
    
    # TODO: Compute real DCT and landmarks in production
    # For now, use zeros (model was trained with these features)
    # In production, add proper face detection + DCT + landmark extraction here
    dct = np.zeros(64, dtype=np.float32)
    lm = np.zeros(19, dtype=np.float32)
    
    return (
        torch.from_numpy(norm).unsqueeze(0).float().to(DEVICE),
        torch.from_numpy(dct).unsqueeze(0).float().to(DEVICE),
        torch.from_numpy(lm).unsqueeze(0).float().to(DEVICE)
    )

# ─────────────────────────────────────────
# API MODELS
# ─────────────────────────────────────────
class ModelInfo(BaseModel):
    model_id: str
    name: str
    backbone: str
    val_auc: float
    weight: float
    description: str

class PredictionResponse(BaseModel):
    filename: str
    ensemble_score: float
    verdict: str
    confidence_pct: float
    per_model_scores: Dict[str, float]
    models_available: List[ModelInfo]

class HealthResponse(BaseModel):
    status: str
    device: str
    n_models: int
    models: List[ModelInfo]

# ─────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────
@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    """Run deepfake detection on uploaded image or video."""
    if len(_models) == 0:
        raise HTTPException(503, "No models loaded. Check checkpoints/ folder.")
    
    if not file.content_type.startswith(("image/", "video/")):
        raise HTTPException(400, "Invalid file type. Upload image or video.")
    
    contents = await file.read()
    
    # For images
    if file.content_type.startswith("image/"):
        try:
            img, dct, lm = preprocess_image(contents)
        except Exception as e:
            raise HTTPException(400, f"Image preprocessing failed: {e}")
        
        scores = {}
        with torch.no_grad():
            for model, info in zip(_models, _models_info):
                logit = model(img, dct, lm)
                prob = torch.sigmoid(logit).item()
                scores[info["model_id"]] = round(prob, 4)
        
        # Weighted ensemble
        ensemble = sum(_ensemble_weights.get(mid, 0) * s for mid, s in scores.items())
        verdict = "FAKE" if ensemble >= 0.5 else "REAL"
        confidence = ensemble if verdict == "FAKE" else 1.0 - ensemble
        
        # Build model info list
        models_available = []
        for info in _models_info:
            models_available.append(ModelInfo(
                model_id=info["model_id"],
                name=info["name"],
                backbone=info["backbone"],
                val_auc=round(info["val_auc"], 4),
                weight=round(_ensemble_weights.get(info["model_id"], 0), 4),
                description=info.get("description", "")
            ))
        
        return PredictionResponse(
            filename=file.filename,
            ensemble_score=round(ensemble, 4),
            verdict=verdict,
            confidence_pct=round(confidence * 100, 2),
            per_model_scores=scores,
            models_available=models_available
        )
    
    # For videos
    raise HTTPException(501, "Video processing not yet implemented. Use images for now.")

@app.get("/health", response_model=HealthResponse)
async def health():
    """Check API health and list loaded models."""
    models = []
    for info in _models_info:
        models.append(ModelInfo(
            model_id=info["model_id"],
            name=info["name"],
            backbone=info["backbone"],
            val_auc=round(info["val_auc"], 4),
            weight=round(_ensemble_weights.get(info["model_id"], 0), 4),
            description=info.get("description", "")
        ))
    
    return HealthResponse(
        status="ok" if len(_models) > 0 else "no_models",
        device=DEVICE,
        n_models=len(_models),
        models=models
    )

@app.post("/reload")
async def reload():
    """Force reload models from checkpoints/ folder."""
    reload_models()
    return {"status": "reloaded", "n_models": len(_models)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
