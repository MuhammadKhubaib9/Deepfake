"""FastAPI inference service for DeepShield."""
import os
import sys
import torch
import numpy as np
import cv2
from pathlib import Path
from typing import List
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent.parent))
from src.config import get_device
from src.models import build_model

app = FastAPI(title="DeepShield Inference API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DEVICE = get_device()
CKPT_DIR = Path(__file__).parent.parent / "checkpoints"

# Load models
MODEL_NAMES = {
    "efficientnetb4": "efficientnet_b4",
    "xception": "xception",
    "vit": "vit_base_patch16_224",
    "convnext": "convnext_base"
}

models = {}
ensemble_weights = {}

def load_models():
    for name, backbone in MODEL_NAMES.items():
        ckpt_path = CKPT_DIR / f"{name}_best.pt"
        if not ckpt_path.exists():
            continue
        model = build_model(backbone, use_temporal=False).to(DEVICE)
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        models[name] = model
        ensemble_weights[name] = ckpt.get("auc", 0.5)
    
    # Normalize weights
    total = sum(ensemble_weights.values())
    for k in ensemble_weights:
        ensemble_weights[k] /= total

load_models()

# Preprocessing
def preprocess_image(image_bytes: bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    
    # Normalize
    norm = (img.astype(np.float32) / 255.0 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    norm = np.transpose(norm, (2, 0, 1))
    
    # Dummy DCT and landmarks for quick inference
    # In production, compute these properly
    dct = np.zeros(64, dtype=np.float32)
    lm = np.zeros(19, dtype=np.float32)
    
    return (
        torch.from_numpy(norm).unsqueeze(0).float().to(DEVICE),
        torch.from_numpy(dct).unsqueeze(0).float().to(DEVICE),
        torch.from_numpy(lm).unsqueeze(0).float().to(DEVICE)
    )

class PredictionResponse(BaseModel):
    filename: str
    ensemble_score: float
    verdict: str
    per_model_scores: dict

@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith(("image/", "video/")):
        raise HTTPException(400, "Invalid file type")
    
    contents = await file.read()
    
    # For images
    if file.content_type.startswith("image/"):
        img, dct, lm = preprocess_image(contents)
        
        scores = {}
        with torch.no_grad():
            for name, model in models.items():
                logit = model(img, dct, lm)
                prob = torch.sigmoid(logit).item()
                scores[name] = round(prob, 4)
        
        ensemble = sum(ensemble_weights.get(n, 0.25) * s for n, s in scores.items())
        verdict = "FAKE" if ensemble >= 0.5 else "REAL"
        
        return {
            "filename": file.filename,
            "ensemble_score": round(ensemble, 4),
            "verdict": verdict,
            "per_model_scores": scores
        }
    
    # For videos, you'd extract frames and aggregate
    raise HTTPException(501, "Video processing not yet implemented in API")

@app.get("/health")
async def health():
    return {"status": "ok", "models_loaded": list(models.keys())}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
