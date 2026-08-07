"""DeepShield Model Registry — Auto-detect and load any model from checkpoints.

This module enables the "drop-in replacement" workflow:
1. Train models on Kaggle (or anywhere)
2. Download .pt files to checkpoints/
3. The system auto-detects them and builds the ensemble
4. To add a new model: just drop the .pt file in checkpoints/

Each checkpoint MUST contain 'model_meta' with backbone info.
"""
import json
import torch
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import warnings

# Map shorthand names to full timm names and dimensions
BACKBONE_REGISTRY = {
    "efficientnet_b4": ("efficientnet_b4", 1792),
    "xception": ("xception", 2048),
    "vit_base_patch16_224": ("vit_base_patch16_224", 768),
    "convnext_base": ("convnext_base", 1024),
    "resnet50": ("resnet50", 2048),
    "resnet101": ("resnet101", 2048),
    "efficientnet_b0": ("efficientnet_b0", 1280),
    "efficientnet_b2": ("efficientnet_b2", 1408),
    "swin_base_patch4_window7_224": ("swin_base_patch4_window7_224", 1024),
}


def discover_checkpoints(checkpoint_dir: str = "checkpoints") -> List[Dict]:
    """
    Scan checkpoint directory and return info about all available models.
    
    Returns list of dicts:
    {
        'model_id': 'efficientnetb4',
        'name': 'EfficientNet-B4',
        'backbone': 'efficientnet_b4',
        'backbone_dim': 1792,
        'path': 'checkpoints/efficientnetb4_best.pt',
        'val_auc': 0.9543,
        'epoch': 12,
        'description': '...'
    }
    """
    ckpt_dir = Path(checkpoint_dir)
    if not ckpt_dir.exists():
        return []
    
    models = []
    for pt_file in sorted(ckpt_dir.glob("*_best.pt")):
        # Skip ensemble config
        if pt_file.name == "ensemble_config.pt":
            continue
        
        info = inspect_checkpoint(pt_file)
        if info:
            models.append(info)
    
    # Sort by val_auc descending
    models.sort(key=lambda x: x.get("val_auc", 0), reverse=True)
    return models


def inspect_checkpoint(ckpt_path: Path) -> Optional[Dict]:
    """Load checkpoint metadata without loading full model weights."""
    try:
        # Load only to CPU first to inspect
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        
        meta = ckpt.get("model_meta", {})
        
        # Derive model_id from filename: efficientnetb4_best.pt -> efficientnetb4
        model_id = ckpt_path.stem.replace("_best", "").replace("_final", "")
        
        # Get backbone info from meta or infer from model_id
        backbone = meta.get("backbone", model_id)
        backbone_name, backbone_dim = BACKBONE_REGISTRY.get(
            backbone, (backbone, meta.get("backbone_dim", 1792))
        )
        
        info = {
            "model_id": model_id,
            "name": meta.get("name", model_id.replace("_", " ").title()),
            "backbone": backbone_name,
            "backbone_dim": backbone_dim,
            "path": str(ckpt_path),
            "val_auc": ckpt.get("auc", ckpt.get("val_auc", 0.5)),
            "epoch": ckpt.get("epoch", -1),
            "description": meta.get("description", ""),
            "use_temporal": meta.get("use_temporal", False),
        }
        return info
    except Exception as e:
        warnings.warn(f"Failed to inspect {ckpt_path}: {e}")
        return None


def load_model_from_checkpoint(ckpt_path: str, device: str = "cuda") -> Tuple[torch.nn.Module, Dict]:
    """
    Load a model from checkpoint file.
    
    Args:
        ckpt_path: Path to .pt file
        device: Device to load model on
    
    Returns:
        (model, info_dict)
    """
    from .base_model import build_model
    
    ckpt_path = Path(ckpt_path)
    info = inspect_checkpoint(ckpt_path)
    if not info:
        raise ValueError(f"Cannot load checkpoint: {ckpt_path}")
    
    # Build model architecture
    model = build_model(
        model_name=info["backbone"],
        use_temporal=info.get("use_temporal", False),
        backbone_dim=info["backbone_dim"]
    )
    
    # Load weights
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    
    return model, info


def build_ensemble_from_checkpoints(checkpoint_dir: str = "checkpoints",
                                     device: str = "cuda",
                                     min_models: int = 1) -> Tuple[List, List[Dict], Dict]:
    """
    Build ensemble from all available checkpoints.
    
    Args:
        checkpoint_dir: Directory containing *_best.pt files
        device: Device to load models on
        min_models: Minimum number of models required
    
    Returns:
        (list_of_models, list_of_info_dicts, ensemble_weights_dict)
    """
    models_info = discover_checkpoints(checkpoint_dir)
    
    if len(models_info) < min_models:
        raise RuntimeError(
            f"Found {len(models_info)} models in {checkpoint_dir}, "
            f"but minimum required is {min_models}. "
            f"Place .pt checkpoint files in {checkpoint_dir}/"
        )
    
    models = []
    weights = {}
    
    # Compute weights proportional to val_auc
    total_auc = sum(m["val_auc"] for m in models_info)
    
    for info in models_info:
        model, _ = load_model_from_checkpoint(info["path"], device)
        models.append(model)
        weights[info["model_id"]] = info["val_auc"] / total_auc if total_auc > 0 else 1.0 / len(models_info)
    
    return models, models_info, weights


def save_model_meta(ckpt_path: str, model_id: str, backbone: str,
                    backbone_dim: int, name: str = "", description: str = "",
                    use_temporal: bool = False, **extra):
    """
    Attach metadata to an existing checkpoint file.
    Call this after training to ensure the checkpoint is discoverable.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    
    ckpt["model_meta"] = {
        "model_id": model_id,
        "backbone": backbone,
        "backbone_dim": backbone_dim,
        "name": name or model_id.replace("_", " ").title(),
        "description": description,
        "use_temporal": use_temporal,
        **extra
    }
    
    torch.save(ckpt, ckpt_path)
    print(f"Updated metadata in {ckpt_path}")


def generate_model_registry_json(checkpoint_dir: str = "checkpoints",
                                  output_path: str = "checkpoints/model_registry.json"):
    """Generate a JSON registry of all available models."""
    models = discover_checkpoints(checkpoint_dir)
    registry = {
        "models": models,
        "count": len(models),
        "checkpoint_dir": str(checkpoint_dir)
    }
    
    with open(output_path, "w") as f:
        json.dump(registry, f, indent=2)
    
    print(f"Model registry saved to {output_path}")
    print(f"Found {len(models)} model(s):")
    for m in models:
        print(f"  - {m['name']}: AUC={m['val_auc']:.4f}")
    
    return registry
