"""DeepShield configuration loader."""
import os
import yaml
from pathlib import Path
from typing import Any, Dict

_CONFIG_PATH = Path(__file__).parent.parent / "config.yaml"

class Config:
    """Singleton config wrapper with dot-access."""
    _instance = None
    _data = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._load()
        return cls._instance

    @classmethod
    def _load(cls):
        with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
            cls._data = yaml.safe_load(f)

    def get(self, key_path: str, default: Any = None) -> Any:
        """Dot-path access: config.get('training.batch_size')"""
        keys = key_path.split(".")
        val = self._data
        for k in keys:
            if isinstance(val, dict) and k in val:
                val = val[k]
            else:
                return default
        return val

    def __getitem__(self, key: str) -> Any:
        return self.get(key)

    @property
    def raw(self) -> Dict:
        return self._data

    def get_blur_threshold(self, dataset_name: str) -> float:
        """Per-dataset blur threshold lookup."""
        thresholds = self.get("preprocessing.blur_thresholds", {})
        return thresholds.get(dataset_name.lower(), thresholds.get("default", 20.0))

    def get_dataset_info(self, name: str) -> Dict:
        """Get dataset metadata by name."""
        return self.get(f"datasets.{name.lower()}", {})

    def get_model_info(self, nb_name: str) -> Dict:
        """Get model config by notebook name."""
        return self.get(f"models.{nb_name}", {})

# Global instance
config = Config()

def get_device() -> str:
    """Auto-detect best available device."""
    import torch
    cfg = config.get("inference.device", "auto")
    if cfg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return cfg
