"""Evaluation metrics and visualization utilities."""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (roc_auc_score, roc_curve, confusion_matrix,
                             classification_report, precision_recall_curve,
                             average_precision_score)
from pathlib import Path
from typing import Optional, Dict


def evaluate_model(y_true: np.ndarray, y_prob: np.ndarray,
                   save_path: Optional[str] = None) -> Dict:
    """Compute comprehensive metrics and plots."""
    y_pred = (y_prob >= 0.5).astype(int)
    
    # Metrics
    metrics = {
        "auc": roc_auc_score(y_true, y_prob),
        "ap": average_precision_score(y_true, y_prob),
        "accuracy": (y_pred == y_true).mean(),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist()
    }
    
    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # ROC
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    axes[0].plot(fpr, tpr, label=f"AUC = {metrics['auc']:.4f}")
    axes[0].plot([0, 1], [0, 1], "k--")
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    axes[0].set_title("ROC Curve")
    axes[0].legend()
    
    # PR
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    axes[1].plot(recall, precision, label=f"AP = {metrics['ap']:.4f}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].legend()
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[2])
    axes[2].set_title("Confusion Matrix")
    axes[2].set_xlabel("Predicted")
    axes[2].set_ylabel("True")
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Saved plot to {save_path}")
    
    return metrics, fig


def cross_dataset_evaluation(model, test_loaders: dict, device: str = "cuda") -> dict:
    """
    Evaluate on multiple test sets (cross-dataset generalization).
    test_loaders: {dataset_name: DataLoader}
    """
    import torch
    results = {}
    
    model.eval()
    for name, loader in test_loaders.items():
        all_probs, all_labels = [], []
        
        with torch.no_grad():
            for batch in loader:
                img = batch["image"].to(device)
                dct = batch["dct"].to(device)
                lm = batch["landmark"].to(device)
                labels = batch["label"].numpy()
                
                logits = model(img, dct, lm)
                probs = torch.sigmoid(logits).cpu().numpy()
                
                all_probs.extend(probs)
                all_labels.extend(labels)
        
        auc = roc_auc_score(all_labels, all_probs)
        acc = ((np.array(all_probs) >= 0.5) == np.array(all_labels)).mean()
        results[name] = {"auc": auc, "acc": acc, "n_samples": len(all_labels)}
        print(f"  {name}: AUC={auc:.4f}, Acc={acc:.4f}")
    
    return results
