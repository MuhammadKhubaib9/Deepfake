"""DeepShield training engine with mixed precision, gradient accumulation, and early stopping."""
import os
import time
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from tqdm import tqdm
import numpy as np
from pathlib import Path
from typing import Dict, Optional


class DeepShieldTrainer:
    def __init__(self, model: nn.Module, config: dict, device: str = "cuda",
                 checkpoint_dir: str = "checkpoints", log_dir: str = "logs"):
        self.model = model.to(device)
        self.device = device
        self.cfg = config
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Loss
        self.criterion = nn.BCEWithLogitsLoss()
        
        # Optimizer with differential LR
        backbone_params = []
        other_params = []
        for name, param in model.named_parameters():
            if "backbone" in name:
                backbone_params.append(param)
            else:
                other_params.append(param)
        
        self.optimizer = AdamW([
            {"params": backbone_params, "lr": config.get("lr_backbone", 1e-5), "weight_decay": config.get("weight_decay", 1e-4)},
            {"params": other_params, "lr": config.get("lr", 1e-4), "weight_decay": config.get("weight_decay", 1e-4)}
        ])
        
        # Scheduler: warmup + cosine
        total_steps = config.get("epochs", 10) * config.get("steps_per_epoch", 100)
        warmup_steps = config.get("warmup_epochs", 2) * config.get("steps_per_epoch", 100)
        
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=total_steps - warmup_steps)
        self.warmup_scheduler = LinearLR(self.optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps)
        
        # Mixed precision
        self.use_amp = config.get("mixed_precision", True) and torch.cuda.is_available()
        self.scaler = GradScaler() if self.use_amp else None
        
        # Gradient accumulation
        self.accum_steps = config.get("accum_steps", 4)
        
        # Early stopping
        self.early_stop = config.get("early_stopping", {})
        self.best_auc = 0.0
        self.patience_counter = 0
        
        # Logging
        self.epoch = 0
        self.history = {"train_loss": [], "val_loss": [], "val_auc": [], "val_acc": []}
    
    def _forward_step(self, batch: Dict[str, torch.Tensor], use_temporal: bool = False):
        """Single forward pass returning logits and labels."""
        if use_temporal:
            img = batch["image_seq"].to(self.device)      # (B, T, 3, 224, 224)
            dct = batch["dct_seq"].to(self.device)        # (B, T, 64)
            lm = batch["landmark_seq"].to(self.device)    # (B, T, 19)
            labels = batch["label"].float().to(self.device)  # (B,)
            lengths = batch.get("length", None)
            if lengths is not None:
                lengths = lengths.to(self.device)
            logits = self.model(img, dct, lm, lengths)
        else:
            img = batch["image"].to(self.device)          # (B, 3, 224, 224)
            dct = batch["dct"].to(self.device)            # (B, 64)
            lm = batch["landmark"].to(self.device)        # (B, 19)
            labels = batch["label"].float().to(self.device)  # (B,)
            logits = self.model(img, dct, lm)
        
        return logits, labels
    
    def train_epoch(self, dataloader, use_temporal: bool = False) -> float:
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        self.optimizer.zero_grad()
        pbar = tqdm(dataloader, desc=f"Epoch {self.epoch+1} [Train]")
        
        for batch_idx, batch in enumerate(pbar):
            with autocast(enabled=self.use_amp):
                logits, labels = self._forward_step(batch, use_temporal)
                loss = self.criterion(logits, labels)
                loss = loss / self.accum_steps
            
            if self.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            if (batch_idx + 1) % self.accum_steps == 0:
                if self.use_amp:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                
                self.optimizer.zero_grad()
                
                # Step schedulers
                if self.warmup_scheduler.last_epoch < self.warmup_scheduler.total_iters:
                    self.warmup_scheduler.step()
                else:
                    self.scheduler.step()
            
            total_loss += loss.item() * self.accum_steps
            num_batches += 1
            pbar.set_postfix({"loss": f"{loss.item() * self.accum_steps:.4f}"})
        
        return total_loss / max(num_batches, 1)
    
    @torch.no_grad()
    def validate(self, dataloader, use_temporal: bool = False) -> Dict[str, float]:
        self.model.eval()
        all_logits = []
        all_labels = []
        total_loss = 0.0
        
        for batch in tqdm(dataloader, desc=f"Epoch {self.epoch+1} [Val]"):
            with autocast(enabled=self.use_amp):
                logits, labels = self._forward_step(batch, use_temporal)
                loss = self.criterion(logits, labels)
            
            total_loss += loss.item()
            all_logits.extend(torch.sigmoid(logits).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
        
        all_logits = np.array(all_logits)
        all_labels = np.array(all_labels)
        preds = (all_logits >= 0.5).astype(int)
        
        metrics = {
            "loss": total_loss / len(dataloader),
            "auc": roc_auc_score(all_labels, all_logits),
            "acc": accuracy_score(all_labels, preds),
            "f1": f1_score(all_labels, preds, zero_division=0)
        }
        return metrics
    
    def fit(self, train_loader, val_loader, epochs: int = 10,
            use_temporal: bool = False, model_name: str = "model") -> Dict:
        """Full training loop with early stopping and checkpointing."""
        print(f"Training {model_name} on {self.device}")
        print(f"Mixed precision: {self.use_amp}, Accumulation: {self.accum_steps}")
        
        for epoch in range(epochs):
            self.epoch = epoch
            start = time.time()
            
            train_loss = self.train_epoch(train_loader, use_temporal)
            val_metrics = self.validate(val_loader, use_temporal)
            
            # Logging
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["val_auc"].append(val_metrics["auc"])
            self.history["val_acc"].append(val_metrics["acc"])
            
            print(f"Epoch {epoch+1}/{epochs} | "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_metrics['loss']:.4f} | "
                  f"Val AUC: {val_metrics['auc']:.4f} | "
                  f"Val Acc: {val_metrics['acc']:.4f} | "
                  f"Time: {time.time()-start:.1f}s")
            
            # Checkpoint saving (best by AUC)
            if val_metrics["auc"] > self.best_auc:
                self.best_auc = val_metrics["auc"]
                self.patience_counter = 0
                ckpt_path = self.checkpoint_dir / f"{model_name}_best.pt"
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "auc": val_metrics["auc"],
                    "config": self.cfg
                }, ckpt_path)
                print(f"  -> Saved best checkpoint (AUC: {val_metrics['auc']:.4f})")
            else:
                self.patience_counter += 1
            
            # Early stopping
            if self.early_stop.get("enabled", False):
                if self.patience_counter >= self.early_stop.get("patience", 5):
                    print(f"Early stopping triggered after {epoch+1} epochs")
                    break
        
        return self.history
