# NB04 — ConvNeXt-Base Training
import sys
sys.path.append("..")

from src.config import get_device
from src.models import build_model
from src.data import get_dataloader
from src.training import DeepShieldTrainer

DEVICE = get_device()
NPZ_DIR = "../npz"
CKPT_DIR = "../checkpoints"

model = build_model("convnext_base", use_temporal=False)

train_cfg = {
    "lr": 1e-4, "lr_backbone": 1e-5, "weight_decay": 1e-4,
    "epochs": 15, "steps_per_epoch": 200, "accum_steps": 4,
    "mixed_precision": True, "warmup_epochs": 2,
    "early_stopping": {"enabled": True, "patience": 5}
}

train_loader = get_dataloader(NPZ_DIR, "train", batch_size=8, num_workers=4)
val_loader = get_dataloader(NPZ_DIR, "val", batch_size=8, num_workers=4)

trainer = DeepShieldTrainer(model, train_cfg, device=DEVICE, checkpoint_dir=CKPT_DIR)
trainer.fit(train_loader, val_loader, epochs=15, use_temporal=False, model_name="convnext")
