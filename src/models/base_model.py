"""DeepShield base model — 3-branch fusion with temporal modeling."""
import torch
import torch.nn as nn
import timm

from .frequency_branch import FrequencyBranch
from .landmark_branch import LandmarkBranch
from .temporal_branch import TemporalBranch


class DeepShieldModel(nn.Module):
    """
    Single-frame DeepShield model (backward compatible with v1.0).
    
    3-Branch Fusion:
        Branch 1: CNN backbone (pretrained ImageNet) → frame embedding
        Branch 2: FrequencyBranch (DCT → learnable MLP)
        Branch 3: LandmarkBranch (19-dim → MLP)
        Fusion: concat → Linear(fused, 512) → BN → GELU → Dropout
                → Linear(512, 128) → BN → GELU → Dropout
                → Linear(128, 1)
    """
    def __init__(self, backbone_name: str = "efficientnet_b4", 
                 backbone_dim: int = 1792,
                 freq_dim: int = 64, lm_dim: int = 16,
                 head_dims: list = [512, 128],
                 drop_rate: float = 0.3):
        super().__init__()
        
        # Branch 1: CNN backbone
        self.backbone = timm.create_model(
            backbone_name, 
            pretrained=True, 
            num_classes=0,  # Remove classifier head
            drop_rate=drop_rate
        )
        self.backbone_dim = backbone_dim
        
        # Branch 2: Frequency
        self.freq_branch = FrequencyBranch(
            input_dim=64, hidden_dim=128, output_dim=freq_dim, dropout=drop_rate
        )
        
        # Branch 3: Landmarks
        self.lm_branch = LandmarkBranch(
            input_dim=19, hidden_dims=[64, 32, lm_dim], dropout=drop_rate
        )
        
        # Fusion head
        fused_dim = backbone_dim + freq_dim + lm_dim
        layers = []
        prev_dim = fused_dim
        for i, h in enumerate(head_dims):
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.GELU())
            if i < len(head_dims) - 1:
                layers.append(nn.Dropout(drop_rate))
            else:
                layers.append(nn.Dropout(drop_rate / 2))
            prev_dim = h
        
        # Final classifier
        layers.append(nn.Linear(prev_dim, 1))
        self.head = nn.Sequential(*layers)
        
        # Initialize head
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, img: torch.Tensor, dct: torch.Tensor, 
                lm: torch.Tensor) -> torch.Tensor:
        """
        Args:
            img: (B, 3, 224, 224) — face images
            dct: (B, 64) — DCT features
            lm:  (B, 19) — geometric landmarks
        Returns:
            (B,) — logit scores (apply sigmoid for probability)
        """
        img_feat = self.backbone(img)           # (B, backbone_dim)
        freq_feat = self.freq_branch(dct)        # (B, freq_dim)
        lm_feat = self.lm_branch(lm)             # (B, lm_dim)
        
        fused = torch.cat([img_feat, freq_feat, lm_feat], dim=1)  # (B, fused_dim)
        return self.head(fused).squeeze(1)       # (B,)
    
    def get_backbone_features(self, img: torch.Tensor) -> torch.Tensor:
        """Extract backbone embeddings (for temporal model)."""
        return self.backbone(img)


class DeepShieldTemporal(nn.Module):
    """
    Temporal DeepShield model — processes video sequences.
    
    Architecture:
        Per-frame: CNN backbone → frame embedding
        Temporal:  GRU over T frame embeddings → temporal embedding
        Frequency: Average DCT over sequence → freq embedding
        Landmark:  Average landmarks over sequence → lm embedding
        Fusion:    concat[Temporal, Freq, LM] → classifier
    
    This is the v2.0 improved model with temporal consistency modeling.
    """
    def __init__(self, backbone_name: str = "efficientnet_b4",
                 backbone_dim: int = 1792,
                 temporal_hidden: int = 256,
                 temporal_layers: int = 2,
                 freq_dim: int = 64,
                 lm_dim: int = 16,
                 head_dims: list = [512, 128],
                 drop_rate: float = 0.3,
                 bidirectional: bool = False):
        super().__init__()
        
        # Branch 1: CNN backbone (shared weights across frames)
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=True,
            num_classes=0,
            drop_rate=drop_rate
        )
        self.backbone_dim = backbone_dim
        
        # Temporal modeling over frame embeddings
        self.temporal_branch = TemporalBranch(
            input_dim=backbone_dim,
            hidden_size=temporal_hidden,
            num_layers=temporal_layers,
            output_dim=temporal_hidden,
            dropout=drop_rate,
            bidirectional=bidirectional
        )
        temporal_out_dim = temporal_hidden
        
        # Branch 2: Frequency (processes averaged DCT over sequence)
        self.freq_branch = FrequencyBranch(
            input_dim=64, hidden_dim=128, output_dim=freq_dim, dropout=drop_rate
        )
        
        # Branch 3: Landmarks (processes averaged landmarks over sequence)
        self.lm_branch = LandmarkBranch(
            input_dim=19, hidden_dims=[64, 32, lm_dim], dropout=drop_rate
        )
        
        # Fusion head
        fused_dim = temporal_out_dim + freq_dim + lm_dim
        layers = []
        prev_dim = fused_dim
        for i, h in enumerate(head_dims):
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.GELU())
            if i < len(head_dims) - 1:
                layers.append(nn.Dropout(drop_rate))
            else:
                layers.append(nn.Dropout(drop_rate / 2))
            prev_dim = h
        
        layers.append(nn.Linear(prev_dim, 1))
        self.head = nn.Sequential(*layers)
        
        # Initialize
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, img_seq: torch.Tensor, dct_seq: torch.Tensor,
                lm_seq: torch.Tensor, lengths: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            img_seq: (B, T, 3, 224, 224) — sequences of face images
            dct_seq: (B, T, 64) — sequences of DCT features
            lm_seq:  (B, T, 19) — sequences of landmarks
            lengths: (B,) optional — actual sequence lengths
        Returns:
            (B,) — logit scores
        """
        B, T, C, H, W = img_seq.shape
        
        # Process all frames through backbone: (B*T, 3, 224, 224) → (B*T, backbone_dim)
        img_flat = img_seq.reshape(B * T, C, H, W)
        frame_feats = self.backbone(img_flat)  # (B*T, backbone_dim)
        frame_feats = frame_feats.reshape(B, T, -1)  # (B, T, backbone_dim)
        
        # Temporal branch
        temporal_feat = self.temporal_branch(frame_feats, lengths)  # (B, temporal_hidden)
        
        # Average DCT and landmarks over sequence
        dct_mean = dct_seq.mean(dim=1)  # (B, 64)
        lm_mean = lm_seq.mean(dim=1)    # (B, 19)
        
        freq_feat = self.freq_branch(dct_mean)  # (B, freq_dim)
        lm_feat = self.lm_branch(lm_mean)        # (B, lm_dim)
        
        # Fusion
        fused = torch.cat([temporal_feat, freq_feat, lm_feat], dim=1)
        return self.head(fused).squeeze(1)
    
    def forward_single(self, img: torch.Tensor, dct: torch.Tensor,
                       lm: torch.Tensor) -> torch.Tensor:
        """
        Forward for single-frame inference (adds dummy time dim).
        Args:
            img: (B, 3, 224, 224)
            dct: (B, 64)
            lm:  (B, 19)
        """
        img_seq = img.unsqueeze(1)    # (B, 1, 3, 224, 224)
        dct_seq = dct.unsqueeze(1)   # (B, 1, 64)
        lm_seq = lm.unsqueeze(1)     # (B, 1, 19)
        return self.forward(img_seq, dct_seq, lm_seq)


def build_model(model_name: str, use_temporal: bool = False, **kwargs) -> nn.Module:
    """
    Factory function to build any DeepShield model.
    
    Args:
        model_name: One of 'efficientnet_b4', 'xception', 'vit_base_patch16_224', 'convnext_base'
        use_temporal: Whether to use temporal model
        **kwargs: Override any config parameter
    
    Returns:
        DeepShieldModel or DeepShieldTemporal instance
    """
    from src.config import config
    
    # Map shorthand names to full timm names
    name_map = {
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
    
    backbone_name, backbone_dim = name_map.get(model_name, (model_name, kwargs.get("backbone_dim", 1792)))
    
    # Load config defaults
    fusion_cfg = config.get("fusion", {})
    temporal_cfg = fusion_cfg.get("temporal", {})
    freq_cfg = fusion_cfg.get("frequency", {})
    lm_cfg = fusion_cfg.get("landmarks", {})
    head_cfg = fusion_cfg.get("head", {})
    
    common_kwargs = {
        "backbone_name": backbone_name,
        "backbone_dim": backbone_dim,
        "freq_dim": freq_cfg.get("hidden_dims", [128, 64])[-1],
        "lm_dim": lm_cfg.get("hidden_dims", [64, 32, 16])[-1],
        "head_dims": head_cfg.get("hidden_dims", [512, 128]),
        "drop_rate": kwargs.get("drop_rate", 0.3),
    }
    
    if use_temporal:
        temporal_kwargs = {
            "temporal_hidden": temporal_cfg.get("hidden_size", 256),
            "temporal_layers": temporal_cfg.get("num_layers", 2),
            "bidirectional": temporal_cfg.get("bidirectional", False),
        }
        return DeepShieldTemporal(**{**common_kwargs, **temporal_kwargs, **kwargs})
    
    return DeepShieldModel(**common_kwargs)
