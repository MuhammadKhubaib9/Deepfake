"""Temporal modeling branch — GRU over frame embeddings."""
import torch
import torch.nn as nn


class TemporalBranch(nn.Module):
    """
    Temporal consistency branch using bidirectional GRU.
    
    Processes a sequence of frame embeddings from the CNN backbone
    to capture temporal artifacts (flickering, unnatural motion, 
    lip-sync mismatches) that single-frame models miss.
    
    Architecture:
        GRU(input_dim → hidden_size, num_layers, dropout)
        → LayerNorm → Linear(hidden_size → output_dim)
    """
    def __init__(self, input_dim: int, hidden_size: int = 256, 
                 num_layers: int = 2, output_dim: int = 256,
                 dropout: float = 0.3, bidirectional: bool = False):
        super().__init__()
        self.bidirectional = bidirectional
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        gru_out_dim = hidden_size * 2 if bidirectional else hidden_size
        
        self.norm = nn.LayerNorm(gru_out_dim)
        self.projection = nn.Sequential(
            nn.Linear(gru_out_dim, output_dim),
            nn.GELU(),
            nn.Dropout(dropout / 2)
        )
        
        # Initialize
        for name, param in self.gru.named_parameters():
            if 'weight_ih' in name:
                nn.init.orthogonal_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0)
        
        nn.init.kaiming_normal_(self.projection[0].weight, mode='fan_out')
    
    def forward(self, x: torch.Tensor, lengths: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: (B, T, input_dim) — sequence of frame embeddings
            lengths: (B,) optional — actual sequence lengths for padding mask
        Returns:
            (B, output_dim) — temporal embedding
        """
        # Pack sequence if lengths provided (for variable-length sequences)
        if lengths is not None:
            from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
            # Sort by length descending
            lengths_sorted, sort_idx = torch.sort(lengths, descending=True)
            x_sorted = x[sort_idx]
            
            packed = pack_padded_sequence(
                x_sorted, lengths_sorted.cpu(), batch_first=True, enforce_sorted=True
            )
            packed_out, hidden = self.gru(packed)
            out, _ = pad_packed_sequence(packed_out, batch_first=True)
            
            # Unsort
            unsort_idx = torch.argsort(sort_idx)
            out = out[unsort_idx]
        else:
            out, hidden = self.gru(x)  # out: (B, T, hidden*D)
        
        # Global average pooling over time
        # Use last timestep for autoregressive feel + mean for global context
        last = out[:, -1, :]  # (B, hidden*D)
        mean = out.mean(dim=1)  # (B, hidden*D)
        
        # Combine last + mean
        combined = last + mean  # (B, hidden*D)
        
        combined = self.norm(combined)
        return self.projection(combined)


class TemporalAttention(nn.Module):
    """
    Optional: Self-attention over frame embeddings as alternative to GRU.
    Lighter than GRU for short sequences.
    """
    def __init__(self, input_dim: int, num_heads: int = 4, 
                 output_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=input_dim, num_heads=num_heads, 
            dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(input_dim)
        self.norm2 = nn.LayerNorm(input_dim)
        
        self.ffn = nn.Sequential(
            nn.Linear(input_dim, input_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim * 2, input_dim)
        )
        
        self.projection = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.GELU()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, input_dim)
        Returns:
            (B, output_dim)
        """
        # Self-attention
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        
        # FFN
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        
        # Global average pooling
        pooled = x.mean(dim=1)  # (B, input_dim)
        return self.projection(pooled)
