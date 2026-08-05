"""Learnable frequency branch using DCT coefficients."""
import torch
import torch.nn as nn
import numpy as np


class FrequencyBranch(nn.Module):
    """
    Learnable frequency analysis branch.
    
    Takes DCT coefficients (top-K from 8×8 blocks) and learns
    which frequency patterns discriminate real vs. fake faces.
    
    Architecture: DCT(64) → Linear(128) → BN → GELU → Dropout → Linear(64) → GELU
    """
    def __init__(self, input_dim: int = 64, hidden_dim: int = 128, 
                 output_dim: int = 64, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.GELU()
        )
        
        # Initialize with small weights for stability
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 64) or (B, T, 64) — DCT feature vectors
        Returns:
            (B, 64) or (B, T, 64) — learned frequency embeddings
        """
        if x.dim() == 3:
            # Sequence input: (B, T, 64)
            B, T, D = x.shape
            x = x.reshape(B * T, D)
            out = self.net(x)
            return out.reshape(B, T, -1)
        return self.net(x)


def compute_dct_features(image: np.ndarray, top_k: int = 64, 
                         block_size: int = 8) -> np.ndarray:
    """
    Compute top-K DCT coefficients from 8×8 blocks.
    
    Args:
        image: (H, W, 3) or (H, W) numpy array, uint8 or float
        top_k: Number of coefficients to keep
        block_size: DCT block size (default 8)
    
    Returns:
        (top_k,) float32 array of DCT coefficients
    """
    import cv2
    
    if image.ndim == 3:
        # Convert to grayscale for DCT
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    
    gray = np.float32(gray)
    h, w = gray.shape
    
    # Ensure dimensions are multiples of block_size
    h_pad = (block_size - h % block_size) % block_size
    w_pad = (block_size - w % block_size) % block_size
    if h_pad or w_pad:
        gray = cv2.copyMakeBorder(gray, 0, h_pad, 0, w_pad, cv2.BORDER_REFLECT)
    
    h, w = gray.shape
    blocks_h = h // block_size
    blocks_w = w // block_size
    
    # Collect all DCT coefficients
    coeffs = []
    for i in range(blocks_h):
        for j in range(blocks_w):
            block = gray[i*block_size:(i+1)*block_size, j*block_size:(j+1)*block_size]
            dct_block = cv2.dct(block)
            # Zigzag scan to get low-frequency coefficients first
            zigzag = zigzag_scan(dct_block)
            coeffs.append(zigzag)
    
    coeffs = np.array(coeffs)  # (num_blocks, block_size*block_size)
    
    # Average across all blocks and take top-K
    mean_coeffs = np.mean(coeffs, axis=0)
    
    # Return top-K (excluding DC component at index 0 for better discrimination)
    if top_k < len(mean_coeffs):
        result = mean_coeffs[1:top_k+1]  # Skip DC, take next top_k
    else:
        result = mean_coeffs[1:]
        # Pad if needed
        if len(result) < top_k:
            result = np.pad(result, (0, top_k - len(result)), mode='constant')
    
    return result.astype(np.float32)


def zigzag_scan(block: np.ndarray) -> np.ndarray:
    """Zigzag scan of a 2D array into 1D."""
    rows, cols = block.shape
    result = []
    for s in range(rows + cols - 1):
        if s % 2 == 0:
            # Even sum: go up
            for i in range(min(s, rows - 1), max(-1, s - cols), -1):
                j = s - i
                if 0 <= j < cols:
                    result.append(block[i, j])
        else:
            # Odd sum: go down
            for i in range(max(0, s - cols + 1), min(s + 1, rows)):
                j = s - i
                if 0 <= j < cols:
                    result.append(block[i, j])
    return np.array(result)
