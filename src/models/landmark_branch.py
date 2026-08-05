"""Geometric landmark branch — 19-dim hand-crafted features + learnable MLP."""
import torch
import torch.nn as nn
import numpy as np
import mediapipe as mp


class LandmarkBranch(nn.Module):
    """
    Landmark geometric analysis branch.
    
    Input: 19-dim geometric feature vector
    Architecture: Linear(19→64) → BN → GELU → Dropout → Linear(64→32) → GELU → Linear(32→16) → GELU
    """
    def __init__(self, input_dim: int = 19, hidden_dims: list = [64, 32, 16], 
                 dropout: float = 0.3):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for i, h in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.GELU())
            if i < len(hidden_dims) - 1:
                layers.append(nn.Dropout(dropout))
            prev_dim = h
        self.net = nn.Sequential(*layers)
        
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 19) or (B, T, 19)
        Returns:
            (B, 16) or (B, T, 16)
        """
        if x.dim() == 3:
            B, T, D = x.shape
            x = x.reshape(B * T, D)
            out = self.net(x)
            return out.reshape(B, T, -1)
        return self.net(x)


def extract_geometric_landmarks(face_landmarks) -> np.ndarray:
    """
    Extract 19-dim geometric features from MediaPipe FaceMesh (478 points).
    
    Features (7+4+2+4+2 = 19):
    ───────────────────────────
    0-6:   Eye ratios (left eye width/height, right eye width/height, 
           eye distance/face width, eye asymmetry, pupil distance, 
           left eye openness, right eye openness)
    7-10:  Mouth ratios (width/height, corner asymmetry, 
           upper/lower lip ratio, mouth openness)
    11-12: Nose ratios (width/height, nose-to-chin ratio)
    13-16: Jaw ratios (width at 3 points, jaw angle)
    17-18: Face ratios (face width/height, interocular/face width)
    
    Args:
        face_landmarks: MediaPipe FaceMesh result
    
    Returns:
        (19,) float32 array
    """
    lm = face_landmarks.landmark
    
    def get(idx):
        return np.array([lm[idx].x, lm[idx].y, lm[idx].z])
    
    def dist(a, b):
        return np.linalg.norm(get(a) - get(b))
    
    def dist2d(a, b):
        p1, p2 = get(a), get(b)
        return np.linalg.norm(p1[:2] - p2[:2])
    
    features = []
    
    # ── 0-6: Eye features ──
    # Left eye: 33, 133 (corners), 159, 145 (top/bottom)
    left_eye_w = dist2d(33, 133)
    left_eye_h = dist2d(159, 145)
    features.append(left_eye_w / max(left_eye_h, 1e-6))
    
    # Right eye: 362, 263 (corners), 386, 374 (top/bottom)
    right_eye_w = dist2d(362, 263)
    right_eye_h = dist2d(386, 374)
    features.append(right_eye_w / max(right_eye_h, 1e-6))
    
    # Eye distance / face width
    eye_dist = dist2d(33, 362)
    face_width = dist2d(234, 454)  # Left cheek to right cheek
    features.append(eye_dist / max(face_width, 1e-6))
    
    # Eye asymmetry
    features.append(abs(left_eye_w - right_eye_w) / max(left_eye_w + right_eye_w, 1e-6))
    
    # Pupil distance (approximate: center of each eye)
    left_pupil = (get(33) + get(133)) / 2
    right_pupil = (get(362) + get(263)) / 2
    pupil_dist = np.linalg.norm(left_pupil - right_pupil)
    features.append(pupil_dist / max(face_width, 1e-6))
    
    # Eye openness (aspect ratio approximation)
    features.append(left_eye_h / max(left_eye_w, 1e-6))
    features.append(right_eye_h / max(right_eye_w, 1e-6))
    
    # ── 7-10: Mouth features ──
    # Mouth: 61, 291 (corners), 0 (top), 17 (bottom), 13 (upper lip), 14 (lower lip)
    mouth_w = dist2d(61, 291)
    mouth_h = dist2d(0, 17)
    features.append(mouth_w / max(mouth_h, 1e-6))
    
    # Mouth corner asymmetry (vertical)
    left_corner_y = lm[61].y
    right_corner_y = lm[291].y
    features.append(abs(left_corner_y - right_corner_y))
    
    # Upper/lower lip ratio
    upper_lip = dist2d(13, 0)
    lower_lip = dist2d(14, 17)
    features.append(upper_lip / max(lower_lip, 1e-6))
    
    # Mouth openness
    features.append(mouth_h / max(face_width, 1e-6))
    
    # ── 11-12: Nose features ──
    nose_w = dist2d(129, 358)  # Nose width
    nose_h = dist2d(1, 2)      # Nose bridge to tip
    features.append(nose_w / max(nose_h, 1e-6))
    
    # Nose-to-chin ratio
    nose_tip = get(1)
    chin = get(152)
    nose_chin = np.linalg.norm(nose_tip - chin)
    features.append(nose_h / max(nose_chin, 1e-6))
    
    # ── 13-16: Jaw features ──
    # Jaw width at 3 points
    jaw_w1 = dist2d(234, 454)
    jaw_w2 = dist2d(93, 323)
    jaw_w3 = dist2d(132, 361)
    features.append(jaw_w2 / max(jaw_w1, 1e-6))
    features.append(jaw_w3 / max(jaw_w1, 1e-6))
    
    # Jaw angle (chin to left/right jaw)
    chin_pt = get(152)
    left_jaw = get(234)
    right_jaw = get(454)
    v1 = left_jaw - chin_pt
    v2 = right_jaw - chin_pt
    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    features.append(np.arccos(np.clip(cos_angle, -1, 1)) / np.pi)
    
    # Jaw symmetry
    left_jaw_len = np.linalg.norm(left_jaw - chin_pt)
    right_jaw_len = np.linalg.norm(right_jaw - chin_pt)
    features.append(abs(left_jaw_len - right_jaw_len) / max(left_jaw_len + right_jaw_len, 1e-6))
    
    # ── 17-18: Face overall ──
    face_height = dist2d(10, 152)  # Forehead to chin
    features.append(face_width / max(face_height, 1e-6))
    
    # Interocular distance ratio
    features.append(eye_dist / max(face_height, 1e-6))
    
    return np.array(features, dtype=np.float32)
