"""Preprocessing utilities: face detection, DCT, landmarks, blur check."""
import cv2
import numpy as np
import threading
from pathlib import Path
from typing import Tuple, Optional, List


# Thread-local InsightFace instance (prevents CUDA error 900)
_thread_local = threading.local()

def get_face_detector(model_name: str = "buffalo_l"):
    """Get or create thread-local InsightFace detector."""
    if not hasattr(_thread_local, "face_detector"):
        import insightface
        from insightface.app import FaceAnalysis
        
        app = FaceAnalysis(name=model_name, providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=0, det_size=(640, 640))
        _thread_local.face_detector = app
    return _thread_local.face_detector


def compute_blur_score(image: np.ndarray) -> float:
    """Compute Laplacian variance as blur metric."""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def detect_and_crop_face(image: np.ndarray, min_size: int = 80) -> Optional[np.ndarray]:
    """
    Detect face using InsightFace and return cropped 224x224 face.
    Returns None if no face or too small.
    """
    app = get_face_detector()
    faces = app.get(image)
    
    if not faces:
        return None
    
    # Pick largest face
    faces = sorted(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
    face = faces[0]
    
    bbox = face.bbox.astype(int)
    x1, y1, x2, y2 = bbox
    
    # Check minimum size
    if (x2 - x1) < min_size or (y2 - y1) < min_size:
        return None
    
    # Add margin (20%)
    h, w = image.shape[:2]
    margin = int(0.2 * max(x2 - x1, y2 - y1))
    x1 = max(0, x1 - margin)
    y1 = max(0, y1 - margin)
    x2 = min(w, x2 + margin)
    y2 = min(h, y2 + margin)
    
    crop = image[y1:y2, x1:x2]
    crop = cv2.resize(crop, (224, 224))
    
    # Convert BGR to RGB if needed
    if crop.shape[2] == 3:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    
    return crop


def extract_frames_from_video(video_path: str, sample_rate: int = 5,
                              max_frames: int = 30) -> List[np.ndarray]:
    """Extract frames from video file."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    frame_idx = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_idx % sample_rate == 0:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        
        frame_idx += 1
        if len(frames) >= max_frames:
            break
    
    cap.release()
    return frames


class FacePreprocessor:
    """
    End-to-end preprocessor for a single video/image.
    Outputs: list of dicts with image, dct, landmarks, label
    """
    def __init__(self, image_size: int = 224, dct_top_k: int = 64,
                 blur_threshold: float = 20.0):
        self.image_size = image_size
        self.dct_top_k = dct_top_k
        self.blur_threshold = blur_threshold
        self.mp_face_mesh = None  # Lazy init
    
    def _get_facemesh(self):
        import mediapipe as mp
        if self.mp_face_mesh is None:
            self.mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5
            )
        return self.mp_face_mesh
    
    def process_image(self, image: np.ndarray, label: int = 0,
                      video_id: str = "unknown") -> List[dict]:
        """
        Process a single image or frame.
        Returns list of face dicts (usually length 1).
        """
        from src.models.landmark_branch import extract_geometric_landmarks
        from src.models.frequency_branch import compute_dct_features
        
        # Detect face
        face_img = detect_and_crop_face(image, min_size=80)
        if face_img is None:
            return []
        
        # Blur check
        blur = compute_blur_score(face_img)
        if blur < self.blur_threshold:
            return []
        
        # Normalize to float32 CHW
        face_norm = face_img.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        face_norm = (face_norm - mean) / std
        face_norm = np.transpose(face_norm, (2, 0, 1))  # HWC -> CHW
        
        # DCT features
        dct_feat = compute_dct_features(face_img, top_k=self.dct_top_k)
        
        # Landmarks
        results = self._get_facemesh().process(face_img)
        if not results.multi_face_landmarks:
            return []
        
        landmarks = extract_geometric_landmarks(results.multi_face_landmarks[0])
        
        return [{
            "image": face_norm.astype(np.float32),
            "dct_feat": dct_feat.astype(np.float32),
            "landmarks": landmarks.astype(np.float32),
            "label": np.int64(label),
            "video_id": video_id,
            "blur_score": blur
        }]
    
    def process_video(self, video_path: str, label: int = 0,
                    sample_rate: int = 5, max_frames: int = 30) -> List[dict]:
        """Process video: extract frames, detect faces, compute features."""
        frames = extract_frames_from_video(video_path, sample_rate, max_frames)
        video_id = Path(video_path).stem
        
        results = []
        for frame in frames:
            faces = self.process_image(frame, label=label, video_id=video_id)
            results.extend(faces)
        
        return results
