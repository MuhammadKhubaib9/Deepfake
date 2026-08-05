# DeepShield NB00 — Preprocessing for Kaggle GPU
# Run this on Kaggle with GPU enabled. Outputs .npz shards.

import os
import sys
import numpy as np
import cv2
import glob
import json
from pathlib import Path
from tqdm import tqdm
import threading
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor

# Kaggle paths
INPUT_DIR = Path("/kaggle/input")
OUTPUT_DIR = Path("/kaggle/working/npz")
OUTPUT_DIR.mkdir(exist_ok=True)

# Dataset configs
DATASETS = {
    "celebdf": {
        "path": INPUT_DIR / "celeb-df-v2",
        "real": ["Celeb-real", "YouTube-real"],
        "fake": ["Celeb-synthesis"],
        "blur": 30.0
    },
    "ffpp": {
        "path": INPUT_DIR / "ff-c23",
        "real": ["original_sequences/youtube/c23/videos"],
        "fake": ["manipulated_sequences/Deepfakes/c23/videos"],
        "blur": 30.0
    },
    "wilddeepfake": {
        "path": INPUT_DIR / "voxear-faces-wilddeepfake",
        "real": ["train/real", "val/real"],
        "fake": ["train/fake", "val/fake"],
        "blur": 15.0
    },
    "dfdc_preview": {
        "path": INPUT_DIR / "deepfake-detection-challenge",
        "real": ["dfdc_train_part_0/real"],
        "fake": ["dfdc_train_part_0/fake"],
        "blur": 30.0
    }
}

# Thread-local face detector
_thread_local = threading.local()

def get_detector():
    if not hasattr(_thread_local, "det"):
        import insightface
        from insightface.app import FaceAnalysis
        app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=0, det_size=(640, 640))
        _thread_local.det = app
    return _thread_local.det

def get_facemesh():
    if not hasattr(_thread_local, "fm"):
        import mediapipe as mp
        _thread_local.fm = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5
        )
    return _thread_local.fm

def compute_dct(img, top_k=64):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape
    pad = (8 - h % 8) % 8
    if pad: gray = cv2.copyMakeBorder(gray, 0, pad, 0, pad, cv2.BORDER_REFLECT)
    h, w = gray.shape
    coeffs = []
    for i in range(h // 8):
        for j in range(w // 8):
            block = gray[i*8:(i+1)*8, j*8:(j+1)*8]
            d = cv2.dct(block).flatten()
            coeffs.append(np.abs(d))
    mean_coeff = np.mean(coeffs, axis=0)
    # Skip DC, take top_k
    return mean_coeff[1:top_k+1].astype(np.float32)

def extract_landmarks(img):
    results = get_facemesh().process(img)
    if not results or not results.multi_face_landmarks:
        return None
    lm = results.multi_face_landmarks[0].landmark
    pts = np.array([[p.x, p.y, p.z] for p in lm])
    
    # Compute 19 geometric features
    def dist(a, b):
        return np.linalg.norm(pts[a] - pts[b])
    def dist2d(a, b):
        return np.linalg.norm(pts[a,:2] - pts[b,:2])
    
    f = []
    # Eyes
    lew, leh = dist2d(33, 133), dist2d(159, 145)
    rew, reh = dist2d(362, 263), dist2d(386, 374)
    f.extend([lew/max(leh,1e-6), rew/max(reh,1e-6)])
    fw = dist2d(234, 454)
    f.extend([dist2d(33,362)/max(fw,1e-6), abs(lew-rew)/max(lew+rew,1e-6)])
    lp, rp = (pts[33]+pts[133])/2, (pts[362]+pts[263])/2
    f.extend([np.linalg.norm(lp-rp)/max(fw,1e-6), leh/max(lew,1e-6), reh/max(rew,1e-6)])
    # Mouth
    mw, mh = dist2d(61,291), dist2d(0,17)
    f.extend([mw/max(mh,1e-6), abs(pts[61,1]-pts[291,1]), 
              dist2d(13,0)/max(dist2d(14,17),1e-6), mh/max(fw,1e-6)])
    # Nose
    f.extend([dist2d(129,358)/max(dist2d(1,2),1e-6), dist2d(1,2)/max(np.linalg.norm(pts[1]-pts[152]),1e-6)])
    # Jaw
    f.extend([dist2d(93,323)/max(fw,1e-6), dist2d(132,361)/max(fw,1e-6)])
    v1, v2 = pts[234]-pts[152], pts[454]-pts[152]
    ca = np.dot(v1,v2)/(np.linalg.norm(v1)*np.linalg.norm(v2)+1e-6)
    f.append(np.arccos(np.clip(ca,-1,1))/np.pi)
    f.append(abs(np.linalg.norm(v1)-np.linalg.norm(v2))/max(np.linalg.norm(v1)+np.linalg.norm(v2),1e-6))
    # Face
    f.extend([fw/max(dist2d(10,152),1e-6), dist2d(33,362)/max(dist2d(10,152),1e-6)])
    
    return np.array(f, dtype=np.float32)

def process_file(args):
    filepath, label, dataset_name, video_id = args
    blur_thresh = DATASETS[dataset_name]["blur"]
    
    # Load
    ext = Path(filepath).suffix.lower()
    if ext == ".npy":
        try:
            arr = np.load(filepath)
            if arr.ndim == 3:
                frames = [cv2.cvtColor(arr, cv2.COLOR_BGR2RGB) if arr.shape[2]==3 else arr]
            else:
                frames = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in arr]
        except:
            return []
    elif ext in [".mp4", ".avi", ".mov"]:
        cap = cv2.VideoCapture(str(filepath))
        frames = []
        idx = 0
        while len(frames) < 30:
            ret, fr = cap.read()
            if not ret: break
            if idx % 5 == 0:
                frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            idx += 1
        cap.release()
    else:
        return []
    
    results = []
    for fr in frames:
        # Face detect
        faces = get_detector().get(fr)
        if not faces: continue
        face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
        x1,y1,x2,y2 = face.bbox.astype(int)
        if x2-x1 < 80 or y2-y1 < 80: continue
        
        h, w = fr.shape[:2]
        m = int(0.2 * max(x2-x1, y2-y1))
        x1, y1 = max(0,x1-m), max(0,y1-m)
        x2, y2 = min(w,x2+m), min(h,y2+m)
        crop = cv2.resize(fr[y1:y2, x1:x2], (224,224))
        
        # Blur
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        if cv2.Laplacian(gray, cv2.CV_64F).var() < blur_thresh:
            continue
        
        # Normalize
        norm = (crop.astype(np.float32)/255.0 - np.array([0.485,0.456,0.406])) / np.array([0.229,0.224,0.225])
        norm = np.transpose(norm, (2,0,1))
        
        dct = compute_dct(crop)
        lm = extract_landmarks(crop)
        if lm is None: continue
        
        results.append({
            "image": norm.astype(np.float32),
            "dct_feat": dct,
            "landmarks": lm,
            "label": np.int64(label),
            "video_id": video_id
        })
    
    return results

def save_shard(data_list, shard_idx):
    if not data_list: return
    images = np.stack([d["image"] for d in data_list])
    dct = np.stack([d["dct_feat"] for d in data_list])
    lm = np.stack([d["landmarks"] for d in data_list])
    labels = np.array([d["label"] for d in data_list])
    vids = np.array([d["video_id"] for d in data_list])
    
    np.savez_compressed(
        OUTPUT_DIR / f"shard_{shard_idx:04d}.npz",
        images=images, dct_feat=dct, landmarks=lm,
        labels=labels, video_ids=vids
    )

# Main pipeline
all_tasks = []
for ds_name, ds_cfg in DATASETS.items():
    if not ds_cfg["path"].exists():
        print(f"Skipping {ds_name}: not found")
        continue
    
    for real_dir in ds_cfg["real"]:
        p = ds_cfg["path"] / real_dir
        if not p.exists(): continue
        files = list(p.rglob("*.mp4")) + list(p.rglob("*.avi")) + list(p.rglob("*.npy"))
        for f in files:
            all_tasks.append((str(f), 0, ds_name, f"{ds_name}_{f.stem}"))
    
    for fake_dir in ds_cfg["fake"]:
        p = ds_cfg["path"] / fake_dir
        if not p.exists(): continue
        files = list(p.rglob("*.mp4")) + list(p.rglob("*.avi")) + list(p.rglob("*.npy"))
        for f in files:
            all_tasks.append((str(f), 1, ds_name, f"{ds_name}_{f.stem}"))

print(f"Total tasks: {len(all_tasks)}")

# Process with thread pool (CPU-bound face detection)
shard_size = 500
current_shard = []
shard_idx = 0

with ThreadPoolExecutor(max_workers=12) as executor:
    for results in tqdm(executor.map(process_file, all_tasks), total=len(all_tasks)):
        current_shard.extend(results)
        if len(current_shard) >= shard_size:
            save_shard(current_shard[:shard_size], shard_idx)
            shard_idx += 1
            current_shard = current_shard[shard_size:]

if current_shard:
    save_shard(current_shard, shard_idx)

print(f"Done! Shards saved to {OUTPUT_DIR}")
print(f"Total shards: {shard_idx+1}")
