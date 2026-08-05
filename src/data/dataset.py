"""DeepShield dataset classes for frame-level and sequence-level loading."""
import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from pathlib import Path


class DeepShieldDataset(Dataset):
    """
    Frame-level dataset from .npz shards.
    Loads one shard at a time to manage memory.
    """
    def __init__(self, npz_dir: str, split: str = "train", val_split: float = 0.15,
                 seed: int = 42, transform=None):
        self.npz_dir = Path(npz_dir)
        self.split = split
        self.transform = transform
        self.seed = seed
        
        # Find all .npz shards
        all_shards = sorted(glob.glob(str(self.npz_dir / "*.npz")))
        
        # Deterministic split by shard index
        np.random.seed(seed)
        indices = np.random.permutation(len(all_shards))
        split_idx = int(len(indices) * (1 - val_split))
        
        if split == "train":
            self.shards = [all_shards[i] for i in indices[:split_idx]]
        else:
            self.shards = [all_shards[i] for i in indices[split_idx:]]
        
        # Pre-compute total length and per-shard offsets
        self.lengths = []
        self.cumsum = [0]
        for shard_path in self.shards:
            data = np.load(shard_path)
            n = len(data["labels"])
            self.lengths.append(n)
            self.cumsum.append(self.cumsum[-1] + n)
        
        self.current_shard_idx = -1
        self.current_data = None
        
    def __len__(self):
        return self.cumsum[-1]
    
    def _load_shard(self, shard_idx: int):
        if shard_idx != self.current_shard_idx:
            self.current_shard_idx = shard_idx
            self.current_data = np.load(self.shards[shard_idx])
    
    def __getitem__(self, idx: int):
        # Find which shard contains this index
        shard_idx = np.searchsorted(self.cumsum[1:], idx, side="right")
        local_idx = idx - self.cumsum[shard_idx]
        
        self._load_shard(shard_idx)
        data = self.current_data
        
        img = torch.from_numpy(data["images"][local_idx]).float()  # (3, 224, 224)
        dct = torch.from_numpy(data["dct_feat"][local_idx]).float()  # (64,)
        lm = torch.from_numpy(data["landmarks"][local_idx]).float()   # (19,)
        label = torch.tensor(data["labels"][local_idx]).long()        # 0 or 1
        
        if self.transform:
            img = self.transform(img)
        
        return {"image": img, "dct": dct, "landmark": lm, "label": label}


class VideoSequenceDataset(Dataset):
    """
    Sequence-level dataset for temporal modeling.
    Groups frames by video_id and returns sequences of length T.
    """
    def __init__(self, npz_dir: str, seq_length: int = 8, 
                 split: str = "train", val_split: float = 0.15,
                 seed: int = 42):
        self.npz_dir = Path(npz_dir)
        self.seq_length = seq_length
        self.split = split
        
        # Load all metadata (lightweight)
        all_shards = sorted(glob.glob(str(self.npz_dir / "*.npz")))
        
        np.random.seed(seed)
        indices = np.random.permutation(len(all_shards))
        split_idx = int(len(indices) * (1 - val_split))
        
        if split == "train":
            self.shards = [all_shards[i] for i in indices[:split_idx]]
        else:
            self.shards = [all_shards[i] for i in indices[split_idx:]]
        
        # Build video index: video_id -> list of (shard_path, local_idx)
        self.video_to_indices = {}
        for shard_path in self.shards:
            data = np.load(shard_path)
            video_ids = data.get("video_ids", np.zeros(len(data["labels"])))
            for local_idx, vid in enumerate(video_ids):
                vid_str = str(vid)
                if vid_str not in self.video_to_indices:
                    self.video_to_indices[vid_str] = []
                self.video_to_indices[vid_str].append((shard_path, local_idx))
        
        # Filter videos with enough frames
        self.valid_videos = []
        for vid, indices in self.video_to_indices.items():
            if len(indices) >= seq_length:
                self.valid_videos.append(vid)
        
        # Pre-load all data into memory for fast sequence sampling
        # (On local machine with 16GB RAM, should be fine)
        self.all_images = {}
        self.all_dct = {}
        self.all_lm = {}
        self.all_labels = {}
        
        for shard_path in self.shards:
            data = np.load(shard_path)
            video_ids = data.get("video_ids", np.zeros(len(data["labels"])))
            for local_idx, vid in enumerate(video_ids):
                vid_str = str(vid)
                if vid_str not in self.all_images:
                    self.all_images[vid_str] = []
                    self.all_dct[vid_str] = []
                    self.all_lm[vid_str] = []
                    self.all_labels[vid_str] = []
                self.all_images[vid_str].append(data["images"][local_idx])
                self.all_dct[vid_str].append(data["dct_feat"][local_idx])
                self.all_lm[vid_str].append(data["landmarks"][local_idx])
                self.all_labels[vid_str].append(data["labels"][local_idx])
    
    def __len__(self):
        return len(self.valid_videos)
    
    def __getitem__(self, idx: int):
        vid = self.valid_videos[idx]
        
        # Sample a contiguous sequence (or random frames)
        frames = self.all_images[vid]
        total = len(frames)
        
        if total <= self.seq_length:
            start = 0
            indices = list(range(total)) + [0] * (self.seq_length - total)
        else:
            start = np.random.randint(0, total - self.seq_length + 1)
            indices = list(range(start, start + self.seq_length))
        
        img_seq = torch.stack([torch.from_numpy(frames[i]).float() for i in indices])  # (T, 3, 224, 224)
        dct_seq = torch.stack([torch.from_numpy(self.all_dct[vid][i]).float() for i in indices])  # (T, 64)
        lm_seq = torch.stack([torch.from_numpy(self.all_lm[vid][i]).float() for i in indices])    # (T, 19)
        label = torch.tensor(self.all_labels[vid][0]).long()  # Same for all frames
        
        return {
            "image_seq": img_seq,
            "dct_seq": dct_seq,
            "landmark_seq": lm_seq,
            "label": label,
            "length": min(total, self.seq_length)
        }


def get_dataloader(npz_dir: str, split: str = "train", batch_size: int = 8,
                   num_workers: int = 4, use_temporal: bool = False,
                   seq_length: int = 8, pin_memory: bool = True,
                   balance: bool = True):
    """
    Factory for DataLoader with optional class balancing.
    """
    if use_temporal:
        dataset = VideoSequenceDataset(npz_dir, seq_length=seq_length, split=split)
    else:
        dataset = DeepShieldDataset(npz_dir, split=split)
    
    sampler = None
    if balance and split == "train" and not use_temporal:
        # Compute class weights from a sample of shards
        labels = []
        for i, shard_path in enumerate(dataset.shards[:5]):  # Sample first 5
            data = np.load(shard_path)
            labels.extend(data["labels"].tolist())
        
        if len(labels) > 0:
            class_counts = np.bincount(labels)
            class_weights = 1.0 / (class_counts + 1e-6)
            sample_weights = [class_weights[l] for l in labels[:len(dataset)]]
            # Approximate: use first N labels as proxy
            # In production, pre-compute weights and save to file
            # sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
    
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(sampler is None and split == "train"),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None
    )
    return loader
