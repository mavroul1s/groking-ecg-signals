"""
Dataset and DataLoader utilities for the MIT-BIH Arrhythmia Database.
Handles raw signal processing, segmentation, and grokking evaluation metrics.
"""

import os
import random
import pandas as pd
import numpy as np
import torch
from typing import List, Optional, Tuple
from collections import Counter
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

# --- Constants ---

DS1_RECORDS = [
    "101", "106", "108", "109", "112", "114", "115", "116",
    "118", "119", "122", "124", "201", "203", "205", "207",
    "208", "209", "215", "220", "223", "230",
]

DS2_RECORDS = [
    "100", "103", "105", "111", "113", "117", "121", "123",
    "200", "202", "210", "212", "213", "214", "219", "221",
    "222", "228", "231", "232", "233", "234",
]

AAMI_MAP = {
    "N": 0, "L": 0, "R": 0, "e": 0, "j": 0,
    "A": 1, "a": 1, "J": 1, "S": 1,
    "V": 2, "E": 2,
    "F": 3,
    "/": 4, "f": 4, "Q": 4,
}

CLASS_NAMES = {0: "N (Normal)", 1: "S (SVE)", 2: "V (VE)", 3: "F (Fusion)", 4: "Q (Unknown)"}
NUM_CLASSES = 5
BEAT_BEFORE = 90
BEAT_AFTER  = 96
BEAT_LENGTH = BEAT_BEFORE + BEAT_AFTER + 1  # 187


# --- Record loading ---
def load_record(record_id, data_dir, channel=1):
    """
    Reads signal from .csv and annotations from annotations.txt.
    Channel 1 is typically the MLII lead in these CSV exports.
    """
    csv_path = os.path.join(data_dir, f"{record_id}.csv")
    txt_path = os.path.join(data_dir, f"{record_id}annotations.txt")
    
    # 1. Read Signal
    df = pd.read_csv(csv_path)
    # Extract the specified column (ignoring headers)
    signal = df.iloc[:, channel].values.astype(np.float32)
    
    # Normalize signal
    mean, std = signal.mean(), signal.std()
    if std > 1e-8:
        signal = (signal - mean) / std
        
    # 2. Read Annotations
    samples = []
    symbols = []
    
    with open(txt_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            # Find the first element that is a valid integer (Sample #)
            sample_col_idx = -1
            for i, p in enumerate(parts):
                if p.isdigit():
                    sample_col_idx = i
                    break
            
            # The symbol is typically the column immediately after the sample number
            if sample_col_idx != -1 and (sample_col_idx + 1) < len(parts):
                sample_idx = int(parts[sample_col_idx])
                symbol = parts[sample_col_idx + 1]
                samples.append(sample_idx)
                symbols.append(symbol)
                
    return signal, samples, symbols


def segment_beats(signal, r_peaks, symbols, before=BEAT_BEFORE, after=BEAT_AFTER):
    """
    Extracts individual beats from the continuous signal using the annotated R-peaks.
    """
    n = len(signal)
    length = before + after + 1
    beats_list, labels_list = [], []
    
    for peak, sym in zip(r_peaks, symbols):
        # Only keep beats that map to a known AAMI class
        if sym not in AAMI_MAP:
            continue
            
        start, end = peak - before, peak + after + 1
        
        # Skip beats that are too close to the start or end of the record
        if start < 0 or end > n:
            continue
            
        beats_list.append(signal[start:end].copy())
        labels_list.append(AAMI_MAP[sym])
        
    if len(beats_list) == 0:
        return np.empty((0, length), np.float32), np.empty((0,), np.int64)
        
    return np.stack(beats_list).astype(np.float32), np.array(labels_list, np.int64)

def build_dataset_arrays(record_list, data_dir, channel=1):
    all_beats, all_labels = [], []
    for rid in record_list:
        csv_path = os.path.join(data_dir, f"{rid}.csv")
        txt_path = os.path.join(data_dir, f"{rid}annotations.txt")
        
        if not os.path.exists(csv_path) or not os.path.exists(txt_path):
            print(f"  [WARN] Data for {rid} not found, skipping.")
            continue
            
        try:
            sig, peaks, syms = load_record(rid, data_dir, channel)
            beats, labels = segment_beats(sig, peaks, syms)
            all_beats.append(beats)
            all_labels.append(labels)
            print(f"  [OK] {rid}: {len(beats)} beats, dist={dict(Counter(labels.tolist()))}")
        except Exception as e:
            print(f"  [ERR] {rid}: {e}")
            
    X = np.concatenate(all_beats, axis=0)
    y = np.concatenate(all_labels, axis=0)
    return X, y


# --- Dataset ---

class MITBIHDataset(Dataset):
    def __init__(self, beats, labels, noise_std=0.0, augment_flip=False):
        self.beats = torch.from_numpy(beats).float()
        self.labels = torch.from_numpy(labels).long()
        self.noise_std = noise_std
        self.augment_flip = augment_flip

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        beat = self.beats[idx].clone()
        label = self.labels[idx]
        if self.augment_flip and random.random() > 0.5:
            beat = -beat
        if self.noise_std > 0.0:
            beat = beat + torch.randn_like(beat) * self.noise_std
        return beat.unsqueeze(0), label


def make_weighted_sampler(labels):
    counts = Counter(labels.tolist())
    total = len(labels)
    cw = {c: total / n for c, n in counts.items()}
    sw = np.array([cw[l] for l in labels], dtype=np.float32)
    return WeightedRandomSampler(torch.from_numpy(sw), total, replacement=True)


def get_dataloaders(
    data_dir, batch_size=256, channel=0, train_noise_std=0.0,
    use_balanced_sampler=True, num_workers=2, pin_memory=True,
    train_records=None, test_records=None, small_subset=None, seed=42
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_recs = train_records or DS1_RECORDS
    test_recs  = test_records  or DS2_RECORDS

    print(f"Loading training records ({len(train_recs)})...")
    X_train, y_train = build_dataset_arrays(train_recs, data_dir, channel)
    print(f"\nLoading test records ({len(test_recs)})...")
    X_test, y_test = build_dataset_arrays(test_recs, data_dir, channel)

    if small_subset is not None:
        rng = np.random.default_rng(seed)
        ti = rng.choice(len(X_train), min(small_subset, len(X_train)), replace=False)
        vi = rng.choice(len(X_test),  min(small_subset // 4, len(X_test)), replace=False)
        X_train, y_train = X_train[ti], y_train[ti]
        X_test,  y_test  = X_test[vi],  y_test[vi]
        print(f"[SUBSET] {len(X_train)} train / {len(X_test)} test beats")

    beat_length = X_train.shape[1]
    print(f"\nBeat length: {beat_length}, Train: {len(X_train)}, Test: {len(X_test)}")
    print(f"Train class dist: {dict(Counter(y_train.tolist()))}")
    print(f"Test  class dist: {dict(Counter(y_test.tolist()))}")

    train_ds = MITBIHDataset(X_train, y_train, noise_std=train_noise_std)
    test_ds  = MITBIHDataset(X_test,  y_test,  noise_std=0.0)

    if use_balanced_sampler:
        sampler = make_weighted_sampler(y_train)
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                                  num_workers=num_workers, pin_memory=pin_memory, drop_last=True)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                  num_workers=num_workers, pin_memory=pin_memory, drop_last=True)

    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin_memory)
    return train_loader, test_loader, beat_length


@torch.no_grad()
def evaluate_accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    for beats, labels in loader:
        beats, labels = beats.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        preds = model(beats).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    return correct / total if total > 0 else 0.0


def compute_weight_l2_norm(model):
    return sum(p.data.norm(2).item() ** 2 for p in model.parameters() if p.requires_grad) ** 0.5