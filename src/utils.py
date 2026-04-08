"""
src/utils.py

Dataset and DataLoader utilities for the MIT-BIH Arrhythmia Database.
Kaggle source: https://www.kaggle.com/datasets/mondejar/mitbih-database

Dataset format (CSV):
    - 188 columns per row.
    - Columns 0-186: raw ECG signal values (float32), 187 samples per beat.
    - Column 187: integer class label (0-4).

Class mapping (AAMI standard):
    0 -> N  (Normal beat)
    1 -> S  (Supraventricular ectopic beat)
    2 -> V  (Ventricular ectopic beat)
    3 -> F  (Fusion beat)
    4 -> Q  (Unknown / paced beat)

Grokking note:
    The dataset is heavily class-imbalanced (N dominates).
    We expose the imbalance via class_weights() so the training loop can
    pass them to CrossEntropyLoss for fair multi-class evaluation.
    For grokking experiments, we intentionally do NOT over-sample or
    under-sample: we want the model to memorize the real distribution
    first, then generalize.
"""

import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Expected file names inside the dataset directory
TRAIN_FILE = "mitbih_train.csv"
TEST_FILE = "mitbih_test.csv"

# Number of ECG signal samples per beat window
SIGNAL_LENGTH = 187

# Number of output classes (AAMI standard)
NUM_CLASSES = 5

CLASS_NAMES = {
    0: "N  (Normal)",
    1: "S  (Supraventricular)",
    2: "V  (Ventricular)",
    3: "F  (Fusion)",
    4: "Q  (Unknown/Paced)",
}


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class MITBIHDataset(Dataset):
    """
    PyTorch Dataset for the MIT-BIH Arrhythmia Database (CSV format).

    Each sample is a single ECG heartbeat window of 187 time steps.
    The signal is returned as a float32 tensor of shape (1, 187) to match
    the expected input of ResNet50_1D (batch, channels, length).

    Args:
        csv_path  (str | Path): Full path to the CSV file (train or test).
        normalize (bool):       If True, apply per-sample z-score normalization.
                                The signal mean and std are computed per beat,
                                not globally, to handle inter-patient amplitude
                                variation common in ECG data.
                                Default: True.
        verbose   (bool):       If True, print dataset statistics on load.
                                Default: True.
    """

    def __init__(
        self,
        csv_path: str | Path,
        normalize: bool = True,
        verbose: bool = True,
    ):
        super().__init__()
        self.csv_path = Path(csv_path)
        self.normalize = normalize

        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"[utils] Dataset file not found: {self.csv_path}\n"
                f"        Make sure the Kaggle dataset has been downloaded "
                f"and the path is correct."
            )

        # Load CSV (no header row in this dataset)
        raw = pd.read_csv(self.csv_path, header=None)

        # Validate shape
        assert raw.shape[1] == SIGNAL_LENGTH + 1, (
            f"[utils] Expected {SIGNAL_LENGTH + 1} columns, "
            f"got {raw.shape[1]}. Check the CSV format."
        )

        # Split signal and labels
        self.signals = raw.iloc[:, :SIGNAL_LENGTH].values.astype(np.float32)
        self.labels = raw.iloc[:, SIGNAL_LENGTH].values.astype(np.int64)

        if verbose:
            self._print_stats()

    def _print_stats(self) -> None:
        """Print a summary of the dataset class distribution."""
        total = len(self.labels)
        print(f"[utils] Loaded: {self.csv_path.name} | {total:,} samples")
        print(f"[utils] Class distribution:")
        for cls_id, cls_name in CLASS_NAMES.items():
            count = int((self.labels == cls_id).sum())
            pct = 100.0 * count / total
            print(f"        Class {cls_id} {cls_name:<28} : {count:>6,} ({pct:5.1f}%)")

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return a single (signal, label) pair.

        Args:
            idx (int): Sample index.

        Returns:
            signal (torch.Tensor): Shape (1, 187), dtype float32.
            label  (torch.Tensor): Scalar, dtype int64.
        """
        signal = self.signals[idx].copy()  # copy to avoid in-place mutation

        if self.normalize:
            mean = signal.mean()
            std = signal.std()
            # Guard against flat signals (std == 0) to avoid division by zero
            if std > 1e-8:
                signal = (signal - mean) / std

        # Add channel dimension: (187,) -> (1, 187)
        signal_tensor = torch.from_numpy(signal).unsqueeze(0)
        label_tensor = torch.tensor(self.labels[idx], dtype=torch.long)

        return signal_tensor, label_tensor

    def class_weights(self) -> torch.Tensor:
        """
        Compute inverse-frequency class weights for use with CrossEntropyLoss.

        Because MIT-BIH is heavily imbalanced (class N >> others),
        these weights ensure the loss penalizes misclassification of
        minority classes proportionally.

        Formula: weight[c] = total_samples / (num_classes * count[c])

        Returns:
            torch.Tensor: Shape (NUM_CLASSES,), dtype float32.
        """
        counts = np.bincount(self.labels, minlength=NUM_CLASSES).astype(np.float32)
        # Avoid division by zero for any class with zero samples
        counts = np.where(counts == 0, 1.0, counts)
        weights = len(self.labels) / (NUM_CLASSES * counts)
        return torch.from_numpy(weights.astype(np.float32))


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------

def get_dataloaders(
    data_dir: str | Path,
    batch_size: int = 256,
    num_workers: int = 2,
    normalize: bool = True,
    pin_memory: bool = True,
    verbose: bool = True,
) -> Tuple[DataLoader, DataLoader, torch.Tensor]:
    """
    Build train and test DataLoaders for the MIT-BIH dataset.

    The train loader shuffles data each epoch.
    The test loader does not shuffle (deterministic evaluation).

    Args:
        data_dir    (str | Path): Directory containing mitbih_train.csv
                                  and mitbih_test.csv.
        batch_size  (int):        Number of samples per batch.
                                  Grokking runs typically use large batches
                                  (256-512) so weight decay dominates
                                  over stochastic gradient noise.
        num_workers (int):        Number of parallel data loading workers.
                                  Set to 0 on Kaggle if multiprocessing
                                  causes issues.
        normalize   (bool):       Pass-through to MITBIHDataset.normalize.
        pin_memory  (bool):       Pin memory for faster GPU transfer.
                                  Set to False if running on CPU only.
        verbose     (bool):       Print dataset and loader statistics.

    Returns:
        train_loader (DataLoader):    Training DataLoader.
        test_loader  (DataLoader):    Test DataLoader.
        class_weights (torch.Tensor): Inverse-frequency weights for loss.
                                      Computed from the training set.
    """
    data_dir = Path(data_dir)

    train_dataset = MITBIHDataset(
        csv_path=data_dir / TRAIN_FILE,
        normalize=normalize,
        verbose=verbose,
    )
    test_dataset = MITBIHDataset(
        csv_path=data_dir / TEST_FILE,
        normalize=normalize,
        verbose=verbose,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,  # drop incomplete last batch for stable batch norm
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    if verbose:
        print(
            f"\n[utils] Train loader | "
            f"batches={len(train_loader):,} | "
            f"batch_size={batch_size} | "
            f"samples={len(train_dataset):,}"
        )
        print(
            f"[utils] Test loader  | "
            f"batches={len(test_loader):,} | "
            f"batch_size={batch_size} | "
            f"samples={len(test_dataset):,}"
        )

    class_weights = train_dataset.class_weights()

    if verbose:
        print(f"[utils] Class weights (from train set):")
        for i, w in enumerate(class_weights):
            print(f"        Class {i} {CLASS_NAMES[i]:<28} : {w.item():.4f}")

    return train_loader, test_loader, class_weights


# ---------------------------------------------------------------------------
# Utility: compute per-class accuracy from predictions
# ---------------------------------------------------------------------------

def per_class_accuracy(
    all_preds: np.ndarray,
    all_labels: np.ndarray,
) -> dict:
    """
    Compute per-class accuracy from flat prediction and label arrays.

    Useful for evaluating grokking progress beyond overall accuracy,
    especially given the class imbalance in MIT-BIH.

    Args:
        all_preds  (np.ndarray): Predicted class indices, shape (N,).
        all_labels (np.ndarray): Ground truth class indices, shape (N,).

    Returns:
        dict: {class_id (int): accuracy (float)} for each class.
    """
    results = {}
    for cls_id in range(NUM_CLASSES):
        mask = all_labels == cls_id
        if mask.sum() == 0:
            results[cls_id] = float("nan")
        else:
            results[cls_id] = float((all_preds[mask] == all_labels[mask]).mean())
    return results


# ---------------------------------------------------------------------------
# Smoke test (run directly: python src/utils.py)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import os

    print("--- MITBIHDataset Smoke Test ---")

    data_dir = None
    
    # 1. Check if a path was passed via command line
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-f"):
        data_dir = Path(sys.argv[1])
    else:
        # 2. Foolproof auto-discovery for Kaggle environments
        print("[utils] Auto-searching for dataset in /kaggle/input/...")
        for root, dirs, files in os.walk("/kaggle/input"):
            if "mitbih_train.csv" in files:
                data_dir = Path(root)
                print(f"[utils] Automatically found dataset at: {data_dir}")
                break
        
        # 3. Fallback to current directory
        if data_dir is None:
            data_dir = Path(".")
            print(f"[utils] Could not find data in /kaggle/input/. Defaulting to: {data_dir}")

    try:
        train_loader, test_loader, class_weights = get_dataloaders(
            data_dir=data_dir,
            batch_size=32,
            num_workers=0,   # safe default for smoke test
            pin_memory=False,
            verbose=True,
        )

        # Inspect one batch
        signals, labels = next(iter(train_loader))
        print(f"\n[smoke] Batch signal shape : {signals.shape}")
        print(f"[smoke] Batch label shape  : {labels.shape}")
        print(f"[smoke] Signal dtype       : {signals.dtype}")
        print(f"[smoke] Label dtype        : {labels.dtype}")
        print(f"[smoke] Signal min/max     : {signals.min().item():.4f} / {signals.max().item():.4f}")
        print(f"[smoke] Unique labels in batch: {labels.unique().tolist()}")
        print(f"[smoke] Class weights      : {class_weights.tolist()}")

        assert signals.shape == (32, 1, 187), "Signal shape mismatch."
        assert labels.shape == (32,), "Label shape mismatch."
        assert signals.dtype == torch.float32, "Signal dtype mismatch."
        assert labels.dtype == torch.int64, "Label dtype mismatch."

        print("\n[smoke] All assertions passed. DataLoader is ready.")
        
    except FileNotFoundError as e:
        print(f"\n[Error] {e}")
        print("Please verify the dataset is added to the Kaggle notebook.")