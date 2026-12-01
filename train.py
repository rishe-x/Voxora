"""
Voxora - Simple Training Entry Point
=====================================
Just run:  python train.py

This script will:
1. Load your downloaded audio dataset from data/manifests/
2. Train the deepfake detection model
3. Save the best model to checkpoints/best_model.pt
4. Show progress (loss & EER%) after each epoch
"""

import argparse
import json
import os
import sys
import time

# ── Make sure src/ is on the path ────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# ── Argument parser ───────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Train the Voxora deepfake detector")
parser.add_argument("--epochs",         type=int,   default=10,   help="Training rounds        (default: 10)")
parser.add_argument("--batch_size",     type=int,   default=8,    help="Samples per batch      (default: 8)")
parser.add_argument("--lr",             type=float, default=1e-4, help="Learning rate           (default: 1e-4)")
parser.add_argument("--train_manifest", default="data/manifests/train.jsonl")
parser.add_argument("--val_manifest",   default="data/manifests/val.jsonl")
parser.add_argument("--checkpoint_dir", default="checkpoints")
args = parser.parse_args()

# ── Banner ────────────────────────────────────────────────────────────────────
print()
print("=" * 55)
print("  🎙️  Voxora — Deepfake Voice Detector")
print("  Training started!")
print("=" * 55)
print()

# ── Sanity-check manifests ────────────────────────────────────────────────────
train_path = os.path.join(ROOT, args.train_manifest)
val_path   = os.path.join(ROOT, args.val_manifest)

for path, name in [(train_path, "Training"), (val_path, "Validation")]:
    if not os.path.exists(path):
        print(f"❌  {name} manifest not found: {path}")
        print()
        print("Run this first to download data:")
        print("  python scripts/download_hf_dataset.py --samples 100")
        print()
        sys.exit(1)
    with open(path) as f:
        count = sum(1 for l in f if l.strip())
    print(f"✅  {name} manifest : {count} audio clips")

print()
print(f"⚙️   Settings:")
print(f"    Epochs     : {args.epochs}")
print(f"    Batch size : {args.batch_size}")
print(f"    Learn rate : {args.lr}")
print()

# ── Imports ───────────────────────────────────────────────────────────────────
print("⏳  Loading libraries (first time may take 15-20 seconds)…")
t0 = time.time()

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from src.models.ssl_frontends import VoxoraModel
from src.audio_dsp.preprocessor import AudioPreprocessor

print(f"✅  Libraries loaded in {time.time() - t0:.1f}s")
print()

# ── Inline JSONL Dataset (reads our manifest format directly) ─────────────────
CHUNK_LEN = 64_000  # 4 seconds @ 16 kHz

class JsonlDataset(Dataset):
    """Reads our data/manifests/*.jsonl files directly — no extra dependencies."""

    def __init__(self, manifest_path: str, augment: bool = False):
        self.augment = augment
        self.preprocessor = AudioPreprocessor(target_sample_rate=16000, apply_vad=False)
        self.samples = []
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))

    def _fix_length(self, wav: np.ndarray) -> np.ndarray:
        """Pad or trim to exactly CHUNK_LEN samples (4 s)."""
        if len(wav) >= CHUNK_LEN:
            start = np.random.randint(0, len(wav) - CHUNK_LEN + 1) if self.augment else 0
            return wav[start: start + CHUNK_LEN]
        # Tile-pad if too short
        reps = (CHUNK_LEN // len(wav)) + 1
        return np.tile(wav, reps)[:CHUNK_LEN]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        path  = item["audio_path"]
        label = int(item["label"])

        try:
            wav, sr = self.preprocessor.load_audio(path)
            wav = self.preprocessor.resample(wav, sr)
            wav = self.preprocessor.normalize(wav)
        except Exception:
            # Fallback: silent clip so one bad file doesn't crash training
            wav = np.zeros(CHUNK_LEN, dtype=np.float32)

        wav = self._fix_length(wav)
        return torch.from_numpy(wav).float(), label


# ── Device ────────────────────────────────────────────────────────────────────
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"💻  Running on : {device.upper()}")
if device == "cpu":
    print("    (No GPU found — training works, just slower)")
print()

# ── DataLoaders ───────────────────────────────────────────────────────────────
print("📂  Loading dataset…")
train_ds = JsonlDataset(train_path, augment=True)
val_ds   = JsonlDataset(val_path,   augment=False)
train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=0, drop_last=False)
val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=0, drop_last=False)
print(f"✅  Train: {len(train_ds)} clips | Val: {len(val_ds)} clips")
print()

# ── Model ─────────────────────────────────────────────────────────────────────
print("🧠  Building model…")
model = VoxoraModel(
    frontend_type="cnn",
    backend_type="aasist",
    num_classes=2,
).to(device)
n_params = sum(p.numel() for p in model.parameters()) / 1_000_000
print(f"✅  Model ready  ({n_params:.1f} M parameters)")
print()

# ── Optimizer & Loss ──────────────────────────────────────────────────────────
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
criterion = nn.CrossEntropyLoss()

os.makedirs(os.path.join(ROOT, args.checkpoint_dir), exist_ok=True)
best_val_acc = -1.0
best_ckpt = os.path.join(ROOT, args.checkpoint_dir, "best_model.pt")

# ── Training loop ─────────────────────────────────────────────────────────────
print("🚀  Training started!  (Ctrl+C to stop early)")
print("-" * 55)

for epoch in range(1, args.epochs + 1):
    # ── Train phase ──
    model.train()
    train_loss, train_correct, train_total = 0.0, 0, 0
    t_epoch = time.time()

    for batch_idx, (wavs, labels) in enumerate(train_loader):
        wavs   = wavs.to(device)          # (B, T)
        labels = labels.to(device)        # (B,)

        optimizer.zero_grad()
        logits = model(wavs)              # (B, 2)
        loss   = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        train_loss    += loss.item() * len(labels)
        preds          = logits.argmax(dim=1)
        train_correct += (preds == labels).sum().item()
        train_total   += len(labels)

        # Simple inline progress
        done = batch_idx + 1
        total_batches = len(train_loader)
        bar = "█" * int(20 * done / total_batches) + "░" * (20 - int(20 * done / total_batches))
        print(f"\r  Epoch {epoch:02d}/{args.epochs}  [{bar}]  batch {done}/{total_batches}", end="", flush=True)

    print()  # newline after progress bar

    scheduler.step()
    avg_train_loss = train_loss / max(train_total, 1)
    train_acc      = 100.0 * train_correct / max(train_total, 1)

    # ── Validation phase ──
    model.eval()
    val_loss, val_correct, val_total = 0.0, 0, 0

    with torch.no_grad():
        for wavs, labels in val_loader:
            wavs   = wavs.to(device)
            labels = labels.to(device)
            logits = model(wavs)
            loss   = criterion(logits, labels)
            val_loss    += loss.item() * len(labels)
            preds        = logits.argmax(dim=1)
            val_correct += (preds == labels).sum().item()
            val_total   += len(labels)

    avg_val_loss = val_loss / max(val_total, 1)
    val_acc      = 100.0 * val_correct / max(val_total, 1)
    elapsed      = time.time() - t_epoch

    # ── Log ──
    print(f"  → Train loss: {avg_train_loss:.4f}  acc: {train_acc:.1f}%  |  "
          f"Val loss: {avg_val_loss:.4f}  acc: {val_acc:.1f}%  |  {elapsed:.0f}s")

    # ── Save best checkpoint ──
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save({
            "epoch":       epoch,
            "model_state": model.state_dict(),
            "val_acc":     val_acc,
            "config": {
                "frontend_type": "cnn",
                "backend_type":  "aasist",
                "num_classes":   2,
            },
        }, best_ckpt)
        print(f"  💾  New best saved! (val acc {val_acc:.1f}%)")

    print()

# ── Done ──────────────────────────────────────────────────────────────────────
print("=" * 55)
print("  ✅  Training complete!")
print("=" * 55)
print(f"\n  💾  Best model  : {best_ckpt}")
print(f"  📊  Best val acc: {best_val_acc:.1f}%")
print()
print("  Next steps:")
print("  1. Launch demo UI  :  python app/ui.py")
print("  2. Benchmark speed :  python scripts/benchmark_latency.py")
print()
