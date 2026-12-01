"""
Hugging Face Audio Deepfake Dataset Downloader & Manifest Generator for Voxora.
Downloads the popular and balanced 'garystafford/deepfake-audio-detection' dataset (~570 MB full,
or any sliced subset such as 100-200 files) and exports ready-to-train JSONL manifests.
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from huggingface_hub import HfApi, hf_hub_download


REPO_ID = "garystafford/deepfake-audio-detection"


def download_hf_dataset(
    limit_per_class: int = 150,
    target_dir: str = "data/raw/deepfake_audio_detection",
    manifest_dir: str = "data/manifests",
    val_ratio: float = 0.2,
):
    print(f"\n=======================================================")
    print(f"  VOXORA HUGGING FACE DATASET SETUP")
    print(f"  Source: {REPO_ID}")
    print(f"  Target: {target_dir}")
    print(f"=======================================================\n")

    api = HfApi()
    info = api.dataset_info(REPO_ID)
    all_files = [s.rfilename for s in info.siblings]

    fake_files = [f for f in all_files if f.startswith("fake/")]
    real_files = [f for f in all_files if f.startswith("real/")]

    print(f"Total available on Hugging Face: {len(real_files)} Real, {len(fake_files)} Fake.")

    if limit_per_class > 0:
        fake_files = fake_files[:limit_per_class]
        real_files = real_files[:limit_per_class]
        print(f"Selecting subset: {len(real_files)} Real + {len(fake_files)} Fake = {len(real_files) + len(fake_files)} total files.")
    else:
        print(f"Downloading FULL dataset: {len(real_files) + len(fake_files)} files (~574 MB)...")

    os.makedirs(os.path.join(target_dir, "real"), exist_ok=True)
    os.makedirs(os.path.join(target_dir, "fake"), exist_ok=True)

    records = []

    # 1. Download and process Real (Bonafide, label=0)
    print("\n[1/2] Downloading Real (Bonafide) samples...")
    for idx, rfile in enumerate(real_files):
        fname = os.path.basename(rfile)
        sys.stdout.write(f"\r  [{idx + 1}/{len(real_files)}] {fname}")
        sys.stdout.flush()

        cached_path = hf_hub_download(repo_id=REPO_ID, filename=rfile, repo_type="dataset")
        # Extract speaker id from naming pattern (e.g., 'el_0001_part_001.flac' -> 'el_0001')
        parts = fname.split("_")
        speaker_id = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else "spk_real"

        records.append({
            "speaker_id": speaker_id,
            "file_id": fname.replace(".flac", ""),
            "audio_path": cached_path,
            "system_id": "bonafide",
            "label": 0,
            "key": "bonafide",
        })

    # 2. Download and process Fake (Spoof, label=1)
    print("\n\n[2/2] Downloading Fake (Spoof) samples...")
    for idx, ffile in enumerate(fake_files):
        fname = os.path.basename(ffile)
        sys.stdout.write(f"\r  [{idx + 1}/{len(fake_files)}] {fname}")
        sys.stdout.flush()

        cached_path = hf_hub_download(repo_id=REPO_ID, filename=ffile, repo_type="dataset")
        parts = fname.split("_")
        speaker_id = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else "spk_fake"

        records.append({
            "speaker_id": speaker_id,
            "file_id": fname.replace(".flac", ""),
            "audio_path": cached_path,
            "system_id": "neural_clone",
            "label": 1,
            "key": "spoof",
        })

    print("\n\nDownload complete!")

    # Shuffle and partition into Train and Val
    random.seed(42)
    random.shuffle(records)

    val_count = int(len(records) * val_ratio)
    train_records = records[val_count:]
    val_records = records[:val_count]

    os.makedirs(manifest_dir, exist_ok=True)
    train_path = os.path.join(manifest_dir, "train.jsonl")
    val_path = os.path.join(manifest_dir, "val.jsonl")

    with open(train_path, "w", encoding="utf-8") as f:
        for r in train_records:
            f.write(json.dumps(r) + "\n")

    with open(val_path, "w", encoding="utf-8") as f:
        for r in val_records:
            f.write(json.dumps(r) + "\n")

    # Counts
    train_real = sum(1 for r in train_records if r["label"] == 0)
    train_fake = sum(1 for r in train_records if r["label"] == 1)
    val_real = sum(1 for r in val_records if r["label"] == 0)
    val_fake = sum(1 for r in val_records if r["label"] == 1)

    print("\n---------------- Manifest Summary ----------------")
    print(f"  Train: {len(train_records)} total ({train_real} Real, {train_fake} Fake) -> {train_path}")
    print(f"  Val:   {len(val_records)} total ({val_real} Real, {val_fake} Fake) -> {val_path}")
    print("--------------------------------------------------\n")

    # Create dataset config
    cfg_path = "configs/dataset/deepfake_audio_detection.yaml"
    cfg_content = f"""# Hugging Face: garystafford/deepfake-audio-detection
name: "deepfake_audio_detection"
train_manifest: "{train_path}"
val_manifest: "{val_path}"
num_classes: 2
target_sample_rate: 16000
chunk_duration_sec: 4.0
"""
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.write(cfg_content)
    print(f"[*] Generated dataset config: {cfg_path}")
    print("[*] Ready for training! Run: python -m src.training.trainer")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download HF Deepfake Audio Dataset")
    parser.add_argument(
        "--samples",
        type=int,
        default=100,
        help="Number of samples per class (default: 100, set to 0 or -1 for full dataset)",
    )
    args = parser.parse_args()

    limit = -1 if args.samples <= 0 else args.samples
    download_hf_dataset(limit_per_class=limit)
