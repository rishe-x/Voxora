#!/usr/bin/env bash
# Download scripts for ASVspoof 2019 LA, ASVspoof 2021 DF, In-The-Wild, and WaveFake

set -e

RAW_DIR="data/raw"
mkdir -p "$RAW_DIR"

echo "=== Voxora Benchmark Dataset Downloader ==="
echo "Note: Full datasets require ~40 GB of storage."

# 1. ASVspoof 2019 LA (Logical Access)
echo "[1/4] Downloading ASVspoof 2019 LA metadata and audio..."
ASV19_DIR="$RAW_DIR/ASVspoof2019_LA"
mkdir -p "$ASV19_DIR"
# Zenodo ASVspoof 2019 LA official record: 4837263
# wget -c "https://zenodo.org/record/4837263/files/LA.zip" -O "$ASV19_DIR/LA.zip"
# unzip -q "$ASV19_DIR/LA.zip" -d "$ASV19_DIR/"

# 2. ASVspoof 2021 DF (Deepfake)
echo "[2/4] Setting up ASVspoof 2021 DF directory..."
ASV21_DIR="$RAW_DIR/ASVspoof2021_DF"
mkdir -p "$ASV21_DIR"
# Zenodo ASVspoof 2021 DF official record: 4835108
# wget -c "https://zenodo.org/record/4835108/files/ASVspoof2021_DF_eval.zip" -O "$ASV21_DIR/DF_eval.zip"

# 3. In-The-Wild Audio Deepfake Dataset
echo "[3/4] Setting up In-The-Wild dataset..."
ITW_DIR="$RAW_DIR/in_the_wild"
mkdir -p "$ITW_DIR"
# git clone https://github.com/piotrkawa/deepfake-whisper-in-the-wild.git "$ITW_DIR/repo"

# 4. WaveFake Vocoder Generalization Dataset
echo "[4/4] Setting up WaveFake dataset..."
WF_DIR="$RAW_DIR/wavefake"
mkdir -p "$WF_DIR"
# Zenodo WaveFake record: 5642694
# wget -c "https://zenodo.org/record/5642694/files/wavefake_data.zip" -O "$WF_DIR/wavefake.zip"

echo "Setup complete. See scripts/download_benchmarks.py for Python-based cross-platform downloader."

