"""
Cross-platform benchmark dataset downloader and manifest initializer for Voxora.
Downloads and unzips:
- ASVspoof 2019 Logical Access (LA)
- ASVspoof 2021 Deepfake (DF)
- In-The-Wild Audio dataset
- WaveFake dataset
"""

import argparse
import os
import sys
import urllib.request
import zipfile
from pathlib import Path


DATASET_URLS = {
    "asvspoof2019_la": {
        "url": "https://zenodo.org/record/4837263/files/LA.zip?download=1",
        "filename": "LA.zip",
        "target_dir": "data/raw/ASVspoof2019_LA",
        "description": "ASVspoof 2019 Logical Access (LA) - Core Training & Evaluation",
    },
    "wavefake": {
        "url": "https://zenodo.org/record/5642694/files/wavefake_data.zip?download=1",
        "filename": "wavefake_data.zip",
        "target_dir": "data/raw/wavefake",
        "description": "WaveFake Vocoder Footprint Generalization Dataset",
    },
}


def download_file(url: str, dest_path: str):
    """Downloads a file with progress reporting."""
    print(f"Downloading {url} -> {dest_path}")
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)

    def _progress(count, block_size, total_size):
        if total_size > 0:
            percent = min(100.0, count * block_size * 100.0 / total_size)
            sys.stdout.write(f"\rProgress: {percent:.1f}% ({count * block_size / 1e6:.1f} MB / {total_size / 1e6:.1f} MB)")
            sys.stdout.flush()

    urllib.request.urlretrieve(url, dest_path, reporthook=_progress)
    print("\nDownload complete.")


def unzip_file(zip_path: str, extract_to: str):
    """Extracts zip archive."""
    print(f"Extracting {zip_path} -> {extract_to}")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_to)
    print("Extraction complete.")


def main():
    parser = argparse.ArgumentParser(description="Voxora Benchmark Downloader")
    parser.add_argument(
        "--dataset",
        choices=["all", "asvspoof2019_la", "wavefake"],
        default="asvspoof2019_la",
        help="Dataset to download",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print download URLs without downloading",
    )
    args = parser.parse_args()

    targets = list(DATASET_URLS.keys()) if args.dataset == "all" else [args.dataset]

    for key in targets:
        info = DATASET_URLS[key]
        print(f"\n=== {info['description']} ===")
        print(f"Source: {info['url']}")
        print(f"Destination: {info['target_dir']}")

        if args.dry_run:
            continue

        zip_dest = os.path.join(info["target_dir"], info["filename"])
        try:
            download_file(info["url"], zip_dest)
            unzip_file(zip_dest, info["target_dir"])
        except Exception as e:
            print(f"[!] Download failed for {key}: {e}")
            print("Please download manually from Zenodo if network access is restricted.")


if __name__ == "__main__":
    main()

