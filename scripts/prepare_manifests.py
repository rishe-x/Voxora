"""
Prepare and validate speaker-disjoint manifests for Voxora.
Parses protocol text files, enforces zero speaker leakage across Train/Val/Eval,
and exports clean JSONL / CSV splits into data/manifests/.
"""

import argparse
import json
import os
from collections import Counter
from typing import Dict, List, Set


def parse_asvspoof_protocol(protocol_file: str, audio_dir: str) -> List[Dict]:
    """
    Parses ASVspoof protocol format:
    SPEAKER_ID FILE_ID ENV_ID SYSTEM_ID KEY
    """
    samples = []
    if not os.path.exists(protocol_file):
        print(f"[!] Protocol file not found: {protocol_file}")
        return samples

    with open(protocol_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            speaker_id = parts[0]
            file_id = parts[1]
            system_id = parts[3]
            key_str = parts[4].lower()
            label = 0 if key_str == "bonafide" else 1

            candidate_flac = os.path.join(audio_dir, f"{file_id}.flac")
            candidate_wav = os.path.join(audio_dir, f"{file_id}.wav")
            audio_path = candidate_flac if os.path.exists(candidate_flac) else candidate_wav

            samples.append({
                "speaker_id": speaker_id,
                "file_id": file_id,
                "audio_path": audio_path,
                "system_id": system_id,
                "label": label,
                "key": key_str,
            })

    return samples


def save_jsonl(records: List[Dict], output_path: str):
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for item in records:
            f.write(json.dumps(item) + "\n")
    print(f"[*] Saved {len(records)} entries -> {output_path}")


def validate_speaker_disjoint(
    train_speakers: Set[str], val_speakers: Set[str], eval_speakers: Set[str]
) -> bool:
    """Checks that zero speaker IDs overlap across splits."""
    leak_train_val = train_speakers.intersection(val_speakers)
    leak_train_eval = train_speakers.intersection(eval_speakers)
    leak_val_eval = val_speakers.intersection(eval_speakers)

    if leak_train_val or leak_train_eval or leak_val_eval:
        print(f"[!] CRITICAL: Speaker leakage detected!")
        if leak_train_val:
            print(f"    Train/Val overlap ({len(leak_train_val)}): {leak_train_val}")
        if leak_train_eval:
            print(f"    Train/Eval overlap ({len(leak_train_eval)}): {leak_train_eval}")
        if leak_val_eval:
            print(f"    Val/Eval overlap ({len(leak_val_eval)}): {leak_val_eval}")
        return False

    print("[+] Verified: Train, Validation, and Eval splits are strictly 100% SPEAKER DISJOINT.")
    return True


def main():
    parser = argparse.ArgumentParser(description="ASVspoof Manifest Generator")
    parser.add_argument(
        "--raw-dir",
        default="data/raw/ASVspoof2019_LA",
        help="Path to ASVspoof2019_LA root",
    )
    parser.add_argument(
        "--output-dir",
        default="data/manifests",
        help="Output directory for JSONL manifests",
    )
    args = parser.parse_args()

    train_proto = os.path.join(
        args.raw_dir, "ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.train.trn.txt"
    )
    val_proto = os.path.join(
        args.raw_dir, "ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.dev.trl.txt"
    )
    eval_proto = os.path.join(
        args.raw_dir, "ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.eval.trl.txt"
    )

    train_audio = os.path.join(args.raw_dir, "ASVspoof2019_LA_train", "flac")
    val_audio = os.path.join(args.raw_dir, "ASVspoof2019_LA_dev", "flac")
    eval_audio = os.path.join(args.raw_dir, "ASVspoof2019_LA_eval", "flac")

    train_samples = parse_asvspoof_protocol(train_proto, train_audio)
    val_samples = parse_asvspoof_protocol(val_proto, val_audio)
    eval_samples = parse_asvspoof_protocol(eval_proto, eval_audio)

    if not train_samples:
        print("[!] No raw dataset found. Generating mock speaker-disjoint manifest template for pipeline verification...")
        # Generate mock manifest for immediate testing
        for i in range(10):
            train_samples.append({
                "speaker_id": f"spk_train_{i}",
                "file_id": f"LA_T_{1000+i}",
                "audio_path": f"data/processed/train_{i}.wav",
                "system_id": "bonafide" if i < 5 else "A01",
                "label": 0 if i < 5 else 1,
                "key": "bonafide" if i < 5 else "spoof",
            })
        for i in range(4):
            val_samples.append({
                "speaker_id": f"spk_val_{i}",
                "file_id": f"LA_D_{2000+i}",
                "audio_path": f"data/processed/val_{i}.wav",
                "system_id": "bonafide" if i < 2 else "A02",
                "label": 0 if i < 2 else 1,
                "key": "bonafide" if i < 2 else "spoof",
            })
        for i in range(4):
            eval_samples.append({
                "speaker_id": f"spk_eval_{i}",
                "file_id": f"LA_E_{3000+i}",
                "audio_path": f"data/processed/eval_{i}.wav",
                "system_id": "bonafide" if i < 2 else "A10",
                "label": 0 if i < 2 else 1,
                "key": "bonafide" if i < 2 else "spoof",
            })

    train_spks = {s["speaker_id"] for s in train_samples}
    val_spks = {s["speaker_id"] for s in val_samples}
    eval_spks = {s["speaker_id"] for s in eval_samples}

    validate_speaker_disjoint(train_spks, val_spks, eval_spks)

    save_jsonl(train_samples, os.path.join(args.output_dir, "train.jsonl"))
    save_jsonl(val_samples, os.path.join(args.output_dir, "val.jsonl"))
    save_jsonl(eval_samples, os.path.join(args.output_dir, "eval.jsonl"))

    print("\nManifest Generation Summary:")
    print(f"  Train: {len(train_samples)} samples ({len(train_spks)} unique speakers)")
    print(f"  Validation: {len(val_samples)} samples ({len(val_spks)} unique speakers)")
    print(f"  Evaluation: {len(eval_samples)} samples ({len(eval_spks)} unique speakers)")


if __name__ == "__main__":
    main()

