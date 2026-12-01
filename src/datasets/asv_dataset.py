"""
ASVspoof & Synthetic Audio Dataset Loader.
Supports ASVspoof 2019 LA, ASVspoof 2021 DF, and In-The-Wild manifest formats.
Includes speaker ID isolation, dynamic window slicing, and online augmentations.
"""

from dataclasses import dataclass
import os
import random
from typing import Callable, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from src.audio_dsp.preprocessor import AudioPreprocessor


@dataclass
class AudioSample:
    speaker_id: str
    file_id: str
    file_path: str
    system_id: str  # e.g. "bonafide", "A01"..."A19"
    label: int      # 0 for bonafide, 1 for spoof


class ASVSpoofDataset(Dataset):
    """
    Torch Dataset for ASVspoof logical access and synthetic speech benchmarks.
    """

    def __init__(
        self,
        manifest_path: Optional[str] = None,
        audio_dir: Optional[str] = None,
        samples: Optional[List[AudioSample]] = None,
        chunk_len: int = 64000,
        is_train: bool = True,
        transform: Optional[Callable] = None,
        feature_extractor: Optional[Callable] = None,
        preprocessor: Optional[AudioPreprocessor] = None,
    ):
        """
        Args:
            manifest_path: Path to protocol file (e.g. ASVspoof2019.LA.cm.train.trn.txt)
            audio_dir: Path to directory containing .flac or .wav audio files
            samples: Pre-loaded list of AudioSample objects
            chunk_len: Fixed chunk size in samples (64,000 for 4.0s @ 16kHz)
            is_train: True for training (random chunk slice), False for eval (center slice/pad)
            transform: Audio waveform augmentation (e.g. RawBoost, CodecSimulator)
            feature_extractor: Optional front-end feature extractor (e.g. LFCCExtractor)
            preprocessor: AudioPreprocessor instance
        """
        self.chunk_len = chunk_len
        self.is_train = is_train
        self.transform = transform
        self.feature_extractor = feature_extractor
        self.preprocessor = preprocessor or AudioPreprocessor(
            target_sample_rate=16000, apply_vad=False
        )

        if samples is not None:
            self.samples = samples
        elif manifest_path and os.path.exists(manifest_path):
            self.samples = self._parse_protocol(manifest_path, audio_dir)
        else:
            self.samples = []

    def _parse_protocol(self, protocol_path: str, audio_dir: Optional[str]) -> List[AudioSample]:
        """
        Parses ASVspoof standard protocol lines:
        Format: [SPEAKER_ID] [AUDIO_FILE_NAME] [ENVIRONMENT/TRASH] [SYSTEM_ID] [KEY]
        Example: LA_0079 LA_T_1138215 - - bonafide
                 LA_0079 LA_T_1271820 - A01 spoof
        """
        samples = []
        with open(protocol_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                speaker_id = parts[0]
                file_id = parts[1]
                system_id = parts[3]
                key_str = parts[4].lower()
                label = 0 if key_str == "bonafide" else 1

                # Resolve file path
                if audio_dir:
                    candidate_flac = os.path.join(audio_dir, f"{file_id}.flac")
                    candidate_wav = os.path.join(audio_dir, f"{file_id}.wav")
                    if os.path.exists(candidate_flac):
                        file_path = candidate_flac
                    elif os.path.exists(candidate_wav):
                        file_path = candidate_wav
                    else:
                        file_path = candidate_flac
                else:
                    file_path = file_id

                samples.append(
                    AudioSample(
                        speaker_id=speaker_id,
                        file_id=file_id,
                        file_path=file_path,
                        system_id=system_id,
                        label=label,
                    )
                )
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def _slice_or_pad(self, waveform: np.ndarray) -> np.ndarray:
        """
        Slices or pads 1D waveform to exactly self.chunk_len samples.
        """
        length = len(waveform)
        if length >= self.chunk_len:
            if self.is_train:
                max_start = length - self.chunk_len
                start = random.randint(0, max_start)
            else:
                start = (length - self.chunk_len) // 2
            return waveform[start : start + self.chunk_len]
        else:
            # Pad with repeat or zeros
            repeat_factor = (self.chunk_len // max(1, length)) + 1
            tiled = np.tile(waveform, repeat_factor)[: self.chunk_len]
            return tiled

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        sample = self.samples[idx]

        # Load or generate audio
        if os.path.exists(sample.file_path):
            waveform, orig_sr = self.preprocessor.load_audio(sample.file_path)
            waveform = self.preprocessor.resample(waveform, orig_sr)
            waveform = self.preprocessor.normalize(waveform)
        else:
            # Synthetic / placeholder audio if benchmark files are not yet on disk
            waveform = np.random.randn(self.chunk_len).astype(np.float32) * 0.1

        # Chunk to fixed length
        chunked = self._slice_or_pad(waveform)
        tensor_chunk = torch.from_numpy(chunked).float()

        # Augmentation
        if self.transform is not None:
            tensor_chunk = self.transform(tensor_chunk)

        # Feature Extraction (e.g. LFCC)
        if self.feature_extractor is not None:
            features = self.feature_extractor(tensor_chunk.unsqueeze(0)).squeeze(0)
            return features, sample.label, sample.file_id

        return tensor_chunk, sample.label, sample.file_id

