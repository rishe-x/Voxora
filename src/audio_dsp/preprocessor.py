"""
Audio Preprocessor for Voxora.
Handles multi-format decoding, mono conversion, polyphase resampling to 16kHz,
voice activity detection (VAD), and sliding-window chunking.
"""

import io
import math
import os
import wave
from typing import List, Optional, Tuple, Union

import numpy as np
import scipy.signal
import torch

try:
    import soundfile as sf
    HAS_SOUNDFILE = True
except ImportError:
    HAS_SOUNDFILE = False

try:
    import librosa
    HAS_LIBROSA = True
except ImportError:
    HAS_LIBROSA = False


class AudioPreprocessor:
    """
    Standardizes audio streams into 16,000 Hz single-channel PCM chunks
    with VAD noise suppression and 4.0s sliding windows.
    """

    def __init__(
        self,
        target_sample_rate: int = 16000,
        chunk_duration_sec: float = 4.0,
        hop_duration_sec: float = 2.0,
        apply_vad: bool = True,
        vad_energy_threshold: float = 0.015,
        vad_frame_length_ms: float = 30.0,
    ):
        self.target_sr = target_sample_rate
        self.chunk_len = int(chunk_duration_sec * target_sample_rate)  # 64,000 samples
        self.hop_len = int(hop_duration_sec * target_sample_rate)      # 32,000 samples
        self.apply_vad = apply_vad
        self.vad_energy_threshold = vad_energy_threshold
        self.vad_frame_length = int((vad_frame_length_ms / 1000.0) * target_sample_rate)
        self._silero_model = None

    def _init_silero_vad(self):
        """Initializes Silero VAD if locally cached or explicitly enabled, avoiding network DNS hangs."""
        if self._silero_model is None:
            # Check if local torch hub cache exists
            hub_dir = torch.hub.get_dir()
            candidate_dirs = [
                os.path.join(hub_dir, "snakers4_silero-vad_master"),
                os.path.join(hub_dir, "snakers4_silero-vad_v4.0"),
            ]
            has_cached = any(os.path.exists(d) for d in candidate_dirs)
            silero_env = os.environ.get("VOXORA_USE_SILERO", "0") == "1"

            if has_cached or silero_env:
                try:
                    model, utils = torch.hub.load(
                        repo_or_dir="snakers4/silero-vad",
                        model="silero_vad",
                        force_reload=False,
                        trust_repo=True,
                        verbose=False,
                    )
                    self._silero_model = model
                    self._silero_utils = utils
                except Exception:
                    self._silero_model = False
            else:
                self._silero_model = False  # Use fast DSP energy-based VAD

    def load_audio(
        self, audio_source: Union[str, bytes, io.BytesIO, np.ndarray, torch.Tensor, Tuple[np.ndarray, int]]
    ) -> Tuple[np.ndarray, int]:
        """
        Loads raw audio from file path, byte stream, tensor, or (array, sr) tuple into (waveform, sample_rate).
        Decodes to single-channel float32 array normalized to [-1.0, 1.0].
        """
        if isinstance(audio_source, tuple) and len(audio_source) == 2:
            arr, sr = audio_source
            if isinstance(arr, torch.Tensor):
                arr = arr.detach().cpu().numpy()
            if arr.ndim > 1:
                arr = np.mean(arr, axis=0) if arr.shape[0] < arr.shape[1] else np.mean(arr, axis=1)
            return arr.astype(np.float32), int(sr)

        if isinstance(audio_source, torch.Tensor):
            arr = audio_source.detach().cpu().numpy()
            if arr.ndim > 1:
                arr = np.mean(arr, axis=0)
            return arr.astype(np.float32), self.target_sr

        if isinstance(audio_source, np.ndarray):
            arr = audio_source
            if arr.ndim > 1:
                arr = np.mean(arr, axis=0) if arr.shape[0] < arr.shape[1] else np.mean(arr, axis=1)
            return arr.astype(np.float32), self.target_sr

        # If byte stream, wrap in BytesIO
        if isinstance(audio_source, bytes):
            audio_source = io.BytesIO(audio_source)

        # 1. Try soundfile
        if HAS_SOUNDFILE:
            try:
                waveform, sr = sf.read(audio_source, dtype="float32")
                if waveform.ndim > 1:
                    waveform = np.mean(waveform, axis=-1)
                return waveform, sr
            except Exception:
                pass

        # 2. Try librosa
        if HAS_LIBROSA:
            try:
                waveform, sr = librosa.load(audio_source, sr=None, mono=True)
                return waveform, sr
            except Exception:
                pass

        # 3. Fallback: standard library wave module for WAV files
        try:
            if isinstance(audio_source, (str, io.BytesIO)):
                with wave.open(audio_source, "rb") as wf:
                    n_channels = wf.getnchannels()
                    sampwidth = wf.getsampwidth()
                    sr = wf.getframerate()
                    n_frames = wf.getnframes()
                    raw_data = wf.readframes(n_frames)

                    if sampwidth == 1:
                        data = np.frombuffer(raw_data, dtype=np.uint8).astype(np.float32)
                        data = (data - 128.0) / 128.0
                    elif sampwidth == 2:
                        data = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32)
                        data = data / 32768.0
                    elif sampwidth == 4:
                        data = np.frombuffer(raw_data, dtype=np.int32).astype(np.float32)
                        data = data / 2147483648.0
                    else:
                        raise ValueError(f"Unsupported sample width: {sampwidth}")

                    if n_channels > 1:
                        data = data.reshape(-1, n_channels)
                        data = np.mean(data, axis=1)
                    return data, sr
        except Exception as e:
            raise RuntimeError(f"Failed to decode audio source: {e}")

        raise RuntimeError("No suitable audio decoder available for given input.")

    def resample(self, waveform: np.ndarray, orig_sr: int) -> np.ndarray:
        """
        Resamples waveform to target_sr using polyphase filtering with anti-aliasing.
        """
        if orig_sr == self.target_sr:
            return waveform.astype(np.float32)

        gcd = math.gcd(int(orig_sr), int(self.target_sr))
        up = self.target_sr // gcd
        down = orig_sr // gcd

        resampled = scipy.signal.resample_poly(waveform, up=up, down=down)
        return resampled.astype(np.float32)

    def normalize(self, waveform: np.ndarray) -> np.ndarray:
        """
        Applies peak normalization with headroom to prevent digital clipping.
        """
        max_abs = np.max(np.abs(waveform)) if len(waveform) > 0 else 0.0
        if max_abs > 1e-6:
            waveform = waveform / (max_abs + 1e-8) * 0.95
        return waveform.astype(np.float32)

    def apply_energy_vad(self, waveform: np.ndarray) -> np.ndarray:
        """
        Energy-based Voice Activity Detection fallback.
        Removes silent frames and leading/trailing non-speech floors.
        """
        frame_len = self.vad_frame_length
        if len(waveform) < frame_len:
            return waveform

        # Compute short-term energy
        num_frames = len(waveform) // frame_len
        if num_frames == 0:
            return waveform

        frames = waveform[: num_frames * frame_len].reshape(num_frames, frame_len)
        energy = np.sqrt(np.mean(frames ** 2, axis=1))

        # Dynamic threshold based on percentile
        threshold = max(self.vad_energy_threshold, np.percentile(energy, 20) * 1.5)
        speech_mask = energy >= threshold

        # Ensure we don't discard everything if entire clip is quiet
        if not np.any(speech_mask):
            return waveform

        speech_frames = frames[speech_mask]
        cleaned_audio = speech_frames.flatten()
        return cleaned_audio

    def voice_activity_detection(self, waveform: np.ndarray) -> np.ndarray:
        """
        Runs Silero VAD if accessible; falls back gracefully to energy-based VAD.
        """
        if not self.apply_vad or len(waveform) == 0:
            return waveform

        self._init_silero_vad()
        if self._silero_model and callable(self._silero_model):
            try:
                get_speech_timestamps = self._silero_utils[0]
                wav_tensor = torch.from_numpy(waveform).float()
                timestamps = get_speech_timestamps(
                    wav_tensor, self._silero_model, sampling_rate=self.target_sr
                )
                if timestamps:
                    chunks = [waveform[ts["start"] : ts["end"]] for ts in timestamps]
                    return np.concatenate(chunks)
            except Exception:
                pass

        return self.apply_energy_vad(waveform)

    def chunk_waveform(
        self, waveform: np.ndarray, pad_mode: str = "constant"
    ) -> torch.Tensor:
        """
        Divides waveform into 4.0-second (64,000 samples) windows with 50% overlap.
        If shorter than 4.0s, pads with boundary reflection or zeros.
        Returns:
            torch.Tensor: Shape [Num_Chunks, 64000]
        """
        num_samples = len(waveform)
        if num_samples == 0:
            # Return single zero-padded chunk
            return torch.zeros((1, self.chunk_len), dtype=torch.float32)

        if num_samples < self.chunk_len:
            pad_amount = self.chunk_len - num_samples
            if pad_mode == "reflect" and num_samples > 1:
                padded = np.pad(waveform, (0, pad_amount), mode="reflect")
            else:
                padded = np.pad(waveform, (0, pad_amount), mode="constant")
            return torch.from_numpy(padded).unsqueeze(0).float()

        chunks = []
        for start in range(0, num_samples - self.chunk_len + 1, self.hop_len):
            chunk = waveform[start : start + self.chunk_len]
            chunks.append(chunk)

        # Include remaining trailing audio if meaningful
        last_start = (
            (len(chunks) - 1) * self.hop_len
            if chunks
            else 0
        )
        remainder_start = last_start + self.hop_len
        if remainder_start < num_samples:
            trailing = waveform[remainder_start:]
            if len(trailing) >= self.chunk_len // 4:  # At least 1.0s
                pad_amount = self.chunk_len - len(trailing)
                padded_trailing = np.pad(trailing, (0, pad_amount), mode="constant")
                chunks.append(padded_trailing)

        if not chunks:
            # Fallback for unexpected boundaries
            padded = np.pad(waveform, (0, self.chunk_len - num_samples), mode="constant")
            chunks.append(padded)

        batch_tensor = torch.from_numpy(np.stack(chunks, axis=0)).float()
        return batch_tensor

    def process(
        self, audio_source: Union[str, bytes, io.BytesIO, np.ndarray, torch.Tensor]
    ) -> Tuple[torch.Tensor, float, int]:
        """
        Full DSP pipeline execution:
        1. Decode to Mono PCM float32
        2. Polyphase Resampling to 16,000 Hz
        3. Peak Normalization
        4. VAD Silence Floor Removal
        5. Fixed Windowing (4.0s, 50% hop)

        Returns:
            chunks: torch.Tensor [Num_Chunks, 64000]
            raw_duration_sec: float
            sample_rate: int (16000)
        """
        raw_waveform, orig_sr = self.load_audio(audio_source)
        duration_sec = len(raw_waveform) / float(orig_sr) if orig_sr > 0 else 0.0

        # Resample to 16kHz
        resampled = self.resample(raw_waveform, orig_sr)

        # Normalization
        normalized = self.normalize(resampled)

        # Voice Activity Detection
        vad_audio = self.voice_activity_detection(normalized)
        if len(vad_audio) == 0:
            vad_audio = normalized

        # Windowing
        chunks = self.chunk_waveform(vad_audio)
        return chunks, duration_sec, self.target_sr
