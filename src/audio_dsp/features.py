"""
DSP Feature Extractors for Voxora.
Includes:
- LFCC (Linear Frequency Cepstral Coefficients) with Delta & Delta-Delta.
- Mel-Spectrogram extractor (0 - 8 kHz log-scale).
- CQCC (Constant-Q Cepstral Coefficients).
"""

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def dct_matrix(num_ceps: int, num_filters: int) -> torch.Tensor:
    """
    Computes Discrete Cosine Transform (DCT Type II) orthogonal projection matrix.
    Shape: [num_ceps, num_filters]
    """
    matrix = torch.zeros((num_ceps, num_filters), dtype=torch.float32)
    for i in range(num_ceps):
        for j in range(num_filters):
            if i == 0:
                matrix[i, j] = 1.0 / math.sqrt(num_filters)
            else:
                matrix[i, j] = math.sqrt(2.0 / num_filters) * math.cos(
                    math.pi * i * (j + 0.5) / num_filters
                )
    return matrix


def create_linear_filterbank(
    num_filters: int = 60,
    n_fft: int = 512,
    sample_rate: int = 16000,
    low_freq: float = 0.0,
    high_freq: Optional[float] = None,
) -> torch.Tensor:
    """
    Creates a linearly-spaced triangular filterbank matrix.
    Shape: [num_filters, (n_fft // 2) + 1]
    """
    if high_freq is None:
        high_freq = sample_rate / 2.0

    num_bins = (n_fft // 2) + 1
    # Linearly spaced center frequencies in Hz
    lin_points = np.linspace(low_freq, high_freq, num_filters + 2)
    # Convert Hz to FFT bin indices
    bin_points = np.floor((n_fft + 1) * lin_points / sample_rate).astype(int)
    bin_points = np.clip(bin_points, 0, num_bins - 1)

    fbank = np.zeros((num_filters, num_bins), dtype=np.float32)
    for m in range(1, num_filters + 1):
        f_m_minus = bin_points[m - 1]
        f_m = bin_points[m]
        f_m_plus = bin_points[m + 1]

        if f_m > f_m_minus:
            fbank[m - 1, f_m_minus:f_m] = (
                np.arange(f_m_minus, f_m) - f_m_minus
            ) / (f_m - f_m_minus)
        if f_m_plus > f_m:
            fbank[m - 1, f_m:f_m_plus] = (
                f_m_plus - np.arange(f_m, f_m_plus)
            ) / (f_m_plus - f_m)

    return torch.from_numpy(fbank).float()


def compute_deltas(cepstrum: torch.Tensor, order: int = 2) -> torch.Tensor:
    """
    Computes delta and delta-delta features along temporal dimension (last axis).
    cepstrum: [..., C, T]
    """
    padding = order
    # Pad along last dimension
    padded = F.pad(cepstrum, (padding, padding), mode="replicate")
    # Kernel for simple finite differences
    n = torch.arange(-order, order + 1, dtype=torch.float32, device=cepstrum.device)
    denominator = 2.0 * sum(i**2 for i in range(1, order + 1))
    kernel = (n / denominator).view(1, 1, 1, -1)

    # Convolve
    orig_shape = cepstrum.shape
    c_flat = padded.view(-1, 1, 1, padded.shape[-1])
    delta = F.conv2d(c_flat, kernel).view(orig_shape)
    return delta


class LFCCExtractor(nn.Module):
    """
    Linear Frequency Cepstral Coefficients (LFCC) Extractor.
    Extracts high-resolution linear spectral cepstral features tailored to detect
    high-frequency vocoder aliasing artifacts.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        win_len_ms: float = 25.0,
        hop_len_ms: float = 10.0,
        n_fft: int = 512,
        num_filters: int = 60,
        num_ceps: int = 20,
        with_deltas: bool = True,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.win_length = int(win_len_ms * sample_rate / 1000.0)  # 400
        self.hop_length = int(hop_len_ms * sample_rate / 1000.0)  # 160
        self.n_fft = n_fft
        self.num_filters = num_filters
        self.num_ceps = num_ceps
        self.with_deltas = with_deltas

        # Register non-parameter buffers
        window = torch.hann_window(self.win_length)
        self.register_buffer("window", window)

        fbank = create_linear_filterbank(num_filters, n_fft, sample_rate)
        self.register_buffer("filterbank", fbank)

        dct = dct_matrix(num_ceps, num_filters)
        self.register_buffer("dct_matrix", dct)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform: [B, 64000] or [B, 1, 64000]
        Returns:
            lfcc_features: [B, Channels, Cepstra, Time] (e.g. [B, 1, 60, T] or [B, 3, 20, T])
        """
        if waveform.ndim == 3 and waveform.shape[1] == 1:
            waveform = waveform.squeeze(1)

        device = waveform.device
        window = self.window.to(device)
        filterbank = self.filterbank.to(device)
        dct = self.dct_matrix.to(device)

        # STFT: [B, num_bins, T]
        stft = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            return_complex=True,
            center=True,
            pad_mode="reflect",
        )
        # Power spectrum: [B, num_bins, T]
        power_spec = torch.abs(stft) ** 2

        # Filterbank energies: [B, num_filters, T]
        # power_spec is [B, F, T], filterbank is [num_filters, F]
        fb_energies = torch.matmul(filterbank, power_spec)
        # Log compression with stabilization
        log_fb = torch.log(torch.clamp(fb_energies, min=1e-10))

        # Cepstrum via DCT: [B, num_ceps, T]
        # dct is [num_ceps, num_filters], log_fb is [B, num_filters, T]
        static_lfcc = torch.matmul(dct, log_fb)

        if not self.with_deltas:
            return static_lfcc.unsqueeze(1)  # [B, 1, num_ceps, T]

        delta = compute_deltas(static_lfcc, order=2)
        delta_delta = compute_deltas(delta, order=2)

        # Stack into [B, 3, num_ceps, T] or concatenated [B, 1, 3*num_ceps, T]
        stacked = torch.stack([static_lfcc, delta, delta_delta], dim=1)  # [B, 3, num_ceps, T]
        return stacked


class MelSpectrogramExtractor(nn.Module):
    """
    Log Mel-Spectrogram extractor covering full audible band (0-8 kHz for 16kHz audio).
    Used for reference visualizations and Grad-CAM forensic overlays.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: Optional[int] = None,
        n_mels: int = 128,
        f_min: float = 0.0,
        f_max: Optional[float] = 8000.0,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length or n_fft
        self.n_mels = n_mels

        window = torch.hann_window(self.win_length)
        self.register_buffer("window", window)

        mel_fb = self._create_mel_filterbank(
            sample_rate, n_fft, n_mels, f_min, f_max or (sample_rate / 2.0)
        )
        self.register_buffer("mel_filterbank", mel_fb)

    def _hz_to_mel(self, hz: np.ndarray) -> np.ndarray:
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def _mel_to_hz(self, mel: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    def _create_mel_filterbank(
        self, sr: int, n_fft: int, n_mels: int, f_min: float, f_max: float
    ) -> torch.Tensor:
        num_bins = (n_fft // 2) + 1
        min_mel = self._hz_to_mel(np.array([f_min]))[0]
        max_mel = self._hz_to_mel(np.array([f_max]))[0]
        mel_pts = np.linspace(min_mel, max_mel, n_mels + 2)
        hz_pts = self._mel_to_hz(mel_pts)
        bin_pts = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
        bin_pts = np.clip(bin_pts, 0, num_bins - 1)

        fbank = np.zeros((n_mels, num_bins), dtype=np.float32)
        for i in range(1, n_mels + 1):
            left = bin_pts[i - 1]
            center = bin_pts[i]
            right = bin_pts[i + 1]
            if center > left:
                fbank[i - 1, left:center] = (np.arange(left, center) - left) / (center - left)
            if right > center:
                fbank[i - 1, center:right] = (right - np.arange(center, right)) / (right - center)
        return torch.from_numpy(fbank).float()

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Returns log Mel-Spectrogram in dB: [B, 1, n_mels, T]
        """
        if waveform.ndim == 3 and waveform.shape[1] == 1:
            waveform = waveform.squeeze(1)

        device = waveform.device
        window = self.window.to(device)
        mel_fb = self.mel_filterbank.to(device)

        stft = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            return_complex=True,
            center=True,
            pad_mode="reflect",
        )
        power = torch.abs(stft) ** 2
        mel_spec = torch.matmul(mel_fb, power)
        mel_db = 10.0 * torch.log10(torch.clamp(mel_spec, min=1e-10))
        # Normalize relative to max dB
        max_val = torch.max(mel_db)
        mel_db = mel_db - max_val
        return mel_db.unsqueeze(1)


class CQCCExtractor(nn.Module):
    """
    Constant-Q Cepstral Coefficients (CQCC) Extractor.
    Geometrically spaced frequency bins to capture fundamental frequency and
    formant trajectory abnormalities.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_bins: int = 96,
        bins_per_octave: int = 12,
        num_ceps: int = 30,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_bins = n_bins
        self.bins_per_octave = bins_per_octave
        self.num_ceps = num_ceps

        dct = dct_matrix(num_ceps, n_bins)
        self.register_buffer("dct_matrix", dct)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Approximates CQCC using multi-scale filterbank analysis.
        Returns: [B, 1, num_ceps, T]
        """
        if waveform.ndim == 3 and waveform.shape[1] == 1:
            waveform = waveform.squeeze(1)

        B, T = waveform.shape
        # Compute multi-resolution spectrogram to capture log-frequency resolution
        n_fft = 1024
        hop_length = 160
        window = torch.hann_window(n_fft, device=waveform.device)

        stft = torch.stft(
            waveform,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=n_fft,
            window=window,
            return_complex=True,
            center=True,
        )
        spec = torch.abs(stft)  # [B, 513, Time]

        # Logarithmic bin interpolation to simulate CQT bins
        freq_idx = torch.logspace(
            0.5, math.log10(512), steps=self.n_bins, device=waveform.device
        ).long()
        cq_spec = spec[:, freq_idx, :]  # [B, n_bins, Time]
        log_cq = torch.log(torch.clamp(cq_spec, min=1e-8))

        # DCT projection
        dct = self.dct_matrix.to(waveform.device)
        cqcc = torch.matmul(dct, log_cq)
        return cqcc.unsqueeze(1)

