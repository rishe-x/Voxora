"""
Data Augmentation Pipeline for Voxora:
- RawBoost (Series 1: Convolutive noise, Series 2: Non-linear clipping, Series 3: Colored noise).
- Dynamic Codec Simulator (MP3, AAC, Opus, telephone degradation).
- Temporal chunk dropout (SpecAugment / temporal masking).
"""

import math
import random
import subprocess
import tempfile
from typing import Optional, Tuple, Union

import numpy as np
import scipy.signal
import torch
import torch.nn as nn
import torch.nn.functional as F


class RawBoost(nn.Module):
    """
    PyTorch implementation of RawBoost (Tak et al. 2022) for raw waveform anti-spoofing robustness:
    - Series 1: Linear Convolutive Noise (Channel impulse variations)
    - Series 2: Non-linear Distortion (Clipping & saturation)
    - Series 3: Stationary Additive Colored Noise (1/f^alpha noise)
    - Series 4: Stochastic combination of Series 1, 2, and 3
    """

    def __init__(
        self,
        algo: int = 4,
        s1_max_order: int = 5,
        s1_max_delay: int = 50,
        s2_min_threshold: float = 0.1,
        s2_max_threshold: float = 0.9,
        s3_min_alpha: float = -1.0,
        s3_max_alpha: float = 2.0,
        s3_snr_db_min: float = 10.0,
        s3_snr_db_max: float = 40.0,
        sample_rate: int = 16000,
    ):
        super().__init__()
        self.algo = algo
        self.s1_max_order = s1_max_order
        self.s1_max_delay = s1_max_delay
        self.s2_min_threshold = s2_min_threshold
        self.s2_max_threshold = s2_max_threshold
        self.s3_min_alpha = s3_min_alpha
        self.s3_max_alpha = s3_max_alpha
        self.s3_snr_db_min = s3_snr_db_min
        self.s3_snr_db_max = s3_snr_db_max
        self.sample_rate = sample_rate

    def series_1_convolutive(self, x: torch.Tensor) -> torch.Tensor:
        """
        x[n] + sum_{k=1}^K a_k x[n - d_k]
        Simulates room impulse response and multi-path reflection.
        """
        device = x.device
        B, T = x.shape
        K = random.randint(1, self.s1_max_order)
        out = x.clone()

        for _ in range(K):
            delay = random.randint(1, self.s1_max_delay)
            coeff = random.uniform(-0.4, 0.4)
            shifted = torch.zeros_like(x)
            shifted[:, delay:] = x[:, : T - delay]
            out = out + coeff * shifted

        return out

    def series_2_nonlinear(self, x: torch.Tensor) -> torch.Tensor:
        """
        Simulates microphone saturation & digital/analog clipping:
        clip(x[n], -theta, theta)
        """
        theta = random.uniform(self.s2_min_threshold, self.s2_max_threshold)
        max_val = torch.max(torch.abs(x), dim=-1, keepdim=True).values + 1e-8
        norm_x = x / max_val
        clipped = torch.clamp(norm_x, -theta, theta)
        return clipped * (max_val / theta)

    def series_3_colored_noise(self, x: torch.Tensor) -> torch.Tensor:
        """
        Additive colored noise with power spectral density S(f) ~ 1 / f^alpha.
        """
        device = x.device
        B, T = x.shape
        alpha = random.uniform(self.s3_min_alpha, self.s3_max_alpha)
        snr_db = random.uniform(self.s3_snr_db_min, self.s3_snr_db_max)

        # Generate white Gaussian noise in frequency domain
        n_fft = 2 ** math.ceil(math.log2(T))
        white = torch.randn((B, n_fft), device=device)
        spec = torch.fft.rfft(white, dim=-1)

        freqs = torch.fft.rfftfreq(n_fft, d=1.0 / self.sample_rate, device=device)
        freqs[0] = 1.0  # Avoid zero division

        # Color filter
        color_filter = 1.0 / (freqs ** (alpha / 2.0))
        colored_spec = spec * color_filter
        colored_noise = torch.fft.irfft(colored_spec, n=n_fft, dim=-1)[:, :T]

        # Scale noise to target SNR
        signal_power = torch.mean(x ** 2, dim=-1, keepdim=True) + 1e-10
        noise_power = torch.mean(colored_noise ** 2, dim=-1, keepdim=True) + 1e-10
        target_noise_power = signal_power / (10.0 ** (snr_db / 10.0))
        scale = torch.sqrt(target_noise_power / noise_power)

        return x + colored_noise * scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T] or [T]
        Returns:
            Augmented tensor with same shape
        """
        squeeze_batch = False
        if x.ndim == 1:
            x = x.unsqueeze(0)
            squeeze_batch = True

        algo = self.algo
        if algo == 4:
            algo = random.choice([1, 2, 3, 5])  # 5 = series 1 + 2 + 3

        if algo == 1:
            out = self.series_1_convolutive(x)
        elif algo == 2:
            out = self.series_2_nonlinear(x)
        elif algo == 3:
            out = self.series_3_colored_noise(x)
        elif algo == 5:
            out = self.series_1_convolutive(x)
            out = self.series_2_nonlinear(out)
            out = self.series_3_colored_noise(out)
        else:
            out = x

        if squeeze_batch:
            out = out.squeeze(0)
        return out


class CodecSimulator(nn.Module):
    """
    Simulates lossy compression and telephony degradation:
    - MP3 (32, 64, 128 kbps)
    - AAC (24, 48, 96 kbps)
    - Opus (6 - 24 kbps)
    - Telephone A-law / mu-law G.711 / AMR bandpass
    Includes pure PyTorch / SciPy fast DSP emulation when ffmpeg binary is not available.
    """

    def __init__(self, sample_rate: int = 16000, p_telephony: float = 0.3):
        super().__init__()
        self.sample_rate = sample_rate
        self.p_telephony = p_telephony

    def _dsp_emulate_codec(self, x: torch.Tensor, codec_type: str) -> torch.Tensor:
        """
        Fast in-memory DSP emulation of lossy codec degradation:
        - Sharp MDCT / filterbank frequency cutoff
        - Dynamic sub-band bit quantization noise
        - High-frequency phase dither
        """
        device = x.device
        B, T = x.shape

        if codec_type == "mp3_low":
            cutoff_hz = random.uniform(4000.0, 5500.0)
            bits = random.choice([5, 6, 7])
        elif codec_type == "mp3_med":
            cutoff_hz = random.uniform(6000.0, 7500.0)
            bits = random.choice([8, 10])
        elif codec_type == "opus_voip":
            cutoff_hz = random.uniform(3400.0, 6800.0)
            bits = random.choice([6, 8])
        elif codec_type == "telephony":
            # 300 - 3400 Hz standard PSTN bandpass
            cutoff_low = 300.0
            cutoff_high = 3400.0
            n_fft = 512
            spec = torch.fft.rfft(x, dim=-1)
            freqs = torch.fft.rfftfreq(T, d=1.0 / self.sample_rate, device=device)
            bandpass_mask = (freqs >= cutoff_low) & (freqs <= cutoff_high)
            spec = spec * bandpass_mask.float()
            # Mu-law quantization
            recovered = torch.fft.irfft(spec, n=T, dim=-1)
            mu = 255.0
            companded = torch.sign(recovered) * torch.log(1.0 + mu * torch.abs(recovered)) / math.log(1.0 + mu)
            quantized = torch.round(companded * 128.0) / 128.0
            expanded = torch.sign(quantized) * ((1.0 + mu) ** torch.abs(quantized) - 1.0) / mu
            return expanded
        else:
            return x

        # Frequency brickwall attenuation above cutoff
        spec = torch.fft.rfft(x, dim=-1)
        freqs = torch.fft.rfftfreq(T, d=1.0 / self.sample_rate, device=device)
        mask = freqs <= cutoff_hz
        spec = spec * mask.float()

        # Reconstruct
        recon = torch.fft.irfft(spec, n=T, dim=-1)

        # Sub-band bit depth quantization
        levels = 2 ** bits
        quantized = torch.round(recon * (levels / 2.0)) / (levels / 2.0)
        return quantized

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T]
        """
        squeeze_batch = False
        if x.ndim == 1:
            x = x.unsqueeze(0)
            squeeze_batch = True

        codec = random.choice(["mp3_low", "mp3_med", "opus_voip", "telephony", "none"])
        if codec == "none":
            out = x
        else:
            out = self._dsp_emulate_codec(x, codec)

        if squeeze_batch:
            out = out.squeeze(0)
        return out


class SpecAugmentAudio(nn.Module):
    """
    Time & Frequency masking for audio anti-spoofing.
    Randomly drops temporal chunks (0.1s - 0.4s) to ensure models don't overfit
    to transient recording clicks or isolated phonetic frames.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        min_mask_ms: float = 100.0,
        max_mask_ms: float = 400.0,
        p_mask: float = 0.5,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.min_mask_samples = int((min_mask_ms / 1000.0) * sample_rate)
        self.max_mask_samples = int((max_mask_ms / 1000.0) * sample_rate)
        self.p_mask = p_mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or random.random() > self.p_mask:
            return x

        squeeze_batch = False
        if x.ndim == 1:
            x = x.unsqueeze(0)
            squeeze_batch = True

        B, T = x.shape
        out = x.clone()
        for i in range(B):
            mask_len = random.randint(self.min_mask_samples, self.max_mask_samples)
            if mask_len < T:
                start = random.randint(0, T - mask_len)
                out[i, start : start + mask_len] = 0.0

        if squeeze_batch:
            out = out.squeeze(0)
        return out

