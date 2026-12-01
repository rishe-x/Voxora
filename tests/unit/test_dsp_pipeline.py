"""
Unit tests for the DSP and feature extraction pipeline:
- Audio preprocessing, resampling, and fixed chunking
- LFCC feature extraction
- RawBoost stochastic augmentations
- Codec simulator
"""

import numpy as np
import pytest
import torch

from src.audio_dsp import (
    AudioPreprocessor,
    LFCCExtractor,
    MelSpectrogramExtractor,
    CQCCExtractor,
    RawBoost,
    CodecSimulator,
)


def test_audio_preprocessor_resample_and_chunk():
    preprocessor = AudioPreprocessor(
        target_sample_rate=16000,
        chunk_duration_sec=4.0,
        hop_duration_sec=2.0,
        apply_vad=False,
    )

    # 1. Test short audio (2.0 seconds at 8kHz) -> should upsample to 16kHz and pad to 64000
    orig_sr = 8000
    short_audio = np.sin(2 * np.pi * 300 * np.linspace(0, 2.0, int(orig_sr * 2.0))).astype(np.float32)
    chunks, dur, sr = preprocessor.process((short_audio, orig_sr))

    assert sr == 16000
    assert dur == pytest.approx(2.0, rel=1e-2)
    assert chunks.shape == (1, 64000)
    assert chunks.dtype == torch.float32

    # 2. Test long audio (9.0 seconds at 16kHz) -> should chunk with 50% overlap into multiple windows
    long_audio = np.random.randn(16000 * 9).astype(np.float32) * 0.1
    chunks, dur, sr = preprocessor.process(long_audio)

    # 9.0s -> 0s-4s (1), 2s-6s (2), 4s-8s (3), trailing 8s-9s padded (4)
    assert chunks.shape[0] >= 3
    assert chunks.shape[1] == 64000


def test_lfcc_extractor():
    extractor = LFCCExtractor(
        sample_rate=16000,
        win_len_ms=25.0,
        hop_len_ms=10.0,
        n_fft=512,
        num_filters=60,
        num_ceps=20,
        with_deltas=True,
    )
    # Batch of 2 chunks of 4.0s (64000 samples)
    x = torch.randn(2, 64000)
    lfcc = extractor(x)

    # Output shape: [B, 3 (static+delta+delta_delta), num_ceps=20, Time]
    assert lfcc.ndim == 4
    assert lfcc.shape[0] == 2
    assert lfcc.shape[1] == 3
    assert lfcc.shape[2] == 20
    assert lfcc.shape[3] > 300  # Time frames (~401)
    assert not torch.isnan(lfcc).any()


def test_mel_spectrogram_extractor():
    mel_extractor = MelSpectrogramExtractor(
        sample_rate=16000, n_fft=1024, hop_length=256, n_mels=128
    )
    x = torch.randn(2, 64000)
    mel = mel_extractor(x)

    # Shape: [B, 1, 128, T]
    assert mel.shape[0] == 2
    assert mel.shape[1] == 1
    assert mel.shape[2] == 128
    assert not torch.isnan(mel).any()


def test_rawboost_augmentations():
    x = torch.randn(2, 64000)

    # Test Series 1: Convolutive
    rb_s1 = RawBoost(algo=1)
    out_s1 = rb_s1(x)
    assert out_s1.shape == x.shape
    assert not torch.equal(out_s1, x)

    # Test Series 2: Non-linear clipping
    rb_s2 = RawBoost(algo=2)
    out_s2 = rb_s2(x)
    assert out_s2.shape == x.shape

    # Test Series 3: Colored noise
    rb_s3 = RawBoost(algo=3)
    out_s3 = rb_s3(x)
    assert out_s3.shape == x.shape
    assert not torch.isnan(out_s3).any()


def test_codec_simulator():
    codec = CodecSimulator(sample_rate=16000)
    x = torch.randn(2, 64000)
    out = codec(x)

    assert out.shape == x.shape
    assert not torch.isnan(out).any()
