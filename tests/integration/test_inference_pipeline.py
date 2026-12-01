"""
Integration tests for the complete Voxora inference pipeline,
Grad-CAM explainability generation, and model export (ONNX/TorchScript).
"""

import os
import tempfile
import numpy as np
import pytest
import torch

from src.inference.pipeline import DeepfakeInferencePipeline
from src.inference.exporter import export_to_onnx, export_to_torchscript
from src.models.ssl_frontends import VoxoraModel


def test_inference_pipeline_execution():
    pipeline = DeepfakeInferencePipeline(device="cpu")

    # Generate 5.0 seconds of audio
    sr = 16000
    t = np.linspace(0, 5.0, int(sr * 5.0), dtype=np.float32)
    audio = np.sin(2 * np.pi * 440 * t) * 0.5

    result = pipeline.predict(audio, aggregation_strategy="max_pool")

    # Assert contract
    assert result.prediction in ["SPOOF", "BONAFIDE"]
    assert "SYNTHETIC" in result.verdict or "AUTHENTIC" in result.verdict
    assert 0.0 <= result.confidence <= 1.0
    assert 0.0 <= result.spoof_probability <= 1.0
    assert pytest.approx(result.spoof_probability + result.authentic_probability, rel=1e-3) == 1.0
    assert result.sample_rate == 16000
    assert result.chunk_count >= 1
    assert len(result.chunk_probabilities) == result.chunk_count
    assert isinstance(result.artifacts_detected, list)
    assert len(result.artifacts_detected) > 0


def test_inference_explainability_heatmap():
    pipeline = DeepfakeInferencePipeline(device="cpu")

    sr = 16000
    audio = np.random.randn(sr * 4).astype(np.float32) * 0.1

    result, mel_db, heatmap = pipeline.explain(audio)

    assert mel_db.ndim == 2
    assert heatmap.ndim == 2
    assert mel_db.shape == heatmap.shape
    assert 0.0 <= np.max(heatmap) <= 1.0
    assert 0.0 <= np.min(heatmap) <= 1.0


def test_model_export():
    model = VoxoraModel(frontend_type="cnn", backend_type="aasist")
    model.eval()

    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. Test TorchScript Export
        ts_path = os.path.join(tmpdir, "model.pt")
        export_to_torchscript(model, ts_path, input_shape=(1, 64000))
        assert os.path.exists(ts_path)
        assert os.path.getsize(ts_path) > 1000

        # 2. Test ONNX Export (if onnx runtime / exporter available)
        onnx_path = os.path.join(tmpdir, "model.onnx")
        result = export_to_onnx(model, onnx_path, input_shape=(1, 64000), opset_version=17)
        if result is not None:
            assert os.path.exists(onnx_path)
            assert os.path.getsize(onnx_path) > 1000
