"""
End-to-End Production Inference Pipeline for Voxora.
Handles variable-length audio input, sliding-window chunking, batch forward pass,
chunk max-pooling, threshold calibration, and explainability reporting.
"""

from dataclasses import dataclass, asdict
import io
import math
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from src.audio_dsp.preprocessor import AudioPreprocessor
from src.explainability.gradcam import AudioExplainabilityEngine
from src.explainability.spectral_inspector import ForensicSpectralInspector
from src.models.ssl_frontends import VoxoraModel


@dataclass
class InferenceResult:
    prediction: str                      # "SPOOF" or "BONAFIDE"
    verdict: str                         # Human-readable status with emoji
    confidence: float                    # Primary confidence score [0.0 - 1.0]
    spoof_probability: float             # Calibrated spoof probability
    authentic_probability: float         # 1.0 - spoof_probability
    eer_calibrated_score: float          # Distance from optimal EER threshold (log-odds)
    audio_duration_sec: float
    sample_rate: int
    chunk_count: int
    chunk_probabilities: List[float]
    artifacts_detected: List[str]
    forensic_metrics: Dict[str, float]

    def to_dict(self) -> Dict:
        return asdict(self)


class DeepfakeInferencePipeline:
    """
    Production-grade inference pipeline combining preprocessor, model,
    forensic spectral inspector, and Grad-CAM explainability engine.
    """

    def __init__(
        self,
        model: Optional[torch.nn.Module] = None,
        checkpoint_path: Optional[str] = None,
        eer_threshold: float = 0.50,
        device: Optional[str] = None,
        apply_vad: bool = True,
    ):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.eer_threshold = eer_threshold
        self.preprocessor = AudioPreprocessor(
            target_sample_rate=16000,
            chunk_duration_sec=4.0,
            hop_duration_sec=2.0,
            apply_vad=apply_vad,
        )
        self.spectral_inspector = ForensicSpectralInspector(sample_rate=16000)

        # Initialize or load model
        if model is not None:
            self.model = model.to(self.device)
        else:
            self.model = VoxoraModel(frontend_type="cnn", backend_type="aasist")
            self.model = self.model.to(self.device)

        if checkpoint_path is not None:
            self.load_checkpoint(checkpoint_path)

        self.model.eval()
        self.explainability_engine = AudioExplainabilityEngine(
            model=self.model, sample_rate=16000
        )

    def load_checkpoint(self, checkpoint_path: str):
        """Loads saved weights from PyTorch checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        if "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"], strict=False)
            if "metrics" in checkpoint and "eer_threshold" in checkpoint["metrics"]:
                self.eer_threshold = float(checkpoint["metrics"]["eer_threshold"])
        else:
            self.model.load_state_dict(checkpoint, strict=False)

    @torch.no_grad()
    def predict(
        self,
        audio_source: Union[str, bytes, io.BytesIO, np.ndarray, torch.Tensor],
        aggregation_strategy: str = "max_pool",
    ) -> InferenceResult:
        """
        Executes end-to-end inference on audio input:
        1. Preprocessing & chunking to 4.0s windows
        2. Batched model inference
        3. Chunk pooling & calibration
        4. Spectral forensic inspection

        Args:
            audio_source: File path, byte buffer, or numpy array
            aggregation_strategy: "max_pool" or "top10_percent"
        """
        # 1. DSP Preprocessing
        chunks, duration_sec, sr = self.preprocessor.process(audio_source)
        num_chunks = chunks.shape[0]

        chunks_dev = chunks.to(self.device)  # [Num_Chunks, 64000]

        # 2. Batched Forward Pass
        logits = self.model(chunks_dev)  # [Num_Chunks, 2]
        probabilities = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()  # Class 1 = Spoof

        chunk_probs = [round(float(p), 4) for p in probabilities]

        # 3. Chunk Aggregation
        # Deepfakes often splice synthetic words into authentic speech.
        # Max-pooling or Top-10% worst chunk probability prevents diluting localized attacks.
        if aggregation_strategy == "top10_percent" and len(probabilities) > 4:
            k = max(1, int(math.ceil(len(probabilities) * 0.10)))
            top_k = np.partition(probabilities, -k)[-k:]
            overall_spoof_prob = float(np.mean(top_k))
        else:
            overall_spoof_prob = float(np.max(probabilities))

        # 4. Calibrated Score Calculation
        # Log-odds relative to tuned EER threshold
        eps = 1e-6
        p = np.clip(overall_spoof_prob, eps, 1.0 - eps)
        t = np.clip(self.eer_threshold, eps, 1.0 - eps)
        calibrated_score = float(np.log(p / (1.0 - p)) - np.log(t / (1.0 - t)))

        # Verdict
        is_spoof = overall_spoof_prob >= self.eer_threshold
        prediction = "SPOOF" if is_spoof else "BONAFIDE"
        verdict = (
            "🚨 SYNTHETIC / DEEPFAKE DETECTED"
            if is_spoof
            else "✅ AUTHENTIC HUMAN SPEECH"
        )
        confidence = overall_spoof_prob if is_spoof else (1.0 - overall_spoof_prob)

        # 5. Forensic Spectral Anomaly Inspection
        raw_waveform, _ = self.preprocessor.load_audio(audio_source)
        resampled_wav = self.preprocessor.resample(raw_waveform, sr)
        forensic_info = self.spectral_inspector.inspect(resampled_wav)

        return InferenceResult(
            prediction=prediction,
            verdict=verdict,
            confidence=round(confidence, 4),
            spoof_probability=round(overall_spoof_prob, 4),
            authentic_probability=round(1.0 - overall_spoof_prob, 4),
            eer_calibrated_score=round(calibrated_score, 3),
            audio_duration_sec=round(duration_sec, 2),
            sample_rate=sr,
            chunk_count=num_chunks,
            chunk_probabilities=chunk_probs,
            artifacts_detected=forensic_info["anomalies"],
            forensic_metrics=forensic_info["metrics"],
        )

    def explain(
        self, audio_source: Union[str, bytes, io.BytesIO, np.ndarray, torch.Tensor]
    ) -> Tuple[InferenceResult, np.ndarray, np.ndarray]:
        """
        Runs prediction and generates Grad-CAM heatmaps over Log Mel-Spectrogram.
        Returns:
            result: InferenceResult
            mel_spec_db: [128, T] Mel-spectrogram
            heatmap_overlay: [128, T] 2D Grad-CAM attribution
        """
        result = self.predict(audio_source)

        # Use the highest-scoring chunk for attribution visualization
        chunks, _, _ = self.preprocessor.process(audio_source)
        worst_chunk_idx = int(np.argmax(result.chunk_probabilities))
        target_chunk = chunks[worst_chunk_idx : worst_chunk_idx + 1].to(self.device)

        mel_spec_db, heatmap_overlay, _ = self.explainability_engine.generate_heatmap(
            target_chunk, class_idx=1
        )

        return result, mel_spec_db, heatmap_overlay

