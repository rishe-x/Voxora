"""
FastAPI Production Microservice for Voxora Audio Deepfake Detection.
Provides REST endpoints for single audio inference, batch processing, and forensic Grad-CAM explanation.
"""

import base64
import io
import os
import sys
import tempfile
from pathlib import Path

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Set non-interactive writable cache for matplotlib
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), ".matplotlib"))

from typing import Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pydantic import BaseModel, Field

from src.inference.pipeline import DeepfakeInferencePipeline, InferenceResult

app = FastAPI(
    title="Voxora Deepfake Audio Detector API",
    description="Production REST microservice for detecting audio-based deepfakes and synthetic voices using SSL & Graph Attention.",
    version="1.0.0",
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Singleton pipeline instance
_pipeline: Optional[DeepfakeInferencePipeline] = None


def get_pipeline() -> DeepfakeInferencePipeline:
    global _pipeline
    if _pipeline is None:
        checkpoint = os.environ.get("VOXORA_CHECKPOINT_PATH", None)
        eer_thresh = float(os.environ.get("VOXORA_EER_THRESHOLD", 0.50))
        _pipeline = DeepfakeInferencePipeline(
            checkpoint_path=checkpoint,
            eer_threshold=eer_thresh,
        )
    return _pipeline


# Pydantic Response Schemas
class ForensicResponse(BaseModel):
    prediction: str = Field(..., example="SPOOF")
    verdict: str = Field(..., example="🚨 SYNTHETIC / DEEPFAKE DETECTED")
    confidence: float = Field(..., example=0.984)
    spoof_probability: float = Field(..., example=0.984)
    authentic_probability: float = Field(..., example=0.016)
    eer_calibrated_score: float = Field(..., example=2.45)
    audio_duration_sec: float = Field(..., example=4.12)
    sample_rate: int = Field(..., example=16000)
    chunk_count: int = Field(..., example=2)
    chunk_probabilities: List[float] = Field(..., example=[0.42, 0.984])
    artifacts_detected: List[str] = Field(..., example=["Phase Incoherence > 4kHz", "Missing Spectral Rolloff"])
    forensic_metrics: Dict[str, float] = Field(default_factory=dict)


class ExplainResponse(ForensicResponse):
    spectrogram_heatmap_b64: str = Field(..., description="Base64-encoded PNG of Mel-Spectrogram and Grad-CAM overlay")


class HealthResponse(BaseModel):
    status: str
    version: str
    device: str
    model_loaded: bool


@app.get("/", tags=["System"])
async def root():
    return {
        "service": "Voxora Audio Deepfake Detector",
        "version": "1.0.0",
        "status": "operational",
        "docs_url": "/docs",
    }


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    pipeline = get_pipeline()
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        device=str(pipeline.device),
        model_loaded=pipeline.model is not None,
    )


@app.post(
    "/api/v1/predict",
    response_model=ForensicResponse,
    status_code=status.HTTP_200_OK,
    tags=["Forensic Inference"],
)
async def predict_audio(
    file: UploadFile = File(..., description="Audio file (.wav, .mp3, .flac, .ogg)"),
    strategy: str = Query("max_pool", enum=["max_pool", "top10_percent"]),
):
    """
    Submits an audio file for deepfake countermeasure analysis.
    Returns prediction verdict, calibrated probability, and acoustic artifact analysis.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing audio file.")

    try:
        content = await file.read()
        pipeline = get_pipeline()
        result: InferenceResult = pipeline.predict(
            audio_source=content, aggregation_strategy=strategy
        )
        return ForensicResponse(**result.to_dict())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")


@app.post(
    "/api/v1/explain",
    response_model=ExplainResponse,
    status_code=status.HTTP_200_OK,
    tags=["Explainability"],
)
async def explain_audio(
    file: UploadFile = File(..., description="Audio file for Grad-CAM forensic visualization"),
):
    """
    Analyzes audio and returns attribution heatmap (Grad-CAM) overlaid on the Mel-Spectrogram.
    """
    try:
        content = await file.read()
        pipeline = get_pipeline()
        result, mel_db, heatmap = pipeline.explain(audio_source=content)

        # Render forensic visualization to PNG in-memory
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

        img1 = ax1.imshow(mel_db, aspect="auto", origin="lower", cmap="magma")
        ax1.set_title("Log Mel-Spectrogram (0 - 8 kHz)", fontsize=11, fontweight="bold")
        ax1.set_ylabel("Mel Frequency Bins")
        fig.colorbar(img1, ax=ax1, format="%+2.0f dB")

        img2 = ax2.imshow(heatmap, aspect="auto", origin="lower", cmap="jet", alpha=0.8)
        ax2.set_title("Grad-CAM XAI Heatmap: Suspected Synthetic Vocoder Hotspots", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Time Frames")
        ax2.set_ylabel("Attribution Scale")
        fig.colorbar(img2, ax=ax2)

        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=120)
        plt.close(fig)
        buf.seek(0)
        b64_image = base64.b64encode(buf.read()).decode("utf-8")

        resp_dict = result.to_dict()
        resp_dict["spectrogram_heatmap_b64"] = b64_image
        return ExplainResponse(**resp_dict)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Explainability error: {str(e)}")


@app.post("/api/v1/batch", tags=["Forensic Inference"])
async def batch_predict(
    files: List[UploadFile] = File(..., description="Multiple audio files for bulk screening"),
):
    """
    Performs high-throughput screening across multiple submitted audio files.
    """
    pipeline = get_pipeline()
    results = []
    for f in files:
        try:
            content = await f.read()
            res = pipeline.predict(content)
            results.append({"filename": f.filename, "status": "success", "result": res.to_dict()})
        except Exception as e:
            results.append({"filename": f.filename, "status": "error", "error": str(e)})

    return {"count": len(results), "items": results}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
