"""
Interactive Gradio 4.x Forensic Dashboard for Voxora.
Provides real-time audio playback, Mel-Spectrogram visualization,
Grad-CAM vocoder anomaly localization, and calibrated deepfake verdicts.
"""

import os
import sys
import tempfile
from pathlib import Path

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), ".matplotlib"))

# Matplotlib headless backend
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import gradio as gr
    HAS_GRADIO = True
except ImportError:
    HAS_GRADIO = False

from src.inference.pipeline import DeepfakeInferencePipeline


def create_demo(pipeline: DeepfakeInferencePipeline = None):
    if not HAS_GRADIO:
        print("[!] gradio is not installed. Run 'pip install gradio' to launch the web dashboard.")
        return None

    if pipeline is None:
        checkpoint = os.environ.get("VOXORA_CHECKPOINT_PATH", None)
        eer_thresh = float(os.environ.get("VOXORA_EER_THRESHOLD", 0.50))
        pipeline = DeepfakeInferencePipeline(
            checkpoint_path=checkpoint, eer_threshold=eer_thresh
        )

    def analyze_audio(file_path):
        if file_path is None:
            return {"error": "Please upload or record an audio file."}, None

        try:
            # Run inference and explainability
            result, mel_db, heatmap = pipeline.explain(file_path)

            # Generate dual-panel forensic figure
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

            img1 = ax1.imshow(mel_db, aspect="auto", origin="lower", cmap="magma")
            ax1.set_title("Log Mel-Spectrogram (0 - 8 kHz)", fontsize=11, fontweight="bold")
            ax1.set_ylabel("Mel Frequency Bins")
            fig.colorbar(img1, ax=ax1, format="%+2.0f dB")

            img2 = ax2.imshow(
                heatmap, aspect="auto", origin="lower", cmap="jet", alpha=0.8
            )
            ax2.set_title(
                "Grad-CAM XAI Heatmap: Suspected Synthetic Vocoder Hotspots",
                fontsize=11,
                fontweight="bold",
            )
            ax2.set_xlabel("Time Frames")
            ax2.set_ylabel("Attribution Scale")
            fig.colorbar(img2, ax=ax2)

            plt.tight_layout()

            # Structured report for JSON display
            report = {
                "Forensic Status": result.verdict,
                "Prediction": result.prediction,
                "Confidence": f"{result.confidence * 100:.2f}%",
                "Spoof Probability": f"{result.spoof_probability * 100:.2f}%",
                "Authentic Probability": f"{result.authentic_probability * 100:.2f}%",
                "Calibrated Score (log-odds)": result.eer_calibrated_score,
                "Audio Duration": f"{result.audio_duration_sec:.2f} seconds",
                "Sample Rate": f"{result.sample_rate} Hz",
                "Processed Chunks (4.0s)": result.chunk_count,
                "Chunk Probabilities": result.chunk_probabilities,
                "Forensic Anomalies": result.artifacts_detected,
                "Acoustic Metrics": result.forensic_metrics,
            }

            return report, fig

        except Exception as e:
            return {"error": f"Analysis failed: {str(e)}"}, None

    custom_css = """
    #verdict_box { font-family: 'Courier New', monospace; font-size: 14px; background: #0f172a; }
    .gradio-container { max-width: 1100px !important; margin: auto; }
    """

    with gr.Blocks(theme=gr.themes.Soft(), css=custom_css) as demo:
        gr.Markdown(
            """
            # 🎙️ Voxora: Audio Deepfake & Synthetic Voice Forensic Suite
            ### Production-grade Deepfake Audio Detection using Self-Supervised Learning (WavLM) & Spectro-Temporal Graph Attention (AASIST).
            """
        )

        with gr.Row():
            with gr.Column(scale=4):
                audio_input = gr.Audio(
                    sources=["upload", "microphone"],
                    type="filepath",
                    label="Input Audio Stream (.wav, .mp3, .flac)",
                )
                submit_btn = gr.Button("Analyze Audio Forensics", variant="primary")

            with gr.Column(scale=6):
                verdict_output = gr.JSON(label="Forensic Verdict & Metrics", elem_id="verdict_box")

        with gr.Row():
            spectrogram_plot = gr.Plot(label="Time-Frequency Spectral Attribution (Grad-CAM)")

        submit_btn.click(
            fn=analyze_audio,
            inputs=[audio_input],
            outputs=[verdict_output, spectrogram_plot],
        )

    return demo


if __name__ == "__main__":
    demo = create_demo()
    if demo is not None:
        demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
    else:
        print("Gradio not installed. You can test the REST API via 'python -m app.main'.")
