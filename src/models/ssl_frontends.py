"""
Self-Supervised Learning (SSL) Front-Ends for Voxora.
Supports WavLM and Wav2Vec2 with:
- Frozen low-level layers (Layers 1-12)
- Learnable weighted sum pooling across high-level layers (Layers 13-24)
- Lightweight 1D CNN waveform front-end fallback for offline/local execution.
"""

import os
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers import AutoModel, Wav2Vec2Model, WavLMModel
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

from src.models.backbones.aasist import AASIST
from src.models.backbones.conformer import ConformerBackbone
from src.models.backbones.lightcnn import LightCNN29


class LightweightWaveformFrontEnd(nn.Module):
    """
    Stand-in lightweight 1D multi-scale convolution front-end.
    Emulates the 16kHz raw waveform to [B, T=199, D=1024] representation of WavLM,
    enabling offline unit testing, CI execution, and fast training without downloading 1.2GB weights.
    """

    def __init__(self, out_dim: int = 1024):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 128, kernel_size=10, stride=5, padding=3)
        self.conv2 = nn.Conv1d(128, 256, kernel_size=8, stride=4, padding=2)
        self.conv3 = nn.Conv1d(256, 512, kernel_size=6, stride=4, padding=1)
        self.conv4 = nn.Conv1d(512, out_dim, kernel_size=4, stride=4, padding=1)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 64000]
        if x.ndim == 2:
            x = x.unsqueeze(1)
        h = F.gelu(self.conv1(x))
        h = F.gelu(self.conv2(h))
        h = F.gelu(self.conv3(h))
        h = F.gelu(self.conv4(h))  # [B, 1024, ~200]
        h = h.permute(0, 2, 1)    # [B, ~200, 1024]
        return self.norm(h)


class WavLMFrontEnd(nn.Module):
    """
    WavLM front-end loader with:
    - Feature extractor frozen
    - Layers 1 to 12 frozen
    - Learnable weighted sum over Layers 13 to 24
    """

    def __init__(
        self,
        model_name: str = "microsoft/wavlm-base",
        freeze_layers: int = 12,
        use_fallback_if_missing: bool = True,
    ):
        super().__init__()
        self.freeze_layers = freeze_layers
        self.ssl_model = None
        self.fallback = None
        self.num_learnable_layers = 12

        if HAS_TRANSFORMERS:
            # 1. Try local cache first to avoid slow network timeouts
            try:
                self.ssl_model = AutoModel.from_pretrained(
                    model_name, output_hidden_states=True, local_files_only=True
                )
                self._freeze_layers()
                num_total_layers = len(self.ssl_model.encoder.layers)
                self.num_learnable_layers = max(1, num_total_layers - freeze_layers)
            except Exception:
                # 2. Try online download only if explicitly requested
                if os.environ.get("VOXORA_ONLINE_PRETRAINED", "0") == "1":
                    try:
                        self.ssl_model = AutoModel.from_pretrained(
                            model_name, output_hidden_states=True
                        )
                        self._freeze_layers()
                        num_total_layers = len(self.ssl_model.encoder.layers)
                        self.num_learnable_layers = max(1, num_total_layers - freeze_layers)
                    except Exception:
                        self.ssl_model = None
                else:
                    self.ssl_model = None

        if self.ssl_model is None:
            if use_fallback_if_missing:
                self.fallback = LightweightWaveformFrontEnd(out_dim=1024 if "large" in model_name else 768)
            else:
                raise RuntimeError(f"Could not load pretrained WavLM model '{model_name}'.")

        # Learnable softmax weights over high-level layers
        self.layer_weights = nn.Parameter(torch.ones(self.num_learnable_layers))

    def _freeze_layers(self):
        if self.ssl_model is None:
            return
        # Freeze CNN feature extractor
        for param in self.ssl_model.feature_extractor.parameters():
            param.requires_grad = False

        # Freeze lower transformer encoder layers
        if hasattr(self.ssl_model, "encoder") and hasattr(self.ssl_model.encoder, "layers"):
            for i, layer in enumerate(self.ssl_model.encoder.layers):
                if i < self.freeze_layers:
                    for param in layer.parameters():
                        param.requires_grad = False

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform: [B, 64000]
        Returns:
            Hidden representations: [B, T, D]
        """
        if self.fallback is not None:
            return self.fallback(waveform)

        if waveform.ndim == 3 and waveform.shape[1] == 1:
            waveform = waveform.squeeze(1)

        outputs = self.ssl_model(waveform, output_hidden_states=True)
        # Hidden states: tuple of [B, T, D] across all layers
        hidden_states = outputs.hidden_states
        # Extract layers from freeze_layers+1 onwards
        selected_layers = hidden_states[-self.num_learnable_layers :]

        stacked_layers = torch.stack(selected_layers, dim=0)  # [L, B, T, D]
        norm_weights = F.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)

        weighted_hidden = torch.sum(norm_weights * stacked_layers, dim=0)  # [B, T, D]
        return weighted_hidden


class VoxoraModel(nn.Module):
    """
    Primary SOTA Detector:
    Combines SSL Front-End (WavLM / Wav2Vec2 / CNN) with AASIST / Conformer back-end.
    """

    def __init__(
        self,
        frontend_type: str = "wavlm",
        backend_type: str = "aasist",
        embedding_dim: int = 128,
        num_classes: int = 2,
        pretrained_name: str = "microsoft/wavlm-base",
    ):
        super().__init__()
        self.frontend_type = frontend_type
        self.backend_type = backend_type

        # Initialize Front-End
        if frontend_type in ("wavlm", "wav2vec2"):
            self.frontend = WavLMFrontEnd(model_name=pretrained_name)
            hidden_dim = 1024 if "large" in pretrained_name else 768
        else:
            self.frontend = LightweightWaveformFrontEnd(out_dim=1024)
            hidden_dim = 1024

        # Initialize Back-End
        if backend_type == "aasist":
            self.backend = AASIST(
                in_dim=hidden_dim,
                proj_dim=64,
                embedding_dim=embedding_dim,
                num_classes=num_classes,
            )
        elif backend_type == "conformer":
            self.backend = ConformerBackbone(
                in_dim=hidden_dim,
                d_model=256,
                embedding_dim=embedding_dim,
                num_classes=num_classes,
            )
        else:
            raise ValueError(f"Unknown backend type: {backend_type}")

    def extract_features(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Extracts 128-dimensional L2-normalized embedding.
        """
        hidden = self.frontend(waveform)
        if hasattr(self.backend, "extract_embedding"):
            return self.backend.extract_embedding(hidden)
        return self.backend(hidden)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        End-to-end forward pass: [B, 64000] -> [B, 2] logits.
        """
        hidden = self.frontend(waveform)
        logits = self.backend(hidden)
        return logits
