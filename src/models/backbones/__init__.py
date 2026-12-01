"""
Backbone architectures for synthetic audio detection:
- LightCNN-29 with Max-Feature-Map (MFM)
- AASIST Heterogeneous Graph Attention
- Conformer Convolutional Transformer
"""

from src.models.backbones.lightcnn import LightCNN29, MaxFeatureMap2D, MaxFeatureMap1D
from src.models.backbones.aasist import AASIST, GraphAttentionLayer
from src.models.backbones.conformer import ConformerBlock, ConformerBackbone

__all__ = [
    "LightCNN29",
    "MaxFeatureMap2D",
    "MaxFeatureMap1D",
    "AASIST",
    "GraphAttentionLayer",
    "ConformerBlock",
    "ConformerBackbone",
]

