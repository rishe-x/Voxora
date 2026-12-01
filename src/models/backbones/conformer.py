"""
Conformer (Convolutional Transformer) Backbone for Audio Anti-Spoofing.
Combines Macaron-style feed-forward networks, multi-head self-attention,
and depthwise separable convolutions to capture local acoustic anomalies and global context.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeedForwardModule(nn.Module):
    """
    Macaron-style half-step feed-forward network.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.activation = nn.SiLU()
        self.dropout1 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, d_model]
        norm = self.layer_norm(x)
        out = self.linear1(norm)
        out = self.activation(out)
        out = self.dropout1(out)
        out = self.linear2(out)
        out = self.dropout2(out)
        return out


class ConformerConvModule(nn.Module):
    """
    Conformer Convolution Module:
    LayerNorm -> Pointwise Conv -> GLU -> 1D Depthwise Conv -> BatchNorm -> Swish -> Pointwise Conv -> Dropout.
    """

    def __init__(self, d_model: int, kernel_size: int = 31, dropout: float = 0.1):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        self.pointwise_conv1 = nn.Conv1d(d_model, d_model * 2, kernel_size=1)
        self.glu = nn.GLU(dim=1)
        self.depthwise_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            stride=1,
            padding=(kernel_size - 1) // 2,
            groups=d_model,
            bias=False,
        )
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.activation = nn.SiLU()
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, d_model]
        out = self.layer_norm(x)
        out = out.permute(0, 2, 1)  # [B, d_model, T]
        out = self.pointwise_conv1(out)
        out = self.glu(out)
        out = self.depthwise_conv(out)
        out = self.batch_norm(out)
        out = self.activation(out)
        out = self.pointwise_conv2(out)
        out = self.dropout(out)
        out = out.permute(0, 2, 1)  # [B, T, d_model]
        return out


class ConformerBlock(nn.Module):
    """
    Single Conformer block.
    Comprises:
    - 0.5 * FFN
    - Multi-Head Self-Attention
    - Convolution Module
    - 0.5 * FFN
    - LayerNorm
    """

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 4,
        d_ff: int = 1024,
        conv_kernel_size: int = 31,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.ffn1 = FeedForwardModule(d_model, d_ff, dropout)
        self.self_attn_norm = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True
        )
        self.attn_dropout = nn.Dropout(dropout)
        self.conv_module = ConformerConvModule(d_model, kernel_size=conv_kernel_size, dropout=dropout)
        self.ffn2 = FeedForwardModule(d_model, d_ff, dropout)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. First FFN (0.5 scale residual)
        x = x + 0.5 * self.ffn1(x)

        # 2. Multi-Head Self-Attention
        norm_x = self.self_attn_norm(x)
        attn_out, _ = self.self_attn(norm_x, norm_x, norm_x)
        x = x + self.attn_dropout(attn_out)

        # 3. Convolution Module
        x = x + self.conv_module(x)

        # 4. Second FFN (0.5 scale residual)
        x = x + 0.5 * self.ffn2(x)

        # 5. Final LayerNorm
        return self.final_norm(x)


class ConformerBackbone(nn.Module):
    """
    Multi-layer Conformer Backbone for Audio Spoof Detection.
    """

    def __init__(
        self,
        in_dim: int = 1024,
        d_model: int = 256,
        num_blocks: int = 4,
        nhead: int = 4,
        d_ff: int = 1024,
        embedding_dim: int = 128,
        num_classes: int = 2,
    ):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, d_model)
        self.blocks = nn.ModuleList(
            [ConformerBlock(d_model=d_model, nhead=nhead, d_ff=d_ff) for _ in range(num_blocks)]
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc_embed = nn.Linear(d_model, embedding_dim)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, in_dim]
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h)
        # Pool over time
        pooled = self.pool(h.permute(0, 2, 1)).squeeze(-1)  # [B, d_model]
        embed = self.fc_embed(pooled)
        return F.normalize(embed, p=2, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embed = self.extract_embedding(x)
        return self.classifier(embed)

