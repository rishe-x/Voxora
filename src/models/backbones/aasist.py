"""
AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks.
Implements Heterogeneous Graph Attention with Spectral Graph, Temporal Graph,
Graph Fusion, and Readout Pooling.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphAttentionLayer(nn.Module):
    """
    Graph Attention Network (GAT) layer with self-attention mechanism.
    Operates on dense node representations [B, N, D_in] -> [B, N, D_out].
    """

    def __init__(self, in_features: int, out_features: int, alpha: float = 0.2, dropout: float = 0.1):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.alpha = alpha

        self.W = nn.Linear(in_features, out_features, bias=False)
        self.a = nn.Parameter(torch.empty(size=(2 * out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

        self.leaky_relu = nn.LeakyReLU(self.alpha)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, adj_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            h: [B, N, in_features] Node feature matrix
            adj_mask: Optional [B, N, N] adjacency or attention mask
        Returns:
            [B, N, out_features]
        """
        B, N, _ = h.shape
        Wh = self.W(h)  # [B, N, out_features]

        # Self-attention score computation
        # Broadcast concatenation of all pairs (i, j): [B, N, N, 2*out_features]
        Wh1 = Wh.unsqueeze(2).repeat(1, 1, N, 1)
        Wh2 = Wh.unsqueeze(1).repeat(1, N, 1, 1)
        all_pairs = torch.cat([Wh1, Wh2], dim=-1)

        # e_ij = LeakyReLU(a^T [Wh_i || Wh_j])
        e = self.leaky_relu(torch.matmul(all_pairs, self.a).squeeze(-1))  # [B, N, N]

        if adj_mask is not None:
            e = e.masked_fill(adj_mask == 0, -1e9)

        attention = F.softmax(e, dim=-1)
        attention = self.dropout(attention)

        # Aggregated representation: [B, N, out_features]
        h_prime = torch.matmul(attention, Wh)
        return F.elu(h_prime)


class SpectralGraphModule(nn.Module):
    """
    Spectral Graph: Nodes represent frequency sub-bands;
    Edges capture harmonic relationships across octaves.
    """

    def __init__(self, in_channels: int = 64, node_dim: int = 64, num_subbands: int = 16):
        super().__init__()
        self.num_subbands = num_subbands
        self.proj = nn.Linear(in_channels, node_dim)
        self.gat = GraphAttentionLayer(node_dim, node_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, D, F, T] Feature map from front-end
        Returns:
            Spectral node embeddings: [B, num_subbands, node_dim]
        """
        B, D, F_dim, T = x.shape
        # Pool across time to isolate frequency characteristics
        spec_nodes = torch.mean(x, dim=-1)  # [B, D, F_dim]
        spec_nodes = F.adaptive_avg_pool1d(spec_nodes, self.num_subbands)  # [B, D, num_subbands]
        spec_nodes = spec_nodes.permute(0, 2, 1)  # [B, num_subbands, D]

        h = self.proj(spec_nodes)
        h_out = self.gat(h)
        return h_out


class TemporalGraphModule(nn.Module):
    """
    Temporal Graph: Nodes represent time frames;
    Edges detect unnatural silence-to-speech transitions and vocoder splices.
    """

    def __init__(self, in_channels: int = 64, node_dim: int = 64, num_time_nodes: int = 32):
        super().__init__()
        self.num_time_nodes = num_time_nodes
        self.proj = nn.Linear(in_channels, node_dim)
        self.gat = GraphAttentionLayer(node_dim, node_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, D, F, T] Feature map from front-end
        Returns:
            Temporal node embeddings: [B, num_time_nodes, node_dim]
        """
        B, D, F_dim, T = x.shape
        # Pool across frequency to isolate temporal transitions
        temp_nodes = torch.mean(x, dim=2)  # [B, D, T]
        temp_nodes = F.adaptive_avg_pool1d(temp_nodes, self.num_time_nodes)  # [B, D, num_time_nodes]
        temp_nodes = temp_nodes.permute(0, 2, 1)  # [B, num_time_nodes, D]

        h = self.proj(temp_nodes)
        h_out = self.gat(h)
        return h_out


class HeterogeneousGraphFusion(nn.Module):
    """
    Heterogeneous Graph Attention Module:
    Fuses spectral graph nodes and temporal graph nodes via cross-attention.
    """

    def __init__(self, node_dim: int = 64):
        super().__init__()
        self.cross_gat = GraphAttentionLayer(node_dim, node_dim)
        self.norm = nn.LayerNorm(node_dim)

    def forward(self, spec_nodes: torch.Tensor, temp_nodes: torch.Tensor) -> torch.Tensor:
        """
        Args:
            spec_nodes: [B, N_s, D]
            temp_nodes: [B, N_t, D]
        Returns:
            Fused graph nodes: [B, N_s + N_t, D]
        """
        combined = torch.cat([spec_nodes, temp_nodes], dim=1)  # [B, N_s + N_t, D]
        fused = self.cross_gat(combined)
        return self.norm(combined + fused)


class AASIST(nn.Module):
    """
    Complete AASIST Back-End Network.
    Maps raw audio hidden representations (from WavLM / Wav2Vec2 or 1D Conv front-end)
    to a 128-dimensional embedding and classification logits.
    """

    def __init__(
        self,
        in_dim: int = 1024,
        proj_dim: int = 64,
        embedding_dim: int = 128,
        num_classes: int = 2,
        num_subbands: int = 16,
        num_time_nodes: int = 32,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes

        # Initial 1D/2D projection
        self.conv_in = nn.Sequential(
            nn.Conv1d(in_dim, proj_dim * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(proj_dim * 2),
            nn.GELU(),
            nn.Conv1d(proj_dim * 2, proj_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(proj_dim),
            nn.GELU(),
        )

        # Graph modules
        self.spectral_graph = SpectralGraphModule(
            in_channels=proj_dim, node_dim=proj_dim, num_subbands=num_subbands
        )
        self.temporal_graph = TemporalGraphModule(
            in_channels=proj_dim, node_dim=proj_dim, num_time_nodes=num_time_nodes
        )
        self.hetero_fusion = HeterogeneousGraphFusion(node_dim=proj_dim)

        # Readout Pooling: maps graph nodes to compact vector
        self.readout_fc = nn.Sequential(
            nn.Linear(proj_dim * 2, embedding_dim),
            nn.GELU(),
            nn.Dropout(0.2),
        )

        # Classifier Head
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def extract_embedding(self, hidden_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_features: [B, T, D] or [B, D, T]
        Returns:
            Normalized 128-d embedding: [B, embedding_dim]
        """
        # Ensure shape [B, D, T]
        if hidden_features.ndim == 3 and hidden_features.shape[1] != self.conv_in[0].in_channels:
            if hidden_features.shape[-1] == self.conv_in[0].in_channels:
                hidden_features = hidden_features.permute(0, 2, 1)

        B, D, T = hidden_features.shape
        feat = self.conv_in(hidden_features)  # [B, proj_dim, T]

        # Reshape into pseudo 4D tensor for spectro-temporal graph extraction: [B, proj_dim, F, T_sub]
        feat_4d = feat.unsqueeze(2)  # [B, proj_dim, 1, T]

        spec_nodes = self.spectral_graph(feat_4d)  # [B, N_s, proj_dim]
        temp_nodes = self.temporal_graph(feat_4d)  # [B, N_t, proj_dim]

        fused_nodes = self.hetero_fusion(spec_nodes, temp_nodes)  # [B, N_s + N_t, proj_dim]

        # Readout: Graph Max-Pooling + Graph Mean-Pooling
        max_pool = torch.max(fused_nodes, dim=1).values
        mean_pool = torch.mean(fused_nodes, dim=1)
        pooled = torch.cat([max_pool, mean_pool], dim=-1)  # [B, proj_dim * 2]

        embedding = self.readout_fc(pooled)  # [B, embedding_dim]
        return F.normalize(embedding, p=2, dim=-1)

    def forward(self, hidden_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_features: [B, T, 1024]
        Returns:
            logits: [B, num_classes]
        """
        embedding = self.extract_embedding(hidden_features)
        logits = self.classifier(embedding)
        return logits

