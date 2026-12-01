"""
Loss functions for synthetic audio detection:
- Additive Margin Softmax (AM-Softmax)
- Focal Loss
- Supervised Contrastive Loss (SupCon)
- Combined Voxora Loss
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class AMSoftmaxLoss(nn.Module):
    """
    Additive Margin Softmax (AM-Softmax) Loss.
    Enforces tight intra-class compactness for authentic human speech,
    pushing spoofing attacks into open-set outlier space.

    L_AM = - (1/N) * sum_i log( e^{s*(cos(theta_yi) - m)} / (e^{s*(cos(theta_yi) - m)} + sum_{j!=yi} e^{s*cos(theta_j)}) )
    """

    def __init__(
        self,
        in_features: int = 128,
        num_classes: int = 2,
        scale: float = 30.0,
        margin: float = 0.35,
    ):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.scale = scale
        self.margin = margin

        # Weight vector W for each class
        self.W = nn.Parameter(torch.randn(in_features, num_classes))
        nn.init.xavier_uniform_(self.W)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embeddings: [B, in_features] L2-normalized feature vectors
            labels: [B] ground truth class indices (0: bonafide, 1: spoof)
        Returns:
            Scalar AM-Softmax loss
        """
        # Normalize weights and embeddings
        norm_W = F.normalize(self.W, p=2, dim=0)
        norm_x = F.normalize(embeddings, p=2, dim=-1)

        # Cosine similarity: cos(theta) = x * W
        cos_theta = torch.matmul(norm_x, norm_W)  # [B, num_classes]
        cos_theta = torch.clamp(cos_theta, -1.0 + 1e-7, 1.0 - 1e-7)

        # Apply additive margin to target class
        one_hot = F.one_hot(labels, num_classes=self.num_classes).float()
        margin_cos_theta = cos_theta - one_hot * self.margin

        # Scaled logits
        scaled_logits = self.scale * margin_cos_theta
        loss = F.cross_entropy(scaled_logits, labels)
        return loss


class FocalLoss(nn.Module):
    """
    Focal Loss to focus gradient on hard, ambiguous spoof samples:
    FL(p_t) = - alpha_t * (1 - p_t)^gamma * log(p_t)
    """

    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # logits: [B, C], labels: [B]
        ce_loss = F.cross_entropy(logits, labels, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = ((1.0 - pt) ** self.gamma) * ce_loss

        if self.alpha is not None:
            if self.alpha.device != logits.device:
                self.alpha = self.alpha.to(logits.device)
            alpha_t = self.alpha[labels]
            focal_loss = alpha_t * focal_loss

        if self.reduction == "mean":
            return torch.mean(focal_loss)
        elif self.reduction == "sum":
            return torch.sum(focal_loss)
        return focal_loss


class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss (Khosla et al.).
    Pulls embeddings belonging to the same class (especially bonafide speech) together,
    while pushing apart bonafide and spoof clusters in embedding space.
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: [B, D] L2-normalized embeddings
            labels: [B]
        """
        device = features.device
        B = features.shape[0]
        if B <= 1:
            return torch.tensor(0.0, device=device, requires_grad=True)

        features = F.normalize(features, p=2, dim=1)
        sim_matrix = torch.matmul(features, features.T) / self.temperature

        # For numerical stability
        logits_max, _ = torch.max(sim_matrix, dim=1, keepdim=True)
        logits = sim_matrix - logits_max.detach()

        # Mask of same-class pairs excluding self
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)
        logits_mask = torch.scatter(
            torch.ones_like(mask), 1, torch.arange(B).view(-1, 1).to(device), 0
        )
        mask = mask * logits_mask

        # Compute log-probability
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-8)

        # Mean over positive pairs
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-8)
        loss = -mean_log_prob_pos
        return loss.mean()


class VoxoraLoss(nn.Module):
    """
    Combined production objective:
    L_total = L_AM + 0.1 * L_SupCon
    """

    def __init__(
        self,
        in_features: int = 128,
        num_classes: int = 2,
        scale: float = 30.0,
        margin: float = 0.35,
        supcon_weight: float = 0.1,
        temperature: float = 0.07,
    ):
        super().__init__()
        self.am_softmax = AMSoftmaxLoss(
            in_features=in_features,
            num_classes=num_classes,
            scale=scale,
            margin=margin,
        )
        self.supcon = SupConLoss(temperature=temperature)
        self.supcon_weight = supcon_weight

    def forward(
        self, embeddings: torch.Tensor, labels: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        am_loss = self.am_softmax(embeddings, labels)
        sc_loss = self.supcon(embeddings, labels)
        total_loss = am_loss + self.supcon_weight * sc_loss
        return total_loss, am_loss, sc_loss
