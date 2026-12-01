"""
LightCNN-29 with Max-Feature-Map (MFM) Activation.
Baseline architecture for ASVspoof logical access detection.
Operates on spectro-temporal features (e.g. LFCC, CQCC, Mel-Spectrogram).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaxFeatureMap2D(nn.Module):
    """
    Max-Feature-Map (MFM) 2D activation:
    Takes 2*C channels and computes elementwise max across halves:
    MFM(x)_k = max(x_k, x_{k + C})
    Acts as a non-linear feature suppression filter.
    """

    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        channels = x.shape[self.dim]
        if channels % 2 != 0:
            raise ValueError(f"Channel dimension ({channels}) must be divisible by 2 for MFM.")
        c = channels // 2
        x1, x2 = torch.split(x, c, dim=self.dim)
        return torch.max(x1, x2)


class MaxFeatureMap1D(nn.Module):
    """
    Max-Feature-Map (MFM) 1D activation for fully-connected layers.
    """

    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = x.shape[self.dim]
        if features % 2 != 0:
            raise ValueError(f"Feature dimension ({features}) must be divisible by 2 for MFM.")
        c = features // 2
        x1, x2 = torch.split(x, c, dim=self.dim)
        return torch.max(x1, x2)


class MFMConv2d(nn.Module):
    """
    2D Convolution followed by Max-Feature-Map activation.
    Expands internal channels to 2 * out_channels before MFM reduction.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels * 2,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=True,
        )
        self.mfm = MaxFeatureMap2D(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mfm(self.conv(x))


class ResBlockMFM(nn.Module):
    """
    Residual Block composed of two MFM convolutions with skip connection.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = MFMConv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.conv2 = MFMConv2d(channels, channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        out = self.conv1(x)
        out = self.conv2(out)
        return out + res


class LightCNN29(nn.Module):
    """
    LightCNN-29 deep neural network architecture.
    29 convolution/residual layers designed for high-resolution spectral anti-spoofing.
    """

    def __init__(
        self,
        in_channels: int = 1,
        embedding_dim: int = 128,
        num_classes: int = 2,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes

        # Layer 1
        self.conv1 = MFMConv2d(in_channels, 48, kernel_size=5, stride=1, padding=2)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2, ceil_mode=True)

        # Block 1 (ResBlock x 1)
        self.block1 = ResBlockMFM(48)
        self.conv2 = MFMConv2d(48, 96, kernel_size=3, stride=1, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2, ceil_mode=True)

        # Block 2 (ResBlock x 2)
        self.block2_1 = ResBlockMFM(96)
        self.block2_2 = ResBlockMFM(96)
        self.conv3 = MFMConv2d(96, 192, kernel_size=3, stride=1, padding=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2, ceil_mode=True)

        # Block 3 (ResBlock x 3)
        self.block3_1 = ResBlockMFM(192)
        self.block3_2 = ResBlockMFM(192)
        self.block3_3 = ResBlockMFM(192)
        self.conv4 = MFMConv2d(192, 128, kernel_size=3, stride=1, padding=1)

        # Block 4 (ResBlock x 4)
        self.block4_1 = ResBlockMFM(128)
        self.block4_2 = ResBlockMFM(128)
        self.block4_3 = ResBlockMFM(128)
        self.block4_4 = ResBlockMFM(128)
        self.conv5 = MFMConv2d(128, 128, kernel_size=3, stride=1, padding=1)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2, ceil_mode=True)

        # Network-in-Network (1x1 conv)
        self.conv6 = MFMConv2d(128, 64, kernel_size=1, stride=1, padding=0)
        self.global_pool = nn.AdaptiveAvgPool2d((4, 4))

        # Fully Connected Embedding Layer
        self.fc1 = nn.Linear(64 * 4 * 4, embedding_dim * 2)
        self.mfm_fc = MaxFeatureMap1D(dim=1)

        # Classifier Head
        self.fc2 = nn.Linear(embedding_dim, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extracts 128-dimensional bottleneck embedding.
        Input: [B, C, F, T]
        Output: [B, embedding_dim]
        """
        if x.ndim == 3:
            x = x.unsqueeze(1)

        x = self.pool1(self.conv1(x))
        x = self.block1(x)
        x = self.pool2(self.conv2(x))

        x = self.block2_1(x)
        x = self.block2_2(x)
        x = self.pool3(self.conv3(x))

        x = self.block3_1(x)
        x = self.block3_2(x)
        x = self.block3_3(x)
        x = self.conv4(x)

        x = self.block4_1(x)
        x = self.block4_2(x)
        x = self.block4_3(x)
        x = self.block4_4(x)
        x = self.pool4(self.conv5(x))

        x = self.conv6(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)

        x = self.mfm_fc(self.fc1(x))
        # L2 normalization for metric learning
        norm_embedding = F.normalize(x, p=2, dim=-1)
        return norm_embedding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns class logits [B, num_classes].
        """
        embedding = self.extract_features(x)
        logits = self.fc2(embedding)
        return logits

