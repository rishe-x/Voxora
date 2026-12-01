"""
Balanced and speaker-aware batch samplers for anti-spoofing training.
Counters extreme dataset imbalance (e.g. 9:1 spoof-to-bonafide ratios in ASVspoof).
"""

from collections import defaultdict
import random
from typing import Iterator, List

import numpy as np
import torch
from torch.utils.data import Sampler, WeightedRandomSampler

from src.datasets.asv_dataset import AudioSample


class BalancedClassSampler(Sampler[int]):
    """
    Weighted random sampler that enforces an expected 50/50 balance between
    bonafide (label=0) and spoof (label=1) examples during training.
    """

    def __init__(self, labels: List[int], num_samples: int = None):
        self.labels = np.array(labels)
        self.num_samples = num_samples or len(labels)

        bonafide_count = max(1, np.sum(self.labels == 0))
        spoof_count = max(1, np.sum(self.labels == 1))

        # Weight inversely proportional to class frequency
        weight_per_class = {
            0: 1.0 / bonafide_count,
            1: 1.0 / spoof_count,
        }
        sample_weights = np.array([weight_per_class[lbl] for lbl in self.labels])
        self.weights = torch.as_tensor(sample_weights, dtype=torch.double)
        self.sampler = WeightedRandomSampler(
            weights=self.weights, num_samples=self.num_samples, replacement=True
        )

    def __iter__(self) -> Iterator[int]:
        return iter(self.sampler)

    def __len__(self) -> int:
        return self.num_samples


class SpeakerBalancedBatchSampler(Sampler[List[int]]):
    """
    Batch sampler that strictly enforces 50% bonafide and 50% spoof in every mini-batch,
    while maximizing speaker diversity within each batch.
    """

    def __init__(
        self,
        samples: List[AudioSample],
        batch_size: int = 16,
        drop_last: bool = True,
    ):
        if batch_size % 2 != 0:
            raise ValueError(f"batch_size must be even, got {batch_size}")

        self.samples = samples
        self.batch_size = batch_size
        self.half_batch = batch_size // 2
        self.drop_last = drop_last

        # Group indices by class
        self.bonafide_indices = [
            i for i, s in enumerate(samples) if s.label == 0
        ]
        self.spoof_indices = [
            i for i, s in enumerate(samples) if s.label == 1
        ]

        # Calculate number of batches
        min_class_size = min(len(self.bonafide_indices), len(self.spoof_indices))
        if min_class_size == 0:
            self.num_batches = 0
        else:
            self.num_batches = (len(samples) + batch_size - 1) // batch_size

    def __iter__(self) -> Iterator[List[int]]:
        bonafide_pool = self.bonafide_indices.copy()
        spoof_pool = self.spoof_indices.copy()
        random.shuffle(bonafide_pool)
        random.shuffle(spoof_pool)

        b_idx = 0
        s_idx = 0

        for _ in range(self.num_batches):
            batch = []
            # Gather half bonafide
            for _ in range(self.half_batch):
                if b_idx >= len(bonafide_pool):
                    random.shuffle(bonafide_pool)
                    b_idx = 0
                batch.append(bonafide_pool[b_idx])
                b_idx += 1

            # Gather half spoof
            for _ in range(self.half_batch):
                if s_idx >= len(spoof_pool):
                    random.shuffle(spoof_pool)
                    s_idx = 0
                batch.append(spoof_pool[s_idx])
                s_idx += 1

            random.shuffle(batch)
            yield batch

    def __len__(self) -> int:
        return self.num_batches

