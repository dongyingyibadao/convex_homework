"""Sample negatives from the complement of this microbatch's target classes."""
from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class SampledVocabulary:
    ids: torch.Tensor
    local_targets: torch.Tensor
    positive_count: int
    log_negative_weight: float


def sampling_generator(device, seed, rank):
    # Keep the per-rank sampling stream separate from model initialization.
    sampling_seed = (seed + 0x9E3779B9 * (rank + 1)) % (1 << 64)
    return torch.Generator(device=device).manual_seed(sampling_seed)


def sample_vocabulary(targets, vocab_size, negative_count, generator, *, total_candidates=0, correct_negatives=True):
    """Keep every target class and sample from its complement, or return None for full CE."""
    if total_candidates < 0 or (total_candidates and negative_count != 0):
        raise ValueError("A total candidate count requires a nonnegative count and zero fixed negatives")
    if not total_candidates and negative_count < 1:
        raise ValueError("Sampling requires a positive negative count")
    positives, local_targets = targets.reshape(-1).unique(sorted=True, return_inverse=True)
    positive_count = positives.numel()
    complement_size = vocab_size - positive_count
    if total_candidates:
        negative_count = total_candidates - positive_count
    if not 0 < negative_count < complement_size:
        return None

    # A positive at ID p and index i has p-i complement IDs before it.
    # Shift each sampled complement index past the positives that precede it.
    ordinals = torch.randperm(complement_size, device=targets.device, generator=generator)[:negative_count]
    gaps = positives - torch.arange(positive_count, device=targets.device)
    negative_ids = ordinals + torch.searchsorted(gaps, ordinals, right=True)
    return SampledVocabulary(
        torch.cat((positives, negative_ids)), local_targets, positive_count,
        math.log(complement_size / negative_count) if correct_negatives else 0.0,
    )
