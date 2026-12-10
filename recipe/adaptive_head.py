"""Normalized hierarchical softmax using the model's tied token weights."""

import hashlib
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Route(NamedTuple):
    root_targets: torch.Tensor
    tail_rows: torch.Tensor
    tail_targets: torch.Tensor
    sizes: tuple[int, ...]


def token_frequencies(training_tokens, vocab_size):
    counts = np.zeros(vocab_size, dtype=np.int64)
    chunk_size = 4_194_304
    for start in range(0, len(training_tokens), chunk_size):
        counts += np.bincount(training_tokens[start:start + chunk_size], minlength=vocab_size)
    order = np.lexsort((np.arange(vocab_size), -counts))
    return counts, order


class AdaptiveHead(nn.Module):
    def __init__(self, vocab_size, width, cutoffs):
        super().__init__()
        self.cutoffs = tuple(cutoffs)
        if (not self.cutoffs or any(type(c) is not int or not 0 < c < vocab_size for c in self.cutoffs)
                or tuple(sorted(set(self.cutoffs))) != self.cutoffs):
            raise ValueError("Adaptive head cutoffs must increase strictly inside the vocabulary")
        self.groups = (self.cutoffs[0], *(hi - lo for lo, hi in zip(self.cutoffs, (*self.cutoffs[1:], vocab_size))))
        self.gates = nn.Parameter(torch.zeros(len(self.cutoffs), width))
        self.register_buffer("gate_bias", torch.zeros(len(self.cutoffs), dtype=torch.float32))
        self.register_buffer("group_boundaries", torch.tensor(self.cutoffs, dtype=torch.long))
        self.register_buffer("group_numbers", torch.arange(1, len(self.cutoffs) + 1))
        self.register_buffer("ordered_ids", torch.arange(vocab_size))
        self.register_buffer("id_to_rank", torch.arange(vocab_size))

    @torch.no_grad()
    def set_frequencies(self, training_tokens):
        counts, order = token_frequencies(training_tokens, self.ordered_ids.numel())
        ranked_counts = counts[order]
        shortlist_average = ranked_counts[:self.cutoffs[0]].mean()
        tail_mass = np.add.reduceat(ranked_counts, self.cutoffs)
        # With zero gate weights, the root starts near the empirical cluster mass.
        bias = np.log((tail_mass + 1.0) / (shortlist_average + 1.0)).astype(np.float32)
        self.ordered_ids.copy_(torch.from_numpy(order))
        self.id_to_rank.copy_(torch.from_numpy(np.argsort(order)))
        self.gate_bias.copy_(torch.from_numpy(bias))
        return {"tokens": len(training_tokens), "order_sha256": hashlib.sha256(order.astype("<i8")).hexdigest()}

    def route(self, targets):
        ranked = self.id_to_rank[targets.reshape(-1)]
        group = torch.bucketize(ranked, self.group_boundaries, right=True)
        root_targets = torch.where(group == 0, ranked, self.cutoffs[0] + group - 1)
        sorted_groups, permutation = group.sort(stable=True)
        # One small host read fixes the real GEMM row counts before the backbone starts.
        offsets = torch.searchsorted(sorted_groups, self.group_numbers).tolist()
        tail_rows = permutation[offsets[0]:]
        tail_targets = ranked.index_select(0, tail_rows)
        sizes = tuple(hi - lo for lo, hi in zip(offsets, (*offsets[1:], ranked.numel())))
        return Route(root_targets, tail_rows, tail_targets, sizes)

    def projection_weights(self, tied_weight):
        common, *tails = tied_weight.bfloat16().index_select(0, self.ordered_ids).split(self.groups)
        return (torch.cat((common, self.gates.bfloat16()), dim=0), *tails)

    def loss(self, hidden, tied_weight, route, *, prepared_weights=None):
        from pointer_head import per_target

        hidden = hidden.reshape(-1, hidden.size(-1))
        root, *tails = self.projection_weights(tied_weight) if prepared_weights is None else prepared_weights
        reduction = torch.float32 if self.training else torch.float64
        root_loss = per_target(hidden, root, route.root_targets, False, softcap=True, tail_bias=self.gate_bias)
        total = root_loss.sum(dtype=reduction)
        tail_hidden = hidden.index_select(0, route.tail_rows).split(route.sizes)
        tail_targets = route.tail_targets.split(route.sizes)
        for x, y, w, start in zip(tail_hidden, tail_targets, tails, self.cutoffs, strict=True):
            if x.size(0):
                conditional = per_target(x, w, y - start, False, softcap=True)
                total = total + conditional.sum(dtype=reduction)
        return total / route.root_targets.numel()

    def full_log_probs(self, hidden, tied_weight):
        from model import softcap

        root_weight, *tail_weights = self.projection_weights(tied_weight)
        hidden = hidden.bfloat16()
        common_width = self.cutoffs[0]
        root_scores = softcap(F.linear(hidden, root_weight))
        common_scores, gate_scores = root_scores.split((common_width, len(self.cutoffs)), dim=-1)
        root_logp = F.log_softmax(torch.cat((common_scores, gate_scores + self.gate_bias), dim=-1), dim=-1)
        full = [root_logp[..., :common_width]]
        for i, weight in enumerate(tail_weights):
            scores = softcap(F.linear(hidden, weight))
            full.append(F.log_softmax(scores, dim=-1) + root_logp[..., common_width + i:common_width + i + 1])
        return torch.cat(full, dim=-1).index_select(-1, self.id_to_rank)
