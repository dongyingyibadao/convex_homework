"""BOS-aligned training batches with original labels and separate attention segments.

Document selection follows the ANVIL2 loader in Modded-NanoGPT commit
4f5270e5753b432a10d012bef3b2c4ca2d933707. The MIT license is included.
"""

from typing import NamedTuple

import numpy as np
import torch


class PrefixBatch(NamedTuple):
    inputs: torch.Tensor
    targets: torch.Tensor
    source_spans: list[dict]
    document_offsets: list[int]
    attention_offsets: list[int]
    max_attention_length: int


class BOSPrefixStream:
    def __init__(self, files, read_tokens, rank, world, device, eos, attention_cap):
        self.files = files
        self.read_tokens = read_tokens
        self.rank = rank
        self.world = world
        self.device = device
        self.eos = eos
        self.attention_cap = attention_cap
        self.shard_index = 0
        self.epoch = 0
        self._open_shard()

    def _open_shard(self):
        self.path = self.files[self.shard_index]
        self.source = self.read_tokens(self.path)
        self.starts = np.append(np.flatnonzero(self.source == self.eos), len(self.source))
        self.next_document = 0

    def _advance_shard(self):
        self.shard_index = (self.shard_index + 1) % len(self.files)
        self.epoch += int(self.shard_index == 0)
        self._open_shard()

    def _plan_batch(self, local_targets, prefix_cap):
        """Plan all ranks before committing the document cursor."""
        index = self.next_document
        spans = []
        for rank in range(self.world):
            # ANVIL2 reserves a lookahead position for each rank.
            remaining = local_targets + 1
            while remaining:
                if index + 1 == len(self.starts):
                    return None
                start = int(self.starts[index])
                stop = min(int(self.starts[index + 1]), start + prefix_cap, start + remaining)
                if rank == self.rank:
                    spans.append((start, stop))
                remaining -= stop - start
                index += 1
        start, stop = spans.pop()
        if stop - start > 1:
            spans.append((start, stop - 1))
        return index, spans

    def next(self, local_targets, prefix_cap):
        if min(local_targets, prefix_cap, self.attention_cap) < 1:
            raise ValueError("Target counts and document limits must be positive")
        plan = self._plan_batch(local_targets, prefix_cap)
        for _ in self.files:
            if plan is not None:
                break
            self._advance_shard()
            plan = self._plan_batch(local_targets, prefix_cap)
        if plan is None:
            raise ValueError("No training shard fits a full distributed BOS-prefix microbatch")
        self.next_document, spans = plan

        tokens = np.empty((2, 1, local_targets), dtype=np.int64)
        source_spans = []
        document_offsets = [0]
        attention_offsets = [0]
        for start, stop in spans:
            out_start = document_offsets[-1]
            out_stop = out_start + stop - start
            tokens[0, 0, out_start:out_stop] = self.source[start:stop]
            tokens[1, 0, out_start:out_stop] = self.source[start + 1:stop + 1]
            source_spans.append({"shard": self.path.name, "epoch": self.epoch, "start": start, "stop": stop})
            document_offsets.append(out_stop)
            attention_offsets.extend(range(out_start + self.attention_cap, out_stop, self.attention_cap))
            attention_offsets.append(out_stop)
        assert document_offsets[-1] == local_targets
        inputs, targets = torch.from_numpy(tokens).to(self.device).unbind()
        max_length = max(b - a for a, b in zip(attention_offsets, attention_offsets[1:]))
        return PrefixBatch(inputs, targets, source_spans, document_offsets, attention_offsets, max_length)
