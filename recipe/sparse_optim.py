"""Replicated sparse lexical tables, communicating only their observed rows."""
import math

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def _pack_rows(payload, rows, values, width, wire_dtype):
    local_count = rows.numel()
    payload[:local_count, 0].copy_(rows)
    packed_values = payload[:local_count, 1:].view(wire_dtype)
    packed_values[:, :width].copy_(values)
    packed_values[:, width:].zero_()
    payload[local_count:].zero_()


def _mean_rows(rows, values, shape, world):
    sums = torch.sparse_coo_tensor(rows.unsqueeze(0), values, shape).coalesce()
    return sums.indices()[0], sums.values().div_(world)


def gather_rows(rows, values, shape, use_bf16=True, packed=False):
    """Average coalesced row gradients, treating a missing rank contribution as zero."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return rows, values.float()
    world = dist.get_world_size()
    size = rows.new_tensor([rows.numel()])
    all_sizes = rows.new_empty(world)
    dist.all_gather_into_tensor(all_sizes, size)
    counts = all_sizes.tolist()
    capacity = max(counts)
    if not capacity:
        return rows, values.float()

    def gather_padded(x):
        padded = x.new_zeros((capacity, *x.shape[1:]))
        padded[:x.size(0)].copy_(x)
        gathered = x.new_empty((world * capacity, *x.shape[1:]))
        dist.all_gather_into_tensor(gathered, padded)
        by_rank = gathered.view(world, capacity, *x.shape[1:])
        return torch.cat([by_rank[i, :count] for i, count in enumerate(counts)])

    if packed:
        # One collective transports int32 row IDs and BF16 or FP32 values.
        # The BF16 layout has an extra padding element if the width is odd.
        width = shape[1]
        if shape[0] > torch.iinfo(torch.int32).max + 1:
            raise ValueError("Packed IDs require at most 2**31 rows")
        wire_dtype = torch.bfloat16 if use_bf16 else torch.float32
        value_words = (width + 1) // 2 if use_bf16 else width
        payload = rows.new_empty((capacity, 1 + value_words), dtype=torch.int32)
        _pack_rows(payload, rows, values, width, wire_dtype)
        gathered = payload.new_empty((world * capacity, payload.size(1)))
        dist.all_gather_into_tensor(gathered, payload)
        if any(count != capacity for count in counts):
            gathered = torch.cat([
                gathered[rank * capacity : rank * capacity + count]
                for rank, count in enumerate(counts)
            ])
        gathered_rows = gathered[:, 0].long()
        gathered_values = gathered[:, 1:].view(wire_dtype)[:, :width].float().contiguous()
    else:
        gathered_rows = gather_padded(rows)
        wire_values = values.bfloat16() if use_bf16 else values.float()
        gathered_values = gather_padded(wire_values).float()
    return _mean_rows(gathered_rows, gathered_values, shape, world)


def gather_many_rows(records, use_bf16=True):
    """Synchronize every lexical table with one size and one packed data collective."""
    records = list(records)
    if not dist.is_initialized() or dist.get_world_size() == 1:
        yield from ((rows, values.float()) for rows, values, _ in records)
        return
    if not records:
        return
    world = dist.get_world_size()
    exemplar = records[0][0]
    local_counts = exemplar.new_tensor([rows.numel() for rows, _, _ in records])
    all_counts = exemplar.new_empty(world * len(records))
    dist.all_gather_into_tensor(all_counts, local_counts)
    rank_counts = all_counts.view(world, len(records)).tolist()
    wire_dtype = torch.bfloat16 if use_bf16 else torch.float32

    layouts = []
    offset = 0
    for index, (_, _, shape) in enumerate(records):
        if shape[0] > torch.iinfo(torch.int32).max + 1:
            raise ValueError("Packed IDs require at most 2**31 rows")
        counts = [row[index] for row in rank_counts]
        capacity = max(counts)
        width = shape[1]
        record_words = 1 + ((width + 1) // 2 if use_bf16 else width)
        words = capacity * record_words
        layouts.append((offset, words, capacity, record_words, counts))
        offset += words
    if offset == 0:
        yield from ((rows, values.float()) for rows, values, _ in records)
        return

    payload = exemplar.new_empty(offset, dtype=torch.int32)
    for (rows, values, shape), (start, words, capacity, record_words, _) in zip(records, layouts):
        section = payload[start:start + words].view(capacity, record_words)
        _pack_rows(section, rows, values, shape[1], wire_dtype)
    received = payload.new_empty(world * payload.numel())
    dist.all_gather_into_tensor(received, payload)
    received = received.view(world, payload.numel())
    for (rows, values, shape), (start, words, capacity, record_words, counts) in zip(records, layouts):
        if capacity == 0:
            yield rows, values.float()
            continue
        sections = received[:, start:start + words].view(world, capacity, record_words)
        gathered = torch.cat([sections[rank, :count] for rank, count in enumerate(counts)])
        gathered_rows = gathered[:, 0].long()
        gathered_values = gathered[:, 1:].view(wire_dtype)[:, :shape[1]].float().contiguous()
        yield _mean_rows(gathered_rows, gathered_values, shape, world)


def update_rows_torch(weight, moment, updates, rows, values, lr, beta2):
    observed = values.square().mean(dim=1)
    second_moment = beta2 * moment[rows] + (1 - beta2) * observed
    count = updates[rows] + 1
    moment.index_copy_(0, rows, second_moment)
    updates.index_copy_(0, rows, count)
    corrected = second_moment / (1 - beta2 ** count.float())
    direction = values / (corrected.sqrt() + 1e-10).unsqueeze(1)
    weight.index_add_(0, rows, direction.to(weight.dtype), alpha=-lr)


if triton is not None:
    @triton.jit
    def _update_rows_kernel(
        WEIGHT, MOMENT, UPDATES, ROWS, VALUES, LR, N,
        WIDTH: tl.constexpr, BETA2: tl.constexpr, LOG_BETA2: tl.constexpr,
        ROWS_PER_BLOCK: tl.constexpr, BLOCK_WIDTH: tl.constexpr,
    ):
        slots = tl.program_id(0) * ROWS_PER_BLOCK + tl.arange(0, ROWS_PER_BLOCK)
        features = tl.arange(0, BLOCK_WIDTH)
        valid_rows = slots < N
        mask = valid_rows[:, None] & (features[None, :] < WIDTH)

        row_ids = tl.load(ROWS + slots, valid_rows, other=0).to(tl.int64)
        offsets = slots[:, None].to(tl.int64) * WIDTH + features[None, :]
        gradient = tl.load(VALUES + offsets, mask, other=0).to(tl.float32)
        observed = tl.sum(gradient * gradient, axis=1) / WIDTH
        previous = tl.load(MOMENT + row_ids, valid_rows, other=0)
        count = tl.load(UPDATES + row_ids, valid_rows, other=0) + 1
        second_moment = BETA2 * previous + (1 - BETA2) * observed
        tl.store(MOMENT + row_ids, second_moment, valid_rows)
        tl.store(UPDATES + row_ids, count, valid_rows)

        if BETA2 == 0:
            corrected = second_moment
        else:
            corrected = second_moment / (1 - tl.exp(LOG_BETA2 * count.to(tl.float32)))
        direction = gradient / (tl.sqrt(corrected[:, None]) + 1e-10)
        direction = direction.to(WEIGHT.dtype.element_ty).to(tl.float32)
        offsets = row_ids[:, None] * WIDTH + features[None, :]
        old_weight = tl.load(WEIGHT + offsets, mask, other=0).to(tl.float32)
        tl.store(WEIGHT + offsets, old_weight - LR * direction, mask)


def update_rows(weight, moment, updates, rows, values, lr, beta2, fused=False):
    if rows.numel() == 0:
        return
    if fused and weight.is_cuda:
        if triton is None:
            raise RuntimeError("Triton is required for the fused sparse optimizer")
        width = weight.shape[1]
        block_width = triton.next_power_of_2(width)
        rows_per_block = 4 if block_width <= 1024 else 1
        _update_rows_kernel[(triton.cdiv(rows.numel(), rows_per_block),)](
            weight, moment, updates, rows, values, lr, rows.numel(),
            width, beta2, math.log(beta2) if beta2 > 0 else 0.0,
            rows_per_block, block_width, num_warps=4, enable_fp_fusion=False,
        )
    else:
        update_rows_torch(weight, moment, updates, rows, values, lr, beta2)


class SparseTableOptimizer:
    """Row-wise normalized EMA and optional local gradient accumulation.

    Sparse parameters stay fixed during a period. At its end, their mean
    gradient over training steps and ranks is applied once with the mean
    scheduled sparse learning rate of that period. Row moments and update
    counts advance for the rows observed during each such update.
    """
    def __init__(self, model, *, phrase_lr_multiplier=1.0):
        if not math.isfinite(phrase_lr_multiplier) or phrase_lr_multiplier <= 0:
            raise ValueError("Phrase learning-rate multiplier must be finite and positive")
        self.weights = [table.weight for table in model.sparse_tables()]
        phrase_ids = {id(model.pair.weight), id(model.trigram.weight)}
        self.lr_multipliers = [phrase_lr_multiplier if id(weight) in phrase_ids else 1.0
                               for weight in self.weights]
        self.second_moments = [weight.new_zeros(weight.size(0), dtype=torch.float32)
                               for weight in self.weights]
        self.updates = [weight.new_zeros(weight.size(0), dtype=torch.int32)
                        for weight in self.weights]
        self.beta2 = model.config.sparse_beta2
        self.use_bf16 = model.config.sparse_communication_bf16
        self.packed = model.config.sparse_packed_communication
        self.fused = model.config.sparse_fused_update
        self.grouped = getattr(model.config, "sparse_grouped_communication", False)
        self.update_every = getattr(model.config, "sparse_update_every", 1)
        if type(self.update_every) is not int or self.update_every < 1:
            raise ValueError("Sparse update period must be a positive integer")
        self.storage_dtype = (torch.bfloat16 if getattr(model.config, "sparse_accumulation_bf16", False)
                              else torch.float32)
        self.pending = [[] for _ in self.weights]
        self.pending_steps = 0
        self.pending_lr = 0.0

    @torch.no_grad()
    def prepare_ddp(self, module):
        ids = {id(weight) for weight in self.weights}
        names = [name for name, parameter in module.named_parameters() if id(parameter) in ids]
        if len(names) != len(self.weights):
            raise ValueError("Expected distinct sparse embedding parameters")
        DDP._set_params_and_buffers_to_ignore_for_model(module, names)
        if dist.is_initialized() and dist.get_world_size() > 1:
            for weight in self.weights:
                dist.broadcast(weight, src=0)

    def zero_grad(self):
        for weight in self.weights:
            weight.grad = None

    def _current_gradients(self):
        for weight in self.weights:
            grad = weight.grad
            if grad is None or not grad.is_sparse:
                raise RuntimeError("Expected a sparse embedding gradient for each lexical table")
            grad = grad.coalesce()
            yield grad.indices()[0], grad.values(), weight.shape

    def _period_gradients(self):
        for weight, gradients in zip(self.weights, self.pending):
            if len(gradients) == 1:
                rows, values = gradients[0]
                yield rows, values.float(), weight.shape
                continue
            rows = torch.cat([rows for rows, _ in gradients])
            values = torch.cat([values.float() for _, values in gradients])
            rows, values = _mean_rows(rows, values, weight.shape, self.pending_steps)
            yield rows, values, weight.shape

    def _apply(self, records, lr):
        if self.grouped:
            synchronized = gather_many_rows(records, self.use_bf16)
        else:
            synchronized = (gather_rows(rows, values, shape, self.use_bf16, self.packed)
                            for rows, values, shape in records)
        for weight, moment, updates, multiplier, (rows, values) in zip(
            self.weights, self.second_moments, self.updates, self.lr_multipliers, synchronized,
        ):
            update_rows(weight, moment, updates, rows, values, lr * multiplier, self.beta2, self.fused)

    @torch.no_grad()
    def step(self, lr):
        if self.update_every == 1:
            self._apply(self._current_gradients(), lr)
            return
        for pending, (rows, values, _) in zip(self.pending, self._current_gradients()):
            pending.append((rows, values.to(self.storage_dtype)))
        self.pending_steps += 1
        self.pending_lr += lr
        if self.pending_steps == self.update_every:
            self.flush()

    @torch.no_grad()
    def flush(self):
        """Apply a partial accumulation before evaluation or checkpointing."""
        if self.pending_steps:
            self._apply(self._period_gradients(), self.pending_lr / self.pending_steps)
            for pending in self.pending:
                pending.clear()
            self.pending_steps = 0
            self.pending_lr = 0.0
