"""Randomly initialized causal-LM training on the public FineWeb-10B token shards."""
import time

ENTRY_MONOTONIC = time.perf_counter()

import argparse
from bisect import bisect_right
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from functools import partial
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import sysconfig

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

import sys
import hashlib


SOURCE = Path(__file__).resolve().parent
DATA = "/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/public/fineweb10B"
VALIDATION_ALL = 99_999_999


def parse_step_values(value, *, cast=int):
    try:
        pairs = [part.split(":") for part in value.split(",")]
        return [(int(step), cast(setting)) for step, setting in pairs]
    except ValueError:
        raise argparse.ArgumentTypeError("Expected comma-separated step:value pairs") from None


def parse_window_stages(value):
    try:
        stages = []
        for entry in value.split(","):
            step, short, long = map(int, entry.split(":"))
            stages.append((step, short, long))
        return stages
    except ValueError:
        raise argparse.ArgumentTypeError("Expected comma-separated step:short:long triples") from None


def lr_scale_at(step, schedule):
    if not schedule:
        return 1.0
    index = bisect_right(schedule, (step, math.inf)) - 1
    first_step, first_scale = schedule[index]
    if index + 1 == len(schedule):
        return first_scale
    next_step, next_scale = schedule[index + 1]
    progress = (step - first_step) / (next_step - first_step)
    return first_scale + (next_scale - first_scale) * progress


def batch_schedule(a, world):
    return [{"first_step": step, "batch_size_per_rank": size,
             "global_targets_per_step": world * size * a.seq_len * a.grad_accum}
            for step, size in [(1, a.batch_size), *a.batch_growth]]


def learning_rate_schedule(a, batches):
    planned_targets = 0
    stages = []
    for index, batch_stage in enumerate(batches):
        start = batch_stage["first_step"]
        end = batches[index + 1]["first_step"] if index + 1 < len(batches) else a.steps + 1
        ratio = batch_stage["batch_size_per_rank"] / a.batch_size
        stages.append({
            "first_step": start,
            "training_targets_before": planned_targets,
            "batch_ratio": ratio,
            "dense_multiplier": ratio ** a.dense_batch_lr_exponent,
            "sparse_multiplier": ratio ** a.sparse_batch_lr_exponent,
        })
        planned_targets += (end - start) * batch_stage["global_targets_per_step"]
    return {
        "cooldown_basis": a.cooldown_basis,
        "cooldown_fraction": a.cooldown_fraction,
        "planned_training_targets": planned_targets,
        "dense_batch_lr_exponent": a.dense_batch_lr_exponent,
        "sparse_batch_lr_exponent": a.sparse_batch_lr_exponent,
        "stages": stages,
    }


def base_lr_scale(a, step, remaining, targets_before_step, planned_targets):
    if a.cooldown_basis == "tokens":
        remaining = (planned_targets - targets_before_step) / planned_targets
    cooldown = max(0.1, min(1.0, remaining / a.cooldown_fraction)) if a.cooldown_fraction else 1.0
    scale = min(1.0, step / max(1, a.warmup)) * cooldown
    return scale * lr_scale_at(step, a.lr_scale_schedule)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path(DATA))
    p.add_argument("--fa3-package-root", type=Path,
                   help="Directory containing the verified source-built FlashAttention-3 extension")
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--mode", choices=["official", "pilot"], default="pilot")
    p.add_argument("--pilot-cold-start", action="store_true",
                   help="Time a development run from process entry with empty compiler caches")
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--freeze-dir", type=Path, help="Materialize a self-contained recipe and exit")
    p.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--ddp-bf16-compress", action="store_true",
                   help="All-reduce dense DDP gradient buckets in BF16")
    p.add_argument("--model-config", type=json.loads, default={})
    p.add_argument("--time-budget", type=float)
    p.add_argument("--validation-reserve", type=float, default=None)
    p.add_argument("--holdout-targets", type=int, choices=[262144, 524288], default=262144)
    p.add_argument("--eval-seq-len", type=int, default=2048)
    p.add_argument("--validation-targets", type=int, choices=[VALIDATION_ALL], default=VALIDATION_ALL,
                   help="Number of targets in the complete public validation shard")
    p.add_argument("--save-pilot", action="store_true")
    p.add_argument("--skip-nonqualifying-checkpoint", action="store_true",
                   help="Keep the complete log but skip weights when the final official score exceeds 3.28")
    p.add_argument("--checkpoint-max-seconds", type=float, default=None,
                   help="Retain a checkpoint only if the recorded qualification time beats this fixed budget")
    p.add_argument("--cooldown-fraction", type=float, default=0.25)
    p.add_argument("--cooldown-basis", choices=["steps", "tokens"], default="steps",
                   help="Measure cooldown by remaining updates or planned training targets")
    p.add_argument("--dense-batch-lr-exponent", type=float, default=0.0,
                   help="Raise the current-to-initial batch ratio to this power for AdamW and Muon")
    p.add_argument("--sparse-batch-lr-exponent", type=float, default=0.0,
                   help="Raise the current-to-initial batch ratio to this power for sparse parameters")
    p.add_argument("--average-last", type=float, default=0.0,
                   help="Average dense weights every eight steps in the final fraction of training")
    p.add_argument("--run-id", default="run-003")
    p.add_argument("--team-slug", default="concave-pessimization")
    p.add_argument("--steps", type=int, default=14000)
    p.add_argument("--pilot-step-limit", type=int,
                   help="End a development run early while keeping the --steps schedule")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--data-order", choices=["sequential", "interleaved", "multistream"], default="sequential",
                   help="Use file order, shuffled 1 Mi-token blocks, or shuffled simultaneous window streams")
    p.add_argument("--initial-seq-len", type=int, help="Training context before --context-switch-step")
    p.add_argument("--context-switch-step", type=int, default=1,
                   help="First 1-based optimizer step using --seq-len")
    p.add_argument("--attention-window-schedule", type=parse_window_stages, default=[],
                   help="1-based training attention stages, first_step:short_window:long_window")
    p.add_argument("--document-prefix-schedule", type=parse_step_values, default=[],
                   help="Pack BOS-aligned training prefixes, first_step:max_document_tokens")
    p.add_argument("--document-attention-cap", type=int, default=2560,
                   help="Split packed attention segments at this length")
    p.add_argument("--batch-size", type=int, default=8, help="Sequences per GPU and microbatch")
    p.add_argument("--batch-growth", "--batch-schedule", type=parse_step_values, default=[],
                   help="Sequential batch stages after step 1, first_step:sequences_per_GPU")
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--val-batch-size", type=int, default=16)
    p.add_argument("--first-val", type=int, default=2500)
    p.add_argument("--val-every", type=int, default=1000)
    p.add_argument("--lr", type=float, default=0.0006)
    p.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    p.add_argument("--muon-lr", type=float, default=0.02)
    p.add_argument("--muon-normalize-rows", action="store_true",
                   help="Rescale Muon update rows using their FP32 second moments")
    p.add_argument("--anvil-matrix", action="store_true",
                   help="Use ANVIL2 twin-rail momentum, six-map whitening, and directional lane equalization")
    p.add_argument("--compile-head", action="store_true")
    p.add_argument("--eval-head-mode", choices=["standard", "bf16-fused", "bf16-aligned"], default="standard")
    p.add_argument("--head-mode", choices=["standard","bf16-fused","fp8-fused"],default="standard")
    p.add_argument("--bf16-head-from", type=int, default=0,
                   help="Switch the FP8 output head to fused BF16 at this optimizer step")
    sample_size = p.add_mutually_exclusive_group()
    sample_size.add_argument("--sampled-head-negatives", type=int, default=0,
                             help="Uniform negatives per training microbatch until --bf16-head-from")
    sample_size.add_argument("--sampled-head-candidates", type=int, default=0,
                             help="Total sampled classes including all targets, or full vocabulary if targets fill the support")
    sample_size.add_argument("--sampled-head-schedule", type=parse_step_values, default=[],
                             help="Step:total_classes stages starting at 1, before --bf16-head-from")
    p.add_argument("--sampled-head-uncorrected", action="store_true",
                   help="Omit the importance correction in the sampled training softmax")
    p.add_argument("--pair-lr", type=float, default=0.015)
    p.add_argument("--phrase-lr-multiplier", type=float, default=1.0,
                   help="Scale the sparse learning rate of bigram and trigram tables only")
    p.add_argument("--warmup", type=int, default=150)
    p.add_argument("--inverse-sqrt-after", type=int, default=0,
                   help="Start inverse-square-root learning-rate decay at this update")
    p.add_argument("--late-lr-start", type=int, default=0,
                   help="First step of an additional learning-rate taper; zero disables it")
    p.add_argument("--late-lr-ramp", type=int, default=1000)
    p.add_argument("--late-lr-ratio", type=float, default=1.0)
    p.add_argument("--lr-scale-schedule", type=partial(parse_step_values, cast=float), default=[],
                   help="Step:scale knots starting at 1, linearly interpolated across updates")
    p.add_argument("--seed", type=int, default=127)
    p.add_argument("--compile", action="store_true")
    a = p.parse_args()
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", a.team_slug):
        p.error("Team slug must match the course filename rules")
    if a.anvil_matrix and a.optimizer != "muon":
        p.error("--anvil-matrix requires the sharded matrix optimizer")
    if not math.isfinite(a.phrase_lr_multiplier) or a.phrase_lr_multiplier <= 0:
        p.error("--phrase-lr-multiplier must be finite and positive")
    if min(a.steps, a.seq_len, a.batch_size, a.grad_accum, a.val_batch_size, a.first_val, a.val_every) < 1:
        p.error("Step counts and batch dimensions must be positive")
    if a.pilot_step_limit is not None and (a.mode != "pilot" or not 1 <= a.pilot_step_limit <= a.steps):
        p.error("--pilot-step-limit must be between 1 and --steps and requires --mode pilot")
    if a.initial_seq_len is None:
        a.initial_seq_len = a.seq_len
    if not 1 <= a.initial_seq_len <= a.seq_len or (a.batch_size*a.seq_len) % a.initial_seq_len:
        p.error("Initial context must fit --seq-len and divide the per-rank microbatch token count")
    if a.context_switch_step < 1 or (a.initial_seq_len != a.seq_len and a.context_switch_step == 1):
        p.error("A shorter initial context needs --context-switch-step >= 2")
    if a.attention_window_schedule:
        if a.attention_window_schedule[0][0] != 1:
            p.error("--attention-window-schedule must start at step 1")
        if a.model_config.get("training_window_history"):
            p.error("A training window schedule requires an empty model training_window_history")
        previous_step = 0
        for step, short, long in a.attention_window_schedule:
            if not previous_step < step <= a.steps or min(short, long) < 1:
                p.error("Attention stages require increasing steps within --steps and positive windows")
            previous_step = step
    if a.batch_growth and a.data_order != "sequential":
        p.error("Batch schedules require sequential training data")
    if a.document_prefix_schedule:
        if a.data_order != "sequential" or a.document_prefix_schedule[0][0] != 1:
            p.error("Document packing requires sequential training data and a prefix schedule starting at step 1")
        previous_step = 0
        for step, prefix in a.document_prefix_schedule:
            if not previous_step < step <= a.steps or prefix < 1:
                p.error("Document stages require increasing steps within --steps and positive prefixes")
            previous_step = step
    if a.document_attention_cap < 1:
        p.error("Document attention cap must be positive")
    previous_step = 1
    for first_step, size in a.batch_growth:
        if not previous_step < first_step <= a.steps or size < 1:
            p.error("Batch stages require increasing steps within --steps and positive batch sizes")
        if first_step < a.context_switch_step and (size * a.seq_len) % a.initial_seq_len:
            p.error("Batch sizes before the context switch must divide into the initial context")
        previous_step = first_step
    if not re.fullmatch(r"run-\d{3,}", a.run_id):
        p.error("Expected a run ID such as run-001")
    if a.output_dir is None and a.freeze_dir is None:
        p.error("--output-dir is required for training")
    if a.inverse_sqrt_after < 0:
        p.error("--inverse-sqrt-after must be nonnegative")
    if a.late_lr_start < 0 or a.late_lr_ramp < 1 or not 0 < a.late_lr_ratio <= 1:
        p.error("Invalid late learning-rate schedule")
    if a.bf16_head_from < 0 or (a.bf16_head_from and a.head_mode != "fp8-fused"):
        p.error("--bf16-head-from requires an FP8 training head and a positive switch step")
    if min(a.sampled_head_negatives, a.sampled_head_candidates) < 0:
        p.error("Sampled head counts must be nonnegative")
    sampling = a.sampled_head_negatives or a.sampled_head_candidates or a.sampled_head_schedule
    if a.model_config.get("adaptive_cutoffs") and (
        a.head_mode != "bf16-fused" or a.precision != "bf16" or a.bf16_head_from or sampling or a.compile_head
    ):
        p.error("Adaptive softmax requires one BF16 fused training head for the complete schedule")
    if a.sampled_head_uncorrected and not sampling:
        p.error("--sampled-head-uncorrected requires a sampled training head")
    if sampling and not 1 < a.bf16_head_from <= a.steps:
        p.error("Sampled FP8 training requires a subsequent --bf16-head-from between steps 2 and --steps")
    if a.sampled_head_schedule and a.sampled_head_schedule[0][0] != 1:
        p.error("--sampled-head-schedule must start at step 1")
    previous_step = 0
    for first_step, width in a.sampled_head_schedule:
        if not previous_step < first_step < a.bf16_head_from or width < 1:
            p.error("Sampled stages require positive widths and increasing steps before --bf16-head-from")
        previous_step = first_step
    if a.lr_scale_schedule and a.lr_scale_schedule[0][0] != 1:
        p.error("--lr-scale-schedule must start at step 1")
    previous_step = 0
    for first_step, scale in a.lr_scale_schedule:
        if not previous_step < first_step <= a.steps or not math.isfinite(scale) or scale <= 0:
            p.error("LR knots require finite positive scales and increasing steps within --steps")
        previous_step = first_step
    if not 0 <= a.average_last <= 1:
        p.error("--average-last must be in [0, 1]")
    if not 0 <= a.cooldown_fraction <= 1 or a.eval_seq_len < 1:
        p.error("Invalid cooldown or evaluation context length")
    if not all(math.isfinite(exponent) for exponent in (a.dense_batch_lr_exponent, a.sparse_batch_lr_exponent)):
        p.error("Batch learning-rate exponents must be finite")
    try:
        schedule = learning_rate_schedule(a, batch_schedule(a, 1))
    except OverflowError:
        p.error("Batch learning-rate multipliers must be finite and positive")
    for stage in schedule["stages"]:
        if not all(math.isfinite(stage[key]) and stage[key] > 0
                   for key in ("dense_multiplier", "sparse_multiplier")):
            p.error("Batch learning-rate multipliers must be finite and positive")
    if a.validation_reserve is None:
        a.validation_reserve = 100 if a.mode == "official" else 2
    if a.time_budget is not None and not 0 <= a.validation_reserve < a.time_budget:
        p.error("The validation reserve must be shorter than the time budget")
    if a.model_dir is None:
        a.model_dir = SOURCE
    a.model_dir = a.model_dir.resolve()
    return a


def tokens(path):
    with path.open("rb") as f:
        header = np.fromfile(f, dtype="<i4", count=256)
    if len(header) != 256 or tuple(header[:2]) != (20240520, 1):
        raise ValueError(f"Unexpected FineWeb header in {path}")
    n = int(header[2])
    if n < 2 or path.stat().st_size != 1024 + 2*n:
        raise ValueError(f"Invalid token count in {path}: {n}")
    return np.memmap(path, mode="r", offset=1024, dtype="<u2", shape=(n,))


def batch(shard, pos, b, t, device):
    ids = torch.from_numpy(shard[pos:pos+b*t+1].astype(np.int64)).to(device)
    return ids[:-1].view(b, t), ids[1:].view(b, t)


def multistream_batches(files, b, t, rank, world, device, seed, log_epoch):
    # Each sequence in a global batch comes from a different randomly assigned
    # run of adjacent windows. Buffer each stream on the host for sequential I/O.
    shards = [tokens(path) for path in files]
    span = 32 * t
    blocks = [(i, pos) for i, shard in enumerate(shards)
              for pos in range(0, len(shard)-span, span)]
    global_rows = b * world
    groups = len(blocks) // global_rows
    if groups == 0:
        raise ValueError("Insufficient disjoint training blocks for a full multistream batch")
    rng = np.random.Generator(np.random.PCG64(seed % (1 << 64)))
    epoch = 0
    while True:
        order = rng.permutation(len(blocks))[:groups*global_rows].reshape(groups, global_rows)
        if log_epoch:
            digest = hashlib.sha256(order.astype("<i8", copy=False).tobytes()).hexdigest()
            log_epoch(f"data_epoch:{epoch} order:multistream seed:{seed} block_span:{span} "
                      f"blocks_used:{order.size} complete_blocks:{len(blocks)} sha256:{digest}")
        for group in order:
            selected = [blocks[j] for j in group[rank*b:(rank+1)*b]]
            buffered = np.stack([shards[i][pos:pos+span+1] for i, pos in selected])
            for start in range(0, span, t):
                ids = torch.from_numpy(buffered[:, start:start+t+1].astype(np.int64)).to(device)
                yield ids[:, :-1].contiguous(), ids[:, 1:].contiguous()
        epoch += 1


def training_batches(files, b, t, rank, world, device, order="sequential", seed=127, log_epoch=None):
    if order == "multistream":
        yield from multistream_batches(files, b, t, rank, world, device, seed, log_epoch)
        return
    # Permute whole contiguous blocks; ranks take disjoint adjacent target ranges
    # from each global microbatch. The lookahead token stays in its source shard.
    stride = b*t*world
    block_span = max(1, (1 << 20)//stride)*stride
    shards = [tokens(path) for path in files]
    blocks = []
    for i, shard in enumerate(shards):
        stop = ((len(shard)-1)//stride)*stride
        if not stop:
            raise ValueError(f"Shard too small for a distributed microbatch: {files[i]}")
        for start in range(0, stop, block_span):
            blocks.append((i, start, min(start+block_span, stop)))
    rng = np.random.Generator(np.random.PCG64(seed % (1 << 64)))
    epoch = 0
    while True:
        indices = rng.permutation(len(blocks)) if order == "interleaved" else range(len(blocks))
        if log_epoch:
            positions = [(files[i].name, start, end) for i, start, end in (blocks[j] for j in indices)]
            fingerprint = hashlib.sha256(json.dumps(positions, separators=(",", ":")).encode()).hexdigest()
            log_epoch(f"data_epoch:{epoch} order:{order} seed:{seed} block_span:{block_span} "
                      f"blocks:{len(blocks)} sha256:{fingerprint} first_blocks:{json.dumps(positions[:4])}")
        for index in indices:
            i, start, end = blocks[index]
            for pos in range(start, end, stride):
                yield batch(shards[i], pos+rank*b*t, b, t, device)
        epoch += 1


class SequentialBatchStream:
    """Cursor over disjoint target windows independent of the requested batch size."""
    def __init__(self, files, t, rank, world, device, log_epoch=None):
        self.files = files
        self.shards = [tokens(path) for path in files]
        self.windows = [(len(shard) - 1) // t for shard in self.shards]
        if not sum(self.windows):
            raise ValueError("No complete training windows")
        self.t = t
        self.rank = rank
        self.world = world
        self.device = device
        self.log_epoch = log_epoch
        self.shard_index = 0
        self.position = 0
        self.epoch = 0
        self.source_spans = []
        self._record_epoch()

    def _record_epoch(self):
        if self.log_epoch is not None:
            self.log_epoch(f"data_epoch:{self.epoch} order:sequential-cursor "
                           f"window_context:{self.t} complete_windows:{sum(self.windows)}")

    def next(self, b, *, trace=False):
        """Read a global batch; each rank receives its own adjacent window range."""
        if b < 1:
            raise ValueError("Batch size must be positive")
        local_start = self.rank * b
        local_end = local_start + b
        consumed = 0
        total = self.world * b
        inputs, targets = [], []
        if trace:
            self.source_spans = []
        while consumed < total:
            available = self.windows[self.shard_index] - self.position
            if not available:
                self.shard_index += 1
                self.position = 0
                if self.shard_index == len(self.shards):
                    self.shard_index = 0
                    self.epoch += 1
                    self._record_epoch()
                continue
            take = min(available, total - consumed)
            lo = max(local_start, consumed)
            hi = min(local_end, consumed + take)
            if lo < hi:
                offset = (self.position + lo - consumed) * self.t
                x, y = batch(self.shards[self.shard_index], offset, hi - lo, self.t, self.device)
                inputs.append(x)
                targets.append(y)
                if trace:
                    self.source_spans.append({
                        "shard": self.files[self.shard_index].name, "epoch": self.epoch,
                        "start": offset, "stop": offset + (hi - lo) * self.t,
                    })
            consumed += take
            self.position += take
        if len(inputs) == 1:
            return inputs[0], targets[0]
        return torch.cat(inputs, dim=0), torch.cat(targets, dim=0)


def fixed_document_offsets(inputs, eos):
    starts = inputs.eq(eos).cpu().numpy()
    starts[:, 0] = True
    return [*np.flatnonzero(starts).tolist(), inputs.numel()]


@torch.no_grad()
def validate(model, shard, t, b, rank, world, device, *, align_eval_head=False):
    # Partition fixed-context windows globally. A boundary token supplies the
    # preceding window's last target and the following window's first input.
    model.eval()
    n = len(shard)-1
    windows, tail = divmod(n, t)
    lo, hi = windows*rank//world, windows*(rank+1)//world
    stats = torch.zeros(2, dtype=torch.float64, device=device)
    score_batch = model
    if model.adaptive_head is not None:
        weights = model.adaptive_head.projection_weights(model.token.weight)
        score_batch = partial(model, eval_projection_weight=weights)
    elif align_eval_head:
        from fused_head import aligned_eval_weight
        score_batch = partial(model, eval_projection_weight=aligned_eval_weight(model.token.weight))
    with torch.autocast(device.type, dtype=torch.bfloat16):
        for start in range(lo, hi, b):
            size = min(b, hi-start)
            x, y = batch(shard, start*t, size, t, device)
            stats[0] += score_batch(x, y).double() * y.numel()
        if rank == world-1 and tail:
            x, y = batch(shard, windows*t, 1, tail, device)
            stats[0] += score_batch(x, y).double() * tail
    stats[1] = (hi-lo)*t + (tail if rank == world-1 else 0)
    dist.all_reduce(stats)
    summed_loss, count = stats.tolist()
    if count != n or not math.isfinite(summed_loss):
        raise RuntimeError(f"Invalid full validation: loss sum {summed_loss}, tokens {count}/{n}")
    model.train()
    return summed_loss/count


class TailAverage:
    def __init__(self, dense):
        self.dense = list(dense)
        self.means = []
        self.samples = 0

    @torch.no_grad()
    def update(self):
        current = [p.detach().float() for p in self.dense]
        self.samples += 1
        if self.samples == 1:
            self.means = [p.clone() for p in current]
        else:
            torch._foreach_lerp_(self.means, current, 1.0 / self.samples)

    @contextmanager
    def applied(self):
        if not self.samples:
            yield
            return
        # Preserve DDP parameter storage and the optimizer's live trajectory.
        saved = [p.detach().clone() for p in self.dense]
        try:
            with torch.no_grad():
                for parameter, mean in zip(self.dense, self.means):
                    parameter.copy_(mean)
            yield
        finally:
            with torch.no_grad():
                for parameter, original in zip(self.dense, saved):
                    parameter.copy_(original)


def save_weights(raw, config, directory):
    dest = directory / "model"
    dest.mkdir(exist_ok=True)
    (dest / "config.json").write_text(json.dumps(asdict(config), indent=2))
    path = dest / "model.pt.tmp"
    torch.save(raw.state_dict(), path)
    path.replace(dest / "model.pt")


def official_log(a, gpu, sources, cfg, count, world, events, last_step, training_targets):
    params = {**vars(a), "steps": last_step, "planned_steps": a.steps,
              "world_size": world, "model_parameters": count, "config": asdict(cfg),
              "training_batch_schedule": batch_schedule(a, world), "training_targets": training_targets}
    prep = {"tokenizer": "GPT-2", "shard_header_bytes": 1024, "dtype": "uint16",
            "validation": "fineweb_val_000000.bin", "validation_targets": a.validation_targets,
            "validation_first_target_index": 1, "validation_context": a.eval_seq_len}
    if a.document_prefix_schedule:
        prep["training"] = {"loader": "bos_document_prefix", "prefix_schedule": a.document_prefix_schedule,
                            "attention_cap": a.document_attention_cap, "labels": "original shard next token"}
    if getattr(a, "adaptive_frequencies", None) is not None:
        prep["adaptive_head_frequency_source"] = a.adaptive_frequencies
    rows = ["Title: ANVIL2 architecture adapted to the four-H200 FineWeb course",
            "Description: From-scratch ANVIL2 based on Modded-NanoGPT commit 4f5270e5753b432a10d012bef3b2c4ca2d933707 with expanded narrow lexical tables, an exact hierarchical BF16 vocabulary head, and a phrase-specific sparse learning-rate multiplier. The full public validation is timed from process entry.",
            "Dataset: Public FineWeb-10B, fineweb_train_*.bin",
            "Preprocess: " + json.dumps(prep), "Architecture: Causal decoder specified by the embedded model.py and Parameters.config",
            "Parameters: " + json.dumps(params, default=str), "[nvidia-smi]", gpu.strip(), "[Code]"]
    rows.extend(json.dumps(record, ensure_ascii=False) for record in sources)
    rows.append("[Training]")
    for row in events:
        # The course format records the executed step count after early stopping.
        rows.append(row.replace(f"/{a.steps} ", f"/{last_step} ", 1))
    rows.extend(["[Run status]", "Exit Code: 0"])
    filename = f"{a.team_slug}__model-anvil2__data-base__params-{a.optimizer}__{a.run_id}.txt"
    tmp = a.output_dir / (filename + ".tmp")
    tmp.write_text("\n".join(rows)+"\n")
    tmp.replace(a.output_dir / filename)


def sources_for(model_dir):
    # Flatten this entry point and the selected recipe into a portable course directory.
    files = {p.relative_to(model_dir):p for p in model_dir.rglob("*.py")}
    files.pop(Path("check_sampled_head.py"), None)
    files.pop(Path("check_cpu.py"), None)
    files[Path("train.py")] = Path(__file__).resolve()
    files[Path("fused_head.py")] = SOURCE/"fused_head.py"
    files[Path("LICENSE")] = SOURCE/"LICENSE"
    for filename in ("muon.py", "sparse_optim.py"):
        key = Path(filename)
        if key not in files:
            fallback = SOURCE / filename
            files[key] = fallback
    return files


def dataset(a):
    # Reserve shard 103 for development throughout the comparison, including formal runs.
    holdout_train = a.data_dir / "fineweb_train_000103.bin"
    files = sorted(p for p in a.data_dir.glob("fineweb_train_*.bin") if p != holdout_train)
    if not files:
        raise FileNotFoundError(f"No training shards in {a.data_dir}")
    if a.mode == "pilot":
        holdout = holdout_train
        shard = tokens(holdout)[:a.holdout_targets+1]
        if len(shard) != a.holdout_targets+1:
            raise ValueError("Incomplete diagnostic holdout")
    else:
        holdout = a.data_dir / "fineweb_val_000000.bin"
        shard = tokens(holdout)
        if len(shard) != VALIDATION_ALL + 1:
            raise ValueError("Expected complete public validation")
        shard = shard[:a.validation_targets + 1]
    if not files:
        raise ValueError("Training set is empty after excluding holdout")
    return files, holdout, shard


def archive_checkpoint(raw, cfg, a, step):
    save_weights(raw, cfg, a.output_dir)
    dest = a.output_dir / "model"
    if not (dest/"tokenizer").exists():
        shutil.copytree(a.model_dir / "tokenizer",dest / "tokenizer")
    history = a.output_dir / "checkpoints" / f"step-{step:06d}"
    history.mkdir(parents=True)
    # save_weights uses atomic replacement, so a link retains this exact state.
    for name in ("model.pt","config.json"):
        if name == "config.json":
            shutil.copy2(dest/name,history/name)
        else:
            try:
                os.link(dest/name,history/name)
            except OSError:
                shutil.copy2(dest/name,history/name)


def wrap_ddp(model, device_ids, *, bf16_compress=False):
    ddp = DistributedDataParallel(
        model, device_ids=device_ids, broadcast_buffers=False, gradient_as_bucket_view=True,
    )
    if bf16_compress:
        from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook

        ddp.register_comm_hook(ddp.process_group, bf16_compress_hook)
    return ddp


def main():
    a = arguments()
    if torch.__version__ != "2.10.0+cu128":
        raise RuntimeError(f"Expected Torch 2.10.0+cu128, loaded {torch.__version__}")
    import triton
    a.runtime = {"python": sys.executable, "torch": str(torch.__version__),
                 "torch_cuda": torch.version.cuda, "triton": triton.__version__}
    files = sources_for(a.model_dir)
    if a.freeze_dir:
        a.freeze_dir.mkdir(parents=True)
        for name, path in files.items():
            (a.freeze_dir/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,a.freeze_dir/name)
        shutil.copytree(a.model_dir/"tokenizer",a.freeze_dir/"tokenizer")
        return
    a.fa3_build = None
    if a.fa3_package_root is not None:
        package = a.fa3_package_root.resolve()
        extension = package / ("flash_attn_3_cuda" + sysconfig.get_config_var("EXT_SUFFIX"))
        checksum = hashlib.sha256(extension.read_bytes()).hexdigest()
        pins = {"flash_attention_commit": "5231d95fe13733fb534c01895f7ea88c6a6c7793",
                "cutlass_commit": "c506e16788cb08416a4a57e11a9067beeee29420"}
        build_info = package / "build-info.json"
        if build_info.is_file():
            metadata = json.loads(build_info.read_text())
            expected = {**pins, "extension": extension.name, "sha256": checksum,
                        "torch": str(torch.__version__), "cxx11_abi": bool(torch.compiled_with_cxx11_abi())}
            if any(metadata.get(field) != value for field, value in expected.items()):
                raise ValueError("FA3 extension or build metadata mismatch")
            for filename in ("flash_attn3/__init__.py", "flash_attn3/upstream.py"):
                actual = hashlib.sha256((package / filename).read_bytes()).hexdigest()
                if metadata["python_sources_sha256"].get(filename) != actual:
                    raise ValueError(f"FA3 Python source mismatch: {filename}")
            a.fa3_build = {**expected, "build_toolkit": metadata["build_toolkit"],
                           "python_sources_sha256": metadata["python_sources_sha256"]}
        elif checksum == "95a2c44fcb800879164000f1fe86b0532160b041abc59c83c1563602c42f9522":
            a.fa3_build = {**pins, "extension": extension.name, "sha256": checksum,
                           "build_toolkit": "CUDA 12.4", "cxx11_abi": True}
        else:
            raise ValueError("Build FA3 with runtime/build.py to record its source and binary hashes")
        files[Path("fa3_adapter.py")] = package / "flash_attn3/__init__.py"
        sys.path.insert(0, str(package))
    cold_start = a.mode == "official" or a.pilot_cold_start
    if cold_start:
        # Set empty rank-local caches before any CUDA context or compiler is used.
        # The official clock has already started on entering this process.
        cold_cache = tempfile.TemporaryDirectory(prefix="course-official-")
        for env, name in (("TRITON_CACHE_DIR","triton"), ("TORCHINDUCTOR_CACHE_DIR","inductor"),
                          ("CUDA_CACHE_PATH","cuda")):
            path = Path(cold_cache.name)/name
            path.mkdir()
            os.environ[env] = str(path)
    sys.path.insert(0,str(a.model_dir))
    sys.path.append(str(files[Path("muon.py")].parent))
    from model import Config, Model
    from muon import MatrixMomentum
    from sparse_optim import SparseTableOptimizer
    rank, world, local = (int(os.environ[k]) for k in ("RANK","WORLD_SIZE","LOCAL_RANK"))
    if a.mode == "official" and world != 4:
        raise ValueError("Official mode requires four GPUs")
    device = torch.device("cuda",local)
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=device)
    devices = []
    if a.mode == "official":
        hardware = torch.cuda.get_device_properties(device)
        devices = [None] * world
        dist.all_gather_object(devices, {
            "rank": rank, "local_rank": local, "name": hardware.name, "uuid": str(hardware.uuid),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        })
        if len({card["uuid"] for card in devices}) != 4 or any("H200" not in card["name"] for card in devices):
            raise ValueError(f"Expected four distinct H200 devices, found {devices}")
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    shards, holdout, valid = dataset(a)
    cfg = Config(**{"block_size":max(a.seq_len,a.eval_seq_len),**a.model_config})
    if cfg.block_size < max(a.eval_seq_len,a.seq_len):
        raise ValueError("Config context limit below train or validation sequence length")
    raw = Model(cfg).to(device)
    dist.broadcast(raw.lexical_signs, src=0)
    adaptive_frequencies = None
    if raw.adaptive_head is not None:
        if rank == 0:
            freq_start = time.perf_counter()
            adaptive_frequencies = raw.adaptive_head.set_frequencies(tokens(shards[0]))
            adaptive_frequencies.update(shard=shards[0].name, seconds=time.perf_counter() - freq_start)
            a.adaptive_frequencies = adaptive_frequencies
        for buffer in raw.adaptive_head.buffers():
            dist.broadcast(buffer, src=0)
    if hasattr(raw, "prepare_training"):
        raw.prepare_training(a.optimizer, a.precision)
    count = sum(p.numel() for p in raw.parameters())
    if a.mode == "official" and not 500_000_000 < count < 2_000_000_000:
        raise ValueError(f"Official model has {count} parameters outside the allowed interval")
    batch_stages = batch_schedule(a, world)
    lr_schedule = learning_rate_schedule(a, batch_stages)
    planned_targets = lr_schedule["planned_training_targets"]
    if rank == 0:
        a.output_dir.mkdir(exist_ok=True,parents=True)
        live = (a.output_dir/"metrics.log").open("x",buffering=1)
        gpu = subprocess.check_output(["nvidia-smi"],text=True)
        if devices:
            gpu += "\nTraining device assignments: " + json.dumps(devices) + "\n"
        sources = [{"path":f"course/{name}", "contents":p.read_text()} for name,p in sorted(files.items())]
        for name,p in files.items():
            (a.output_dir/name).parent.mkdir(parents=True,exist_ok=True)
            if name != Path("train.py"):
                shutil.copy2(p,a.output_dir/name)
        manifest = {"arguments":vars(a),"config":asdict(cfg),"model_parameters":count,"devices":devices,
                    "holdout":holdout.name,"holdout_first_target_index":1,"holdout_targets":len(valid)-1,
                    "holdout_sha256_tokens":hashlib.sha256(valid).hexdigest(),
                    "training_shards":[p.name for p in shards],"world_size":world,
                    "timing_origin":"rank0_process_entry_before_torch_import" if cold_start else "first_update",
                    "fresh_cuda_compiler_caches":cold_start,
                    "train_tokens_per_step":None if a.batch_growth else world*a.seq_len*a.grad_accum*a.batch_size,
                    "training_batch_schedule":batch_stages,"learning_rate_schedule":lr_schedule}
        if adaptive_frequencies is not None:
            manifest["adaptive_head_frequency_source"] = adaptive_frequencies
        (a.output_dir/"manifest.json").write_text(json.dumps(manifest,default=str,indent=2))
    if a.compile:
        for block in raw.blocks:
            for layer in (block.attention, block.mlp, block.parallel_mlp):
                if layer is not None:
                    layer.compile(dynamic=False)
    if a.head_mode != "standard":
        from fused_head import head_loss
        if not getattr(raw,"supports_training_head",False):
            raise ValueError("Selected model does not expose its tied training head")
        if a.precision != "bf16" or a.compile_head:
            raise ValueError("Fused heads require BF16 backbone and replace --compile-head")
        raw.training_head = partial(head_loss, fp8=a.head_mode=="fp8-fused")
    sampled_widths = dict(a.sampled_head_schedule)
    sample_for_batch = None
    if a.sampled_head_negatives or a.sampled_head_candidates or sampled_widths:
        from sampled_vocabulary import sample_vocabulary, sampling_generator
        if not getattr(raw, "supports_sampled_head", False):
            raise ValueError("Selected model does not expose a sampled training head")
        sample_for_batch = partial(
            sample_vocabulary, vocab_size=cfg.vocab_size, negative_count=a.sampled_head_negatives,
            generator=sampling_generator(device, a.seed, rank),
            correct_negatives=not a.sampled_head_uncorrected,
        )
    align_eval_head = a.eval_head_mode == "bf16-aligned"
    if a.eval_head_mode in ("bf16-fused", "bf16-aligned"):
        from fused_head import eval_head_loss
        if not getattr(raw, "supports_eval_head", False):
            raise ValueError("Selected model does not expose its evaluation head")
        if align_eval_head and not getattr(raw, "supports_aligned_eval_head", False):
            raise ValueError("Selected model does not expose an aligned evaluation projection")
        raw.eval_head = eval_head_loss
    if a.compile_head:
        raw.vocabulary_loss = torch.compile(raw.vocabulary_loss,fullgraph=True,dynamic=True)
    sparse = (SparseTableOptimizer(raw, phrase_lr_multiplier=a.phrase_lr_multiplier)
              if hasattr(raw,"pair") else None)
    if sparse:
        sparse.prepare_ddp(raw)
    ddp = wrap_ddp(raw, [local], bf16_compress=a.ddp_bf16_compress)
    dense = list(raw.dense_parameters()) if sparse else list(raw.parameters())
    matrices = raw.matrix_parameters() if a.optimizer == "muon" else []
    tail_average = TailAverage(dense) if a.average_last else None
    matrix = MatrixMomentum(matrices, normalize_rows=a.muon_normalize_rows,
                            anvil=a.anvil_matrix, total_steps=a.steps)
    matrix_ids = {id(p) for p in matrices}
    adam = [p for p in dense if id(p) not in matrix_ids]
    if hasattr(raw, "adam_groups"):
        groups = raw.adam_groups(adam)
    else:
        groups = [{"params":[p for p in adam if p.ndim>=2],"weight_decay":0.1},
                  {"params":[p for p in adam if p.ndim<2],"weight_decay":0.0}]
    opt = torch.optim.AdamW(groups,lr=a.lr,betas=(0.9,0.95),fused=True)
    def record(line):
        events.append(line)
        print(line,file=live)
        print(line,flush=True)
    events = []
    log_epoch = record if rank == 0 else None
    flag = torch.zeros((),device=device,dtype=torch.int32)
    dist.barrier()
    torch.cuda.synchronize()
    start = ENTRY_MONOTONIC if cold_start else time.perf_counter()
    if a.document_prefix_schedule:
        from document_prefix import BOSPrefixStream
        stream = BOSPrefixStream(shards, tokens, rank, world, device, cfg.eos_token, a.document_attention_cap)
    elif a.batch_growth:
        stream = SequentialBatchStream(shards, a.seq_len, rank, world, device, log_epoch)
    else:
        stream = training_batches(shards, a.batch_size, a.seq_len, rank, world, device, a.data_order, a.seed, log_epoch)
    batch_growth = dict(a.batch_growth)
    lr_stages = {stage["first_step"]: (stage["dense_multiplier"], stage["sparse_multiplier"])
                 for stage in lr_schedule["stages"]}
    dense_lr_multiplier = sparse_lr_multiplier = 1.0
    window_stages = {step: (short, long) for step, short, long in a.attention_window_schedule}
    prefix_stages = dict(a.document_prefix_schedule)
    layout_steps = {1, *batch_growth, *window_stages, *prefix_stages}
    if a.initial_seq_len != a.seq_len:
        layout_steps.add(a.context_switch_step)
    layout_trace = a.output_dir / f"training_layout_rank{rank}.jsonl"
    prefix_cap = None
    current_batch_size = a.batch_size
    training_targets = 0
    final_step = a.pilot_step_limit or a.steps
    if rank == 0 and raw.adaptive_head is not None:
        record(f"training_head_step:1 head_mode:bf16-adaptive cutoffs:{raw.adaptive_head.cutoffs}")
    if rank == 0 and a.anvil_matrix:
        record("matrix_optimizer:anvil2 maps:6 fast_rail_engage_step:515 slow_beta:0.98 lane_beta2:0.9")
    for step in range(1, final_step + 1):
        trace_step = step in layout_steps
        if trace_step:
            before_step_seconds = time.perf_counter() - start
        prefix_cap = prefix_stages.get(step, prefix_cap)
        if step in window_stages:
            short, long = window_stages[step]
            cfg.training_window_history = (*cfg.training_window_history, (short, long))
            if rank == 0:
                record(f"attention_window_step:{step} short:{short} long:{long} "
                       f"training_targets_before:{training_targets}")
        if step in batch_growth:
            if sparse:
                sparse.flush()
            current_batch_size = batch_growth[step]
        if step in lr_stages:
            dense_lr_multiplier, sparse_lr_multiplier = lr_stages[step]
        if step == a.bf16_head_from:
            raw.training_head = partial(head_loss, fp8=False)
            sample_for_batch = None
            if rank == 0:
                record(f"training_head_step:{step} head_mode:bf16-fused")
        elif sample_for_batch is not None and (step == 1 or step in sampled_widths):
            width = sampled_widths.get(step, a.sampled_head_candidates)
            sample_for_batch = partial(sample_for_batch, total_candidates=width)
            if rank == 0:
                count_info = (f"total_candidate_count:{width}" if width
                              else f"negative_count:{a.sampled_head_negatives}")
                correction_info = " negative_correction:off" if a.sampled_head_uncorrected else ""
                record(f"training_head_step:{step} head_mode:fp8-sampled {count_info}{correction_info}")
        remaining = (a.steps-step+1)/a.steps
        if a.time_budget is not None:
            # Use the shared elapsed time from rank zero for every optimizer update.
            elapsed_tensor = flag.new_zeros((), dtype=torch.float32)
            if rank == 0:
                elapsed_tensor.fill_(time.perf_counter()-start)
            dist.broadcast(elapsed_tensor,0)
            train_budget = a.time_budget-a.validation_reserve
            remaining = min(remaining, 1-elapsed_tensor.item()/train_budget)
        scale = base_lr_scale(a, step, remaining, training_targets, planned_targets)
        if a.inverse_sqrt_after and step > a.inverse_sqrt_after:
            scale *= math.sqrt(a.inverse_sqrt_after / step)
        if a.late_lr_start and step >= a.late_lr_start:
            progress = min(1.0, (step - a.late_lr_start) / a.late_lr_ramp)
            scale *= 1.0 + (a.late_lr_ratio - 1.0) * progress
            if rank == 0 and step in (a.late_lr_start, a.late_lr_start+a.late_lr_ramp):
                record(f"late_lr_step:{step} lr_scale:{scale:.8f}")
        dense_scale = scale * dense_lr_multiplier
        sparse_scale = scale * sparse_lr_multiplier
        for group in opt.param_groups:
            group["lr"] = group.get("peak_lr", a.lr) * dense_scale
        opt.zero_grad(set_to_none=True)
        matrix.zero_grad()
        if sparse:
            sparse.zero_grad()
        loss_sum = torch.zeros((),device=device)
        context = a.initial_seq_len if step < a.context_switch_step else a.seq_len
        local_targets = current_batch_size * a.seq_len
        targets_this_step = world * local_targets * a.grad_accum
        if rank == 0 and (step == 1 or step in batch_growth or
                           (step == a.context_switch_step and context != a.initial_seq_len) or
                           (step in prefix_stages)):
            geometry = (f"document_prefix:{prefix_cap} attention_cap:{a.document_attention_cap}" if prefix_cap
                        else f"seq_len:{context} sequences_per_rank_microbatch:{local_targets//context}")
            record(f"train_context_step:{step} {geometry} "
                   f"global_targets_per_step:{targets_this_step}")
        for micro in range(a.grad_accum):
            trace = micro == 0 and trace_step
            forward_options = {}
            if prefix_cap is not None:
                packed = stream.next(local_targets, prefix_cap)
                x, y = packed.inputs, packed.targets
                forward_options = {
                    "attention_offsets": torch.tensor(packed.attention_offsets, dtype=torch.int32, device=device),
                    "max_attention_length": packed.max_attention_length,
                    "training_context": context,
                }
            else:
                x, y = stream.next(current_batch_size, trace=trace) if a.batch_growth else next(stream)
                x, y = x.view(-1, context), y.view(-1, context)
            if x.numel() != local_targets or y.numel() != local_targets:
                raise RuntimeError(f"Step {step} rank {rank} did not receive {local_targets} training targets")
            if trace:
                if prefix_cap is not None:
                    source_spans = packed.source_spans
                    doc_offsets, attn_offsets = packed.document_offsets, packed.attention_offsets
                    max_length = packed.max_attention_length
                else:
                    source_spans = stream.source_spans if a.batch_growth else None
                    doc_offsets = attn_offsets = fixed_document_offsets(x, cfg.eos_token)
                    max_length = context
                row = {"step": step, "rank": rank, "microbatch": 1, "input_shape": list(x.shape),
                       "global_targets_before": training_targets, "global_targets_after_step": training_targets + targets_this_step,
                       "local_targets": local_targets, "source_spans": source_spans,
                       "document_offsets": doc_offsets, "attention_offsets": attn_offsets,
                       "max_attention_length_argument": max_length, "before_step_seconds": before_step_seconds}
                with layout_trace.open("a") as output:
                    output.write(json.dumps(row) + "\n")
            selected = sample_for_batch(y) if sample_for_batch is not None else None
            if selected is not None:
                forward_options["sampled_vocabulary"] = selected
            with (nullcontext() if micro+1==a.grad_accum else ddp.no_sync()):
                with torch.autocast("cuda",dtype=torch.bfloat16,enabled=a.precision=="bf16"):
                    loss = ddp(x, y, **forward_options) / a.grad_accum
                loss_sum += loss.detach()
                loss.backward()
        torch.nn.utils.clip_grad_norm_(dense,1.0)
        if sparse:
            sparse.step(a.pair_lr * sparse_scale)
        matrix.step(a.muon_lr * dense_scale, decay=1 - 0.1 * a.lr * dense_scale)
        opt.step()
        training_targets += targets_this_step
        if tail_average and step % 8 == 0 and remaining <= a.average_last:
            tail_average.update()
        dist.all_reduce(loss_sum)
        value = loss_sum.item()/world
        if not math.isfinite(value):
            raise RuntimeError(f"Nonfinite loss at step {step}")
        if rank==0:
            step_info = f" training_targets:{training_targets} global_targets_per_step:{targets_this_step}" if a.batch_growth else ""
            record(f"step:{step}/{a.steps} train_loss:{value:.9f}{step_info}")
        stop = step == final_step
        if a.time_budget is not None:
            if rank==0:
                flag.fill_(time.perf_counter()-start >= a.time_budget-a.validation_reserve)
            dist.broadcast(flag,0)
            stop = stop or bool(flag.item())
        if stop or (step>=a.first_val and (step-a.first_val)%a.val_every==0):
            if sparse:
                sparse.flush()
            train_elapsed = time.perf_counter()-start
            with tail_average.applied() if tail_average else nullcontext():
                score = validate(raw,valid,a.eval_seq_len,a.val_batch_size,rank,world,device,
                                 align_eval_head=align_eval_head)
                elapsed = time.perf_counter()-start
                official = a.mode=="official"
                if rank==0:
                    kind = "validation" if official else "holdout"
                    record(f"{kind}_step:{step}/{a.steps} val_loss:{score:.12f} wall_clock_seconds:{elapsed:.6f}")
                    report = {"scope":kind,"step":step,"loss":score,"wall_clock_seconds":elapsed,
                              "before_validation_seconds":train_elapsed,"validation_seconds":elapsed-train_elapsed,
                              "targets":len(valid)-1,"training_targets":training_targets,
                              "averaged_snapshots":tail_average.samples if tail_average else 0}
                    with (a.output_dir/"evaluations.jsonl").open("a") as out:
                        out.write(json.dumps(report)+"\n")
                    retain = (a.checkpoint_max_seconds is None or elapsed < a.checkpoint_max_seconds)
                    if (official and retain and (score <= 3.28 or (stop and not a.skip_nonqualifying_checkpoint))) or a.save_pilot:
                        archive_checkpoint(raw,cfg,a,step)
            dist.barrier()
            if stop or (official and score<=3.28):
                break
    dist.destroy_process_group()
    if rank==0:
        live.close()
        manifest.update(completed_steps=step, completed_training_targets=training_targets, config=asdict(cfg))
        manifest_tmp = a.output_dir / "manifest.json.tmp"
        manifest_tmp.write_text(json.dumps(manifest, default=str, indent=2))
        manifest_tmp.replace(a.output_dir / "manifest.json")
        if a.mode=="official":
            official_log(a,gpu,sources,cfg,count,world,events,step,training_targets)


if __name__ == "__main__":
    main()
