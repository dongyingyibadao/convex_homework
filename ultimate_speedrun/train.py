"""NanoGPT speedrun, track 1: train a GPT-2 small-scale model to 3.28 FineWeb val loss on 8xH100.

Launch: torchrun --standalone --nproc_per_node=8 train_gpt.py

This file is the outline of the whole run. The model, optimizer, data and schedules live in
the `track_1_short/` package; `track_1_short/perf/` holds the kernels and precision tricks that make it
fast, and can be skipped when reading for the algorithm.

Beyond record #360 (the base trainer), this run adds:
  * a top-1 mixture of experts in place of the MLP on layers 1, 3, 5, 6 and 8: 8 routed relu^2 experts of hidden size
    1024 (dropless, softmax router, Switch load-balancing loss 0.01), every GEMM one grouped fp8 launch
    (track_1_short/model/moe.py, perf/kernels/moe_mlp.py). The experts are one ANVIL bank, moe_bank, sharded over the 8
    ranks and all-gathered as e4m3 rows (the owners quantize right after the update); the bank's cascade runs at
    Frobenius margin 1.1 against the dense banks' 1.05. mlp_bank keeps only the slots something reads: the dense layers
    0, 2, 4, 10 and layer 8's parallel MLP, padded to 8 slots. The optimizer's polar cascade has four maps instead of record #360's six;
  * a copy-sink pointer mixture on the output distribution (CPLM, PR #379; perf/kernels/cplm.py): the next-token
    distribution mixes the LM softmax with a one-head pointer over the document's previous tokens, inside the fused CE
    kernels, and the sampled-softmax steps sample the lm_head weight gradient (PR #371/#382; perf/kernels/sampled_head.py).
    The final validation also drops the tokens the tokenizer never emits after the previous one (canonical mask, PR #350);
  * n-gram hashes over PR #375's normalized token ids (track_1_short/ngram_norm_map.py), with the table's rows
    interleaved so every owner shard holds half bigram, half trigram rows. The table's exchange has a communicator of its
    own: gradients go out as fp16 views with no send copy, the owner merges each row's entries in a fixed order inside the
    Adam kernel, the pulled rows are received straight into the row cache, and the big dense reduce-scatters (lm_head,
    moe_bank, mlp_bank) queue behind it on that communicator;
  * layer 9 skipped whole (layer 7 already was), layer 4 without attention, and no attention output gate on layers 3 and 10;
  * a run of 981 scheduled + 52 growth + 20 extension = 1053 steps, with all ranks aligned by a barrier right before the
    clock starts (PRs #390/#391: no rank's clock runs while it waits for another rank's pre-clock work).
"""
import glob
import json
import os
import sys
import numpy as np

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

from track_1_short.run_log import log_environment, read_source, start_run_log

# Read the source ASAP, for the run log.
code = read_source(sys.argv[0])

import copy
import functools
import gc
import time

import torch

torch.empty(
    1, device=f"cuda:{os.environ['LOCAL_RANK']}", requires_grad=True
).backward()  # prevents a bug on some systems
import torch._dynamo as dynamo
import torch.distributed as dist
from torch import nn

# torch._inductor.config.coordinate_descent_tuning = True # we have banned this flag for new records because it causes compilation to take 30min
from track_1_short.canonical_mask import BackgroundCanonicalMask
from track_1_short.config import (
    LR_COOLDOWN_FRAC,
    SPLIT_EMBED_STAGE,
    TRAINING_STAGES,
    WS_POST_YARN_EXT,
    Hyperparameters,
)
from track_1_short.data import FirstShardStart, ScheduledBatches, ValPrefetch, cu_seqlens_rows, distributed_data_generator
from track_1_short.distributed import setup_distributed
from track_1_short.exact_levers import LEVERS as EXACT_LEVERS, RS_EARLY
from track_1_short.model.gpt import (
    ATTN_BANK_ORDER,
    FP8_EXACT_SCALE_CALLS,
    GPT,
    MLP_SLOT_OF_LAYER,
    NO_ATTN_LAYERS,
    NO_MLP_LAYERS,
    NUM_MLP_SLOTS,
    NUM_USED_MLP_SLOTS,
    PARALLEL_MLP_SLOT,
)
from track_1_short.model.moe import (
    MOE_ANVIL_MARGIN,
    MOE_AUX,
    MOE_EXPERTS,
    MOE_HIDDEN,
    MOE_LAYERS,
    MOE_TOPK,
)
from track_1_short.model.prefix_prediction import build_prefix_table_bucket
from track_1_short.ngram_table import (
    MAX_CYCLE_STEPS,
    NGRAM_DIM,
    NGRAM_VOCAB_SIZE,
    NgramTable,
    is_update_step,
    ngram_row_ids,
)
from track_1_short.optim.anvil import ANVIL_MAPS, FROBENIUS_MARGIN
from track_1_short.perf.cuda_graphs.baked_addresses import assert_addresses_unchanged, baked_addresses
from track_1_short.perf.cuda_graphs.capture_plan import plan_warmup, step_graph_key
from track_1_short.perf.cuda_graphs.fp8_refresh_graphs import Fp8RefreshGraphs
from track_1_short.perf.cuda_graphs.optimizer_graphs import AnvilBankGraphs, assert_banks_alias_live_state
from track_1_short.perf.cuda_graphs.step_graphs import StepGraphs
from track_1_short.perf.deferred_gathers import DEFERRED_LABELS, DeferredGathers
from track_1_short.perf.kernels import cplm, mlp_g3, moe_mlp, sampled_head
from track_1_short.perf.kernels.cross_entropy import (
    CE_KERNEL_VOCAB_SIZE,
    ce_fwd_bwd_kernel,
    ce_fwd_bwd_lut_kernel,
    check_ce_lut_matches_plain,
)
from track_1_short.perf.kernels.mlp import prime_stage_cache
from track_1_short.perf.kernels.moe_mlp import prime_grouped_stage_cache
from track_1_short.perf.kernels.sampled_cross_entropy import SAMPLED_CE_KERNELS, SAMPLED_CE_LUT_KERNELS
from track_1_short.perf.pinned_batches import PinnedBatchStaging
from track_1_short.perf.row_prefetch import PrefetchStaging, RowPrefetch
from track_1_short.perf.value_embed_pull import ValueEmbedPull
from track_1_short.doc_cache import EDGES as DOC_EDGES, NBINS as DOC_BINS, ORDERS as DOC_ORDERS, doc_components
from track_1_short.exact_counts import (NBINS as EC_NBINS, ORDERS as EC_ORDERS, ChainFit, ExactCounts,
                                        chain_prob, components, context_counts, gate_L, precompile_exact_counts)
from track_1_short.retrieval import TRAIN_ENTRIES, VAL_ENTRIES, OnlineCache, ValidationCache, blank, table_vote
from track_1_short.sampled_softmax import ALL_CANDIDATE_COUNTS, SampledSoftmax
from track_1_short.schedule import TrainingSchedule
from track_1_short.tail_average import TailAverages
from track_1_short.training import TrainingManager

# One compiled graph per (stage, sampled-softmax P, train/eval) combination: 6 train graphs (stages 0, 1, 3,
# 4 and stage 2 at two P values), the same 6 under no_grad (the step graphs' self-checks) and the eval
# graph of each validation's window configuration (only the final one in the record run).
dynamo.config.recompile_limit = 64
# Step lines in the timed loop (console and log): every Nth step, plus the last two (record #360).
PRINT_EVERY = 25


def train_step(training_manager, step_graphs, row_prefetch, sampled_softmax, batches, deferred_gathers,
               online_cache, step: int, lm_head_f8_col, prefetch_next: bool, loss_log: torch.Tensor | None = None):
    """One optimizer step on one microbatch: requantize for the previous update, forward/backward, update.

    The forward and backward are CUDA-graph replays of the compiled model's training loss
    (perf/cuda_graphs/step_graphs.py; the warmup's first visit of each configuration captures them).
    With `prefetch_next`, the next step's sampled-softmax candidates are built on the prep thread
    while this step's optimizer runs. The n-gram rows and value_embeds rows of the step's update cycle
    were pulled into the model's cache and replica at the previous table update; at an update step the
    next cycle's pulls run alongside (perf/row_prefetch.py). The optimizer leaves the bank gathers in
    flight; the next step waits them and refreshes the fp8 weight caches (perf/deferred_gathers.py).
    """
    # Peek, not take: the row pulls for this step's cycle read this batch too. Taken at the end.
    batch = batches.peek(step)
    ngram_table = row_prefetch.ngram
    ngram_slots = row_prefetch.forward_slots(step, batch.ngram_ids)
    # This step's sampled-softmax candidate set starts uploading on its copy stream first, so the copy
    # runs under the flush below (no-op on full-softmax steps).
    sampled_softmax.upload(step, batch.targets_cpu)
    # The last moment before the first reader of the banks: wait the previous step's gathers and
    # refresh the fp8 weights.
    deferred_gathers.flush()
    # Before the forward, after the lm_head fp8 refresh just above: the candidates' lm_head rows. None on
    # full-softmax steps.
    sampled_loss = sampled_softmax.gather(step, lm_head_f8_col)
    ret_rows = (online_cache.rows(step, batch.inputs.numel()) if online_cache is not None
                else blank(batch.inputs.numel(), TRAIN_ENTRIES * batch.inputs.numel(), batch.inputs.device))
    step_graphs.forward(step, batch, ngram_slots, training_manager.get_forward_args(sampled_loss), ret_rows)
    if loss_log is not None:
        loss_log[step].copy_(step_graphs.current.loss.detach())
    # Eager, between the two replays: the next cycle's row-id exchange hides under the backward.
    row_prefetch.after_forward(step)
    # EXACT_LEVERS=rsearly: the bank reduce-scatters go out the moment the backward replay is queued (optim/anvil.py).
    launch_reduces = functools.partial(training_manager.optimizer.launch_early_reduces,
                                       do_adam=training_manager.is_adam_step(step),
                                       table_event=row_prefetch.is_update(step)) if RS_EARLY else None
    ngram_grad = step_graphs.backward(launch_reduces, do_adam=training_manager.is_adam_step(step))
    ngram_table.accumulate_grad(ngram_slots, step_graphs.hold_ngram_grad(
        ngram_grad, pending=len(ngram_table.pending), event_this_step=row_prefetch.is_update(step)))
    sampled_softmax.mark_readers_done()
    row_prefetch.post_prep(step)
    if prefetch_next:
        sampled_softmax.prefetch(step + 1, batches.peek(step + 1).targets_cpu)
    gathers = training_manager.step_optimizers(step, row_prefetch, DEFERRED_LABELS)
    # lm_head is Adam-updated, i.e. only on Adam steps, so its fp8 copies only change then.
    deferred_gathers.hand_over(gathers, refresh_lm=training_manager.is_adam_step(step))
    batches.take(step)


def main():
    args = Hyperparameters()
    if 'RUN_ID' in os.environ:
        args.run_id = os.environ['RUN_ID']
    if 'TRAIN_FILES' in os.environ:
        args.train_files = os.environ['TRAIN_FILES']
    if 'VAL_FILES' in os.environ:
        args.val_files = os.environ['VAL_FILES']
    env = setup_distributed()
    retrieval_group = dist.new_group(backend='gloo')
    if args.train_seed is not None:
        torch.manual_seed(args.train_seed)

    # Tokens per rank of the largest training batch, and of a validation batch.
    max_step_tokens = max(s.batch_size for s in TRAINING_STAGES) // env.world_size
    val_tokens_per_rank = args.val_batch_size // env.world_size
    # Pinned slots for every batch's H2D copies, training and validation (perf/pinned_batches.py), sized
    # for the largest batch per rank either reads.
    batch_tokens = [s.batch_size // env.world_size for s in TRAINING_STAGES] + [val_tokens_per_rank]
    batch_staging = PinnedBatchStaging(max(batch_tokens), max(map(cu_seqlens_rows, batch_tokens)), env.device)

    def train_loader(first_shard: FirstShardStart | None = None):
        return distributed_data_generator(
            args.train_files, TRAINING_STAGES[0].batch_size, TRAINING_STAGES[0].train_max_seq_len, batch_staging,
            first_shard=first_shard,
        )

    def val_loader():
        return distributed_data_generator(args.val_files, args.val_batch_size, -1, batch_staging, align_to_bos=False)

    training_schedule = TrainingSchedule(
        TRAINING_STAGES, args.num_scheduled_iterations, args.num_extension_iterations, device=env.device,
        cooldown_frac=LR_COOLDOWN_FRAC, split_embed_stage=SPLIT_EMBED_STAGE, ws_post_yarn_ext=WS_POST_YARN_EXT,
    )

    print0, flush_log = start_run_log(env.master_process, args.run_id)
    log_environment(print0, code)
    flush_log()

    ########################################
    #          Model and optimizer         #
    ########################################
    model: nn.Module = GPT(
        vocab_size=50257,
        num_layers=11,
        num_heads=6,
        head_dim=128,
        model_dim=768,
        max_seq_len=max(max_step_tokens, val_tokens_per_rank),
        ngram_dim=NGRAM_DIM,
        ngram_cache_rows=max(2 * val_tokens_per_rank, 2 * MAX_CYCLE_STEPS * max_step_tokens),
        world_size=env.world_size,
        rank=env.rank,
        device=env.device,
    ).cuda()
    assert model._moe_f8_col.stride() == (model._moe_f8_col.size(1) * model._moe_f8_col.size(2), 1, model._moe_f8_col.size(1)), \
        f"[moe] the column-major expert cache lost its layout in .cuda(): stride {model._moe_f8_col.stride()}"
    attn_widths = {layer: (model.attn_qk_dim(layer), model.attn_v_dim(layer)) for layer in ATTN_BANK_ORDER}
    print0(
        f"attention heads={model.num_heads} (qk, v) head widths by layer, in bank order={attn_widths} "
        f"seed={'random' if args.train_seed is None else args.train_seed} "
        f"steps={training_schedule.total_steps} stage boundaries={training_schedule.boundaries}"
    )
    model.cast_matrix_weights_bf16()
    n_dense_moe = sum(p.numel() for p in model.parameters())
    n_total_params = n_dense_moe + NGRAM_VOCAB_SIZE * NGRAM_DIM
    assert 500_000_000 < n_total_params < 2_000_000_000, f'total_params={n_total_params:,} outside (500M, 2B)'
    print0(f'[params] dense+MoE={n_dense_moe:,} ngram={NGRAM_VOCAB_SIZE:,}x{NGRAM_DIM} ({NGRAM_VOCAB_SIZE*NGRAM_DIM:,}) total={n_total_params:,} val_tokens={args.val_tokens:,} canon_mask={os.environ.get("CANON_MASK", "0")}', console=True)
    # The effective configuration (everything but the step count and the seed is fixed in the code).
    growth_steps = training_schedule.total_steps - args.num_scheduled_iterations - args.num_extension_iterations
    print0(f"[config] steps {args.num_scheduled_iterations} scheduled + {growth_steps} growth + "
           f"{args.num_extension_iterations} extension = {training_schedule.total_steps}; "
           f"seed {'random' if args.train_seed is None else args.train_seed}; train files {args.train_files}", console=True)
    print0(f"[config] MoE {MOE_EXPERTS} experts x h{MOE_HIDDEN}, top-{MOE_TOPK}, layers {MOE_LAYERS}, aux {MOE_AUX}; "
           f"ANVIL {len(ANVIL_MAPS)}-map cascade, expert-bank margin {MOE_ANVIL_MARGIN} (dense banks {FROBENIUS_MARGIN}); "
           f"skipped layers {sorted(NO_MLP_LAYERS)}, attention-less layers {sorted(NO_ATTN_LAYERS)}, no attention output gate; "
           f"n-gram table {NGRAM_VOCAB_SIZE} x {NGRAM_DIM} on normalized token ids (PR #375); "
           f"CPLM copy band {cplm.COPY_BLOCK} train / {model.copy_eval_block} val; canonical mask on", console=True)
    print0(f"[moe] moe_bank {tuple(model.moe_bank.shape)}; mlp_bank {tuple(model.mlp_bank.shape)}: slot by dense layer "
           f"{MLP_SLOT_OF_LAYER}, parallel slot {PARALLEL_MLP_SLOT}, "
           f"{NUM_MLP_SLOTS - NUM_USED_MLP_SLOTS} frozen padding slots", console=True)
    for param in model.parameters():
        dist.broadcast(param.detach(), 0)
    dist.broadcast(model.ngram_sign_pool, 0)  # buffer, not in parameters()
    # The hashed n-gram table: 1/world_size of its rows on each rank, with its own sparse Adam. Not a
    # model parameter, so neither the broadcast above nor the state_dict below ever holds it.
    ngram_table = NgramTable(model.ngram_cache, max_step_tokens=max_step_tokens,
                             max_events=training_schedule.total_steps,
                             rank=env.rank, world_size=env.world_size, device=env.device, group=env.ngram_group)
    # The row prefetch's pinned upload rings and prep thread, allocated and started off the clock.
    prefetch_staging = PrefetchStaging(max_ngram_rows=2 * MAX_CYCLE_STEPS * max_step_tokens,
                                       max_value_embed_rows=model.value_embeds.shape[0], device=env.device)
    model.quantize_attn_fp8()
    model.quantize_mlp_fp8(refresh_lm=True)
    model.quantize_moe_full()  # MoE: every rank holds the whole bank here
    # The fused MLP kernel picks its pipeline depth by trial launch, which cannot run under compile.
    prime_stage_cache()
    # The grouped fp8 MoE kernels' num_stages, likewise before compile (g3_k: the grouped G3 kernel is compiled for
    # this K and compared with the Triton one; MOE_G3 stays on only if they agree).
    prime_grouped_stage_cache(MOE_EXPERTS, MOE_TOPK, g3_k=model.lm_head.in_features)
    print0(f"[exact-levers] EXACT_LEVERS={','.join(sorted(EXACT_LEVERS)) or 'none'}", console=True)
    # The kernels the record runs on. Each of them can fall back to a slower Triton path in silence (a missing Gluon, a
    # priming comparison that failed), so the run refuses to start without them.
    print0(f"[kernels] dense G3 (Gluon fused linear-relu-square) {mlp_g3._g3_ok[0]}, "
           f"G3 forward ping-pong {mlp_g3._G3_PP[0]}, grouped MoE G3 {moe_mlp.MOE_G3}, "
           f"CPLM LUT cross-entropy {cplm.CPLM_LUT}", console=True)
    assert mlp_g3._g3_ok[0], "[kernels] the dense G3 (Gluon) kernel is not active: priming fell back to Triton"
    assert mlp_g3._G3_PP[0] == 1, f"[kernels] the G3 forward ping-pong is not active (_G3_PP = {mlp_g3._G3_PP[0]})"
    assert moe_mlp.MOE_G3, "[kernels] the grouped MoE G3 kernel is not active: moe_g3 is missing or its priming comparison failed"
    assert cplm.CPLM_LUT, "[kernels] the CPLM LUT cross-entropy kernel is not active"

    # Early steps train on a sampled softmax (see track_1_short/sampled_softmax.py).
    sampled_softmax = SampledSoftmax(
        training_schedule, model.vocab_size, model_dim=model.lm_head.in_features, max_rows=max_step_tokens,
        rank=env.rank, world_size=env.world_size, device=env.device,
    )
    print0(f"sampled softmax: P by step change {[(s, sampled_softmax.counts[s]) for s in [0, *sampled_softmax.count_change_steps()]]}")
    sampled_head.init(env.device, env.rank)  # the sampled lm_head dW's counter, one per rank
    print0(f"[sampled-head] dW of the LM head sampled 1 row in {sampled_head.GROUP} (positive part) at >= "
           f"{sampled_head.MIN_ROWS} rows; negative part, <copy> and dX exact (PR #371/#382)", console=True)
    cplm.cplm_init(ALL_CANDIDATE_COUNTS)  # the CPLM CE kernels (full vocabulary + every candidate count): nvrtc, untimed
    assert set(cplm.CPLM_CE_KERNELS) == set(cplm.CPLM_LUT_KERNELS) == {CE_KERNEL_VOCAB_SIZE, *ALL_CANDIDATE_COUNTS}
    assert cplm.check_stratified_cplm_lut_matches_torch(), "[kernels] stratified CPLM LUT CE kernel failed startup verification"
    # Untimed, a few milliseconds: the 256-entry-table CE kernels must reproduce the plain kernels byte for byte (losses
    # and e5m2 gradients), at the full width and at every sampled-softmax width.
    assert check_ce_lut_matches_plain(ce_fwd_bwd_lut_kernel, ce_fwd_bwd_kernel, CE_KERNEL_VOCAB_SIZE),         "[kernels] the LUT cross-entropy kernel differs from the plain one at the full vocabulary"
    for p in ALL_CANDIDATE_COUNTS:
        assert check_ce_lut_matches_plain(SAMPLED_CE_LUT_KERNELS[p], SAMPLED_CE_KERNELS[p], p),             f"[kernels] the LUT cross-entropy kernel differs from the plain one at width {p}"
    print0(f"[cplm] copy-sink pointer mixture, d=128 qk-normed, band {cplm.COPY_BLOCK} train / "
           f"{model.copy_eval_block} val; steps {training_schedule.total_steps}; CE kernels {sorted(cplm.CPLM_CE_KERNELS)}; "
           f"LUT == plain CE kernels byte for byte", console=True)

    uncompiled_model = model  # the CUDA-graph owners read and set attributes on the module itself
    model: nn.Module = torch.compile(model, dynamic=False, fullgraph=True)
    # The ANVIL bank updates run through their CUDA graphs once captured (eagerly before); so does the
    # experts' fp8 publication that follows moe_bank's update (Fp8RefreshGraphs.publish_moe).
    optimizer_graphs = AnvilBankGraphs(env.device)
    fp8_refresh = Fp8RefreshGraphs(uncompiled_model)
    training_manager = TrainingManager(model, training_schedule, bank_update=optimizer_graphs.update,
                                       moe_publish=fp8_refresh.publish_moe, late_group=env.ngram_group)
    # value_embeds' gradient buffer, row-sparse update and replica pulls, on the n-gram table's cycles.
    value_embed_pull = ValueEmbedPull(model.value_embeds, model.vocab_size, training_manager.optimizer,
                                      rank=env.rank, world_size=env.world_size, device=env.device)
    tail_averages = TailAverages(training_manager.optimizer, env.rank, value_embed_updates=is_update_step,
                                 total_steps=training_schedule.total_steps)

    # CUDA graphs (track_1_short/perf/cuda_graphs/): the training step's forward and backward per
    # configuration, the ANVIL bank updates, and the fp8 weight refresh. All are captured in the warmup
    # below and only replayed on the clock.
    step_keys = [step_graph_key(training_schedule, sampled_softmax.counts, s, env.world_size)
                 for s in range(training_schedule.total_steps)]
    step_graphs = StepGraphs(model, training_manager.optimizer, step_keys, ngram_table, value_embed_pull,
                             max_step_tokens, env.device)
    deferred_gathers = DeferredGathers(value_embed_pull, fp8_refresh)

    ########################################
    #            Warmup kernels            #
    ########################################
    warmup_t0 = time.perf_counter()
    print0("Compiling model, warming up kernels and capturing CUDA graphs...", console=True)
    # Warmup the training kernels, then re-initialize the state so we aren't cheating. The n-gram
    # table (16 GB per rank) is not copied: it starts at zero, so ngram_table.reset() restores it.
    initial_state = dict(model=copy.deepcopy(model.state_dict()),
                         optimizer=training_manager.get_state())  # save the initial state

    # Each stage start and each sampled-softmax count change begins a new compiled graph.
    transition_steps = sorted(set(training_manager.get_transition_steps()) | set(sampled_softmax.count_change_steps()))
    # first and last pair of steps in each transition, plus the first Adam steps after the embed split
    # (a new optimizer path for embed)
    split_step = training_schedule.split_step
    compile_steps = sorted({0, 1} | {s + offset for s in transition_steps for offset in [-2, -1, 0, 1] if s + offset >= 2}
                           | {split_step + offset for offset in [1, 2, 3] if split_step + offset < training_schedule.total_steps})
    # Plus the visits the graph captures and their self-checks need (perf/cuda_graphs/capture_plan.py).
    capture_plan = plan_warmup(compile_steps, step_keys, training_manager.is_adam_step, FP8_EXACT_SCALE_CALLS)
    warmup_steps = capture_plan.steps
    assert split_step in warmup_steps, "the embed split must happen during warmup for the steps after it to be warm"
    sampled_softmax.assert_warmup_covers(warmup_steps)
    print0(f"Sampling steps {warmup_steps} for warmup; {len(capture_plan.visits)} step-graph configurations "
           f"(warmup visits {sorted(capture_plan.visits.values())}); optimizer graphs captured at step "
           f"{warmup_steps[capture_plan.optimizer_capture_at]}, fp8 refresh graphs at step "
           f"{warmup_steps[capture_plan.fp8_capture_at]}", console=True)
    warmup_batches = ScheduledBatches(train_loader(), training_schedule, steps=warmup_steps)
    # The warmup runs the same row prefetch over its (non-consecutive) steps. The tables update on
    # every Adam step there, so every warmup cycle fits the cache; the cadence only changes scalars.
    warmup_prefetch = RowPrefetch(ngram_table, value_embed_pull, warmup_batches, warmup_steps,
                                  training_manager.is_adam_step, prefetch_staging)
    for position, step in enumerate(warmup_steps):
        training_manager.advance_schedule(step)
        deferred_gathers.flush()
        # The tail captures, between steps with nothing in flight (see capture_plan.py for the positions).
        if position == capture_plan.optimizer_capture_at:
            optimizer_graphs.capture([training_manager.optimizer.banks[label] for label in training_manager.work_order
                                      if label in training_manager.optimizer.banks])
        if position == capture_plan.fp8_capture_at:
            fp8_refresh.capture()
        # Warmup steps are not consecutive, so no sampled-softmax build is prefetched.
        train_step(training_manager, step_graphs, warmup_prefetch, sampled_softmax, warmup_batches, deferred_gathers,
                   None, step, uncompiled_model.lm_head_f8_col, prefetch_next=False)
    deferred_gathers.flush_final()  # the reset below requantizes from the restored weights
    warmup_prefetch.close()
    # Synthetic-input no-grad validation prewarm (off the clock, zero access to fineweb_val).
    val_prewarm_t0 = time.perf_counter()
    training_manager.advance_schedule(training_schedule.total_steps)
    training_manager.apply_final_ws_ext()
    training_manager.optimizer.land_bf16_replicas()
    uncompiled_model.complete_yarn_tables()
    syn_inputs = torch.randint(0, 50257, (val_tokens_per_rank,), dtype=torch.int32, device=env.device)
    syn_targets = torch.randint(0, 50257, (val_tokens_per_rank,), dtype=torch.int64, device=env.device)
    syn_seqlens = torch.full((cu_seqlens_rows(val_tokens_per_rank),), val_tokens_per_rank, dtype=torch.int32, device=env.device)
    syn_seqlens[0] = 0
    syn_slots = torch.zeros(2 * val_tokens_per_rank, dtype=torch.int32, device=env.device)
    syn_ret = blank(val_tokens_per_rank, VAL_ENTRIES * val_tokens_per_rank, env.device)
    model.eval()
    with torch.no_grad():
        model(syn_inputs, syn_targets, syn_seqlens, syn_slots, training_manager.get_forward_args(), ret=syn_ret).mean()
    model.train()
    del syn_inputs, syn_targets, syn_seqlens, syn_slots, syn_ret
    torch.cuda.synchronize()
    use_chain = os.environ.get('USE_EXACT_CHAIN', '1') == '1'
    fit_first = training_schedule.boundaries[3][0]
    fit_steps = list(range(fit_first, training_schedule.total_steps, 4))
    fit_set = set(fit_steps)
    S_fit = TRAINING_STAGES[3].batch_size // env.world_size
    F_fit = len(fit_steps) * S_fit
    K_chain = len(EC_ORDERS) + 3 + len(DOC_ORDERS)
    N_groups = len(EC_ORDERS) * EC_NBINS + 3 * EC_NBINS + len(DOC_ORDERS) * DOC_BINS
    chain_fitter = None
    if use_chain:
        precompile_exact_counts(env.device)
        chain_fitter = ChainFit(F_fit, K_chain, N_groups, env.device, d=768, world=env.world_size, rank=env.rank)
    val_prewarm_seconds = time.perf_counter() - val_prewarm_t0
    print0(f"Synthetic validation prewarm: {val_prewarm_seconds:.1f}s; Resetting Model", console=True)
    # From here a missing or unchecked graph is fatal: the timed run never captures and never falls back
    # to eager (except the fp8 refresh's exact-scale bootstrap, which the graphs never cover).
    step_graphs.seal()
    optimizer_graphs.seal()
    fp8_refresh.seal()
    torch.cuda.synchronize()
    # Every address a graph baked, before the reset: the reset must restore state in place.
    addresses = baked_addresses(uncompiled_model, training_manager.optimizer, step_graphs)
    model.zero_grad(set_to_none=True)
    model.load_state_dict(initial_state["model"])
    training_manager.reset(initial_state["optimizer"])
    ngram_table.reset()  # the shard, its Adam state, the live cycle and any unapplied gradient
    value_embed_pull.reset()  # the live cycle and any unapplied gradient; the replica was restored above
    sampled_softmax.reset()
    uncompiled_model.canon_mask.zero_()
    uncompiled_model.prefix_table.fill_(-1)
    uncompiled_model.cplm_diag.zero_()
    sampled_head.COUNTER.fill_(sampled_head.SAMPLE_RANK)
    del warmup_batches, warmup_prefetch, initial_state
    # The FP8 scales are not in the state_dict: restart them from the restored weights.
    model.rearm_fp8_bootstrap()
    model.quantize_attn_fp8()
    model.quantize_mlp_fp8(refresh_lm=True)
    model.quantize_moe_full()  # MoE: the whole bank from the restored weights, exact scales
    model.train()
    # Replay safety: nothing a graph baked moved, and the optimizer banks still alias the live state.
    assert_addresses_unchanged(addresses, baked_addresses(uncompiled_model, training_manager.optimizer, step_graphs))
    assert_banks_alias_live_state(training_manager.optimizer)
    del addresses
    torch.cuda.synchronize()
    dist.barrier()
    warmup_seconds = time.perf_counter() - warmup_t0
    warmup_info = dict(
        total_warmup_seconds=round(warmup_seconds, 2),
        val_prewarm_seconds=round(val_prewarm_seconds, 2),
        train_capture_data=f"{len(warmup_steps)} sampled steps from fineweb_train shards (for kernel compile & CUDA graph capture only)",
        val_prewarm_data="1 synthetic random-token forward pass under torch.no_grad() (zero access to fineweb_val)",
        restored_states=[
            "model parameters & buffers (state_dict deep copy)",
            "optimizer moments, velocities, step counters, split_embed flag (training_manager.reset)",
            "YaRN rotary tables (yarn.reset)",
            "sharded n-gram table weights, exp_avg_sq, last_event, adam_events (ngram_table.reset)",
            "value_embeds sparse gradient buffer & replica state (value_embed_pull.reset)",
            "sampled_softmax negative sweep & stratified RNG/counts (sampled_softmax.reset)",
            "sampled_head RNG counter (reset to SAMPLE_RANK)",
            "FP8 attention/MLP/MoE weight caches & amax bootstrap (rearm_fp8_bootstrap + quantize_*)",
            "canon_mask (zeroed), prefix_table (-1), cplm_diag (zeroed)",
            "fresh training data stream started from shard 0 token 0 after reset",
        ],
    )
    print0(f"CUDA graphs sealed in {warmup_seconds:.1f}s (synthetic val prewarm {val_prewarm_seconds:.1f}s): "
           f"{2 * len(step_graphs.captured)} step, {len(optimizer_graphs.graphs)} optimizer, "
           f"{len(fp8_refresh.captured)} fp8 refresh; all states restored", console=True)

    ########################################
    #        Training and validation       #
    ########################################
    first_shard = FirstShardStart(args.train_files)
    retrieval_schedule = [(training_schedule.lookup(s)[0].batch_size // env.world_size,
                           training_schedule.lookup(s)[0].train_max_seq_len) for s in range(training_schedule.total_steps)]

    # The canonical mask is only needed by the final validation, so every rank builds it in a child
    # process while we train, and model.canon_mask stays all-zero == no masking until then, which
    # is what the intermediate validations run with. Only the buffer is allocated here; the build
    # is started below the clock, so its whole cost -- not just its use -- lands in the timed region.
    use_canon = os.environ.get("CANON_MASK", "0") == "1"
    canon_mask_builder = BackgroundCanonicalMask(model.vocab_size, owner=(env.rank == 0), print0=print0,
                                                 broadcast_from_owner=True) if use_canon else None
    # upload the mask after the last intermediate validation
    canon_upload_from = max((s for s in range(training_schedule.total_steps) if s % args.val_loss_every == 0),
                            default=0) if args.val_loss_every > 0 else 0

    # the final validation's batches, prepared on the host from mid-run
    val_prefetch = ValPrefetch(args.val_files, args.val_batch_size, args.val_tokens, env.device)
    val_prefetch_at = training_schedule.total_steps // 2

    # No cyclic GC inside the timed loop: a multi-ms generation-2 pause on one rank stalls every rank at
    # the next collective. What survives until now is frozen out of all future scans; the garbage the
    # loop makes is collected at each validation, with the clock stopped (record #360).
    gc.collect()
    gc.freeze()
    gc.disable()

    # From here a window change rebuilds only the rotary rows a training step reads; each validation
    # completes the tables first (model/attention.py Yarn; record #360). Warmup rebuilt them whole.
    uncompiled_model.limit_yarn_rebuild(max_step_tokens)

    training_time_ms = 0
    loss_log = torch.zeros(training_schedule.total_steps, device=env.device)
    course_val = []
    # Start the clock on every rank at once (PRs #390/#391): without this barrier the ranks reach the
    # clock at different times and a rank's clock would run while it waits for another rank's pre-clock work.
    barrier_start = time.perf_counter()
    dist.barrier()
    print0(f"[barrier] rank 0 waited {1000 * (time.perf_counter() - barrier_start):.1f} ms before the clock start", console=True)
    # start the clock
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    course_t0 = t0
    # All retrieval allocation, disk reads, StreamIndex & SlotIndex builds happen strictly ON THE CLOCK.
    first_shard.start()
    online_cache = OnlineCache(args.train_files, retrieval_schedule, env.rank, env.world_size, env.device,
                               MAX_CYCLE_STEPS + 4, retrieval_group)
    val_cache = ValidationCache(args.train_files, args.val_index_shards, retrieval_group, print0)
    online_cache.start()
    val_cache.start(after=online_cache.ready, clock_t0=course_t0)
    exact_counts = None
    exact_fit_records = []
    if use_chain:
        # ExactCounts queries: exact 10,000,000 val targets + world_size * F_fit training fit positions.
        # Segment starts prevent contexts crossing validation chunks or fit-step boundaries.
        V_q = args.val_tokens
        q_total = V_q + env.world_size * F_fit
        qi = torch.arange(q_total, device=env.device)
        q_chunk = torch.where(qi < V_q, (qi // val_tokens_per_rank) * val_tokens_per_rank,
                              V_q + ((qi - V_q) // S_fit) * S_fit)
        exact_counts = ExactCounts(glob.glob(args.train_files), exclude=2,
                                   rank=env.rank, world=env.world_size, device=env.device, q_chunk=q_chunk)
        exact_counts.load_corpus()
    batches = ScheduledBatches(train_loader(first_shard), training_schedule,
                               steps=range(training_schedule.total_steps), on_fetch=online_cache.submit)
    row_prefetch = RowPrefetch(ngram_table, value_embed_pull, batches, range(training_schedule.total_steps),
                               is_update_step, prefetch_staging)
    if canon_mask_builder is not None:
        canon_mask_builder.start()
    # Prefix-token table build, inside the timed region. The tokenizer was loaded at import
    # (get_encoding is cached in tiktoken's registry), so this pays only the table construction,
    # split across ranks: each builds one token bucket and the max over ranks is the whole table.
    # In-place copy and reduce keep the buffer's tensor identity, which the compiled graph holds.
    model.prefix_table.copy_(build_prefix_table_bucket(model.vocab_size, bucket=env.rank, num_buckets=env.world_size))
    dist.all_reduce(model.prefix_table, op=dist.ReduceOp.MAX)
    # The candidate build maps prefix targets on the host.
    sampled_softmax.set_prefix_table(model.prefix_table.cpu().numpy())
    # begin training
    for step in range(training_schedule.total_steps + 1):
        last_step = (step == training_schedule.total_steps)
        training_manager.advance_schedule(step)
        # --------------- VALIDATION SECTION -----------------
        if last_step or (args.val_loss_every > 0 and step % args.val_loss_every == 0):
            # The deferred gathers land first: validation reads the banks and, at the last step, ships
            # into them.
            ship_works = []
            if last_step:
                val_batches = val_prefetch.batches()
                # The final fp8 refresh is skipped, not moved off the clock: its one consumer is a
                # training forward, and the run ends after this validation.
                deferred_gathers.flush_final()
                training_manager.apply_final_ws_ext()
                # Overlap sharded tail-average all-gathers with canonical mask broadcast and val n-gram pulls (PR #415).
                ship_works = tail_averages.ship(async_gather=True)
                if canon_mask_builder is not None:
                    canon_mask_builder.wait()
                    canon_mask_builder.collect(model.canon_mask)
            else:
                deferred_gathers.flush()
                training_manager.optimizer.land_bf16_replicas()  # MoE: the validation reads the bf16 experts
                # On the clock: only the live cycle's rows of each value_embeds replica are current, and
                # validation reads every token (perf/value_embed_pull.py).
                value_embed_pull.gather_replica()
            uncompiled_model.complete_yarn_tables()
            # On the clock (record #360): the table has no replica, so reading the val batches and pulling
            # their n-gram rows is part of the run's cost. The cache holds one batch, so the untimed loop
            # below lands each batch's rows again (same routes, no new exchange) right before its forward.
            val_steps = (args.val_tokens + args.val_batch_size - 1) // args.val_batch_size
            if not last_step:
                val_loader_iter = val_loader()
                val_batches = [next(val_loader_iter) for _ in range(val_steps)]
                del val_loader_iter
            assert len(val_batches) == val_steps
            val_pulls = ngram_table.eval_pulls([batch.ngram_ids for batch in val_batches])
            for w in ship_works:
                w.wait()
            if last_step and canon_mask_builder is not None:
                canon_mask_builder.wait_broadcast()
                canon_mask_builder.release(model.canon_mask)
            val_cache.wait()
            val_rows_iter = val_cache.rows([(b.inputs_cpu, vc) for b, vc in zip(val_batches, val_prefetch.valid_counts)], env.device)
            use_vote = os.environ.get("USE_TABLE_VOTE", "1") == "1"
            pre_eval_ms = 1000 * (time.perf_counter() - course_t0)

            chain_state = None
            if use_chain:
                # 1. Populate ExactCounts query buffers: exact 10,000,000 val targets + all ranks' fit steps
                val_raw_host = np.fromfile(args.val_files, dtype=np.uint16, offset=1024, count=args.val_tokens + 1)
                vt_dev = torch.from_numpy(val_raw_host.astype(np.int32)).to(env.device)
                exact_counts.q_tok[:args.val_tokens].copy_(vt_dev[:-1])
                exact_counts.q_tgt[:args.val_tokens].copy_(vt_dev[1:])
                f_inp = torch.cat([r[0] for r in exact_fit_records])
                f_tgt = torch.cat([r[1] for r in exact_fit_records])
                f_inp_cpu = np.concatenate([r[2] for r in exact_fit_records])
                f_tgt_cpu = np.concatenate([r[3] for r in exact_fit_records])
                f_p = torch.cat([r[4] for r in exact_fit_records])
                f_h = torch.cat([r[5] for r in exact_fit_records])
                all_f_inp = torch.empty(env.world_size * F_fit, dtype=torch.int32, device=env.device)
                all_f_tgt = torch.empty(env.world_size * F_fit, dtype=torch.int32, device=env.device)
                dist.all_gather_into_tensor(all_f_inp, f_inp)
                dist.all_gather_into_tensor(all_f_tgt, f_tgt)
                exact_counts.q_tok[args.val_tokens:].copy_(all_f_inp)
                exact_counts.q_tgt[args.val_tokens:].copy_(all_f_tgt)
                # 2. Scan 101 disjoint training shards on GPU (each rank scans 1/4) & all-reduce exact 2..8-gram counts
                exact_counts.count()
                dist.all_reduce(exact_counts.out, op=dist.ReduceOp.SUM)
                # 3. Build fit-step extra links: SlotIndex(6/10/20) + DocChain(0,1,2,3,4,8,16)
                f_slot_cnt = val_cache.index.query_counts(
                    np.ascontiguousarray(f_inp_cpu, dtype=np.uint16),
                    np.ascontiguousarray(f_tgt_cpu, dtype=np.uint16),
                ).reshape(-1, 6)
                f_sc = torch.from_numpy(f_slot_cnt).to(env.device)
                f_slot_links = []
                for lv in range(3):
                    N_lv, C_lv = f_sc[:, lv].float(), f_sc[:, 3 + lv].float()
                    q_lv = torch.where(N_lv > 0, C_lv / N_lv.clamp_min(1), 0.0)
                    g_lv = torch.where(N_lv > 0, torch.clamp(torch.floor(torch.log2(N_lv.clamp_min(1))), 0, EC_NBINS - 1).long(), -1)
                    f_slot_links.append((q_lv, g_lv, EC_NBINS))
                doc_edges = torch.tensor(DOC_EDGES, device=env.device)
                f_first = (torch.arange(F_fit, device=env.device) % S_fit) == 0
                f_doc_links = doc_components(f_inp, f_tgt, f_first, doc_edges)
                fit_offs = torch.arange(args.val_tokens + env.rank * F_fit, args.val_tokens + (env.rank + 1) * F_fit, device=env.device)
                fN, fC = context_counts(exact_counts.out, fit_offs)
                fQ, fG, _ = components(fN, fC, f_slot_links + f_doc_links)
                # 4. Fit convex mixture weights via 10 Diagonal Newton steps + 100 Adam steps for hidden-state gate
                exact_lam = chain_fitter.em(f_p, fQ, fG)
                g_theta, g_W, g_b = chain_fitter.gate(f_h, f_p, fQ, fG, exact_lam)
                chain_state = dict(exact_lam=exact_lam.cpu(), gate_theta=g_theta.cpu(), gate_W=g_W.cpu(), gate_b=g_b.cpu(),
                                   n_groups=N_groups, k_chain=K_chain)

            model.eval()
            val_nll_net = torch.zeros((), dtype=torch.float64, device=env.device)
            val_nll_vote = torch.zeros((), dtype=torch.float64, device=env.device)
            val_tok_cnt = torch.zeros((), dtype=torch.int64, device=env.device)
            uncompiled_model.cplm_diag.zero_()
            with torch.no_grad():
                for b_idx, (batch, pull, vcnt, ret_rows) in enumerate(zip(val_batches, val_pulls, val_prefetch.valid_counts, val_rows_iter)):
                    ngram_table.land(pull)
                    per_tok = model(batch.inputs, batch.targets, batch.cum_seqlens, ngram_table.slots(pull, batch.ngram_ids),
                                    training_manager.get_forward_args(), ret=ret_rows)
                    if vcnt > 0:
                        val_nll_net += per_tok[:vcnt].double().sum()
                        if use_chain:
                            g_start = b_idx * args.val_batch_size + env.rank * val_tokens_per_rank
                            v_offs = torch.arange(g_start, g_start + vcnt, device=env.device)
                            vN, vC = context_counts(exact_counts.out, v_offs)
                            v_slot_cnt = val_cache.index.query_counts(
                                np.ascontiguousarray(batch.inputs_cpu[:vcnt], dtype=np.uint16),
                                np.ascontiguousarray(batch.targets_cpu.numpy()[:vcnt], dtype=np.uint16),
                            ).reshape(-1, 6)
                            v_sc = torch.from_numpy(v_slot_cnt).to(env.device)
                            v_slot_links = []
                            for lv in range(3):
                                N_lv, C_lv = v_sc[:, lv].float(), v_sc[:, 3 + lv].float()
                                q_lv = torch.where(N_lv > 0, C_lv / N_lv.clamp_min(1), 0.0)
                                g_lv = torch.where(N_lv > 0, torch.clamp(torch.floor(torch.log2(N_lv.clamp_min(1))), 0, EC_NBINS - 1).long(), -1)
                                v_slot_links.append((q_lv, g_lv, EC_NBINS))
                            v_first = torch.zeros(vcnt, dtype=torch.bool, device=env.device)
                            v_first[0] = True
                            v_doc_links = doc_components(batch.inputs[:vcnt], batch.targets[:vcnt], v_first, doc_edges)
                            vQ, vG, _ = components(vN, vC, v_slot_links + v_doc_links)
                            vL = gate_L(uncompiled_model.fit_hidden[:vcnt], vG, g_theta, g_W, g_b, N_groups)
                            v_prob = chain_prob(torch.exp(-per_tok[:vcnt].float()), vQ, vL)
                            val_nll_vote += (-torch.log(v_prob.clamp_min(1e-30))).sum()
                        elif use_vote:
                            voted = table_vote(per_tok, val_cache.index, batch.inputs_cpu, batch.targets_cpu.numpy(), vcnt)
                            val_nll_vote += voted.double().sum()
                        else:
                            val_nll_vote += per_tok[:vcnt].double().sum()
                        val_tok_cnt += vcnt
            del val_batches, val_pulls
            dist.all_reduce(val_nll_net, op=dist.ReduceOp.SUM)
            dist.all_reduce(val_nll_vote, op=dist.ReduceOp.SUM)
            dist.all_reduce(val_tok_cnt, op=dist.ReduceOp.SUM)
            assert int(val_tok_cnt.item()) == args.val_tokens, f"scored {val_tok_cnt.item()} != {args.val_tokens}"
            val_loss_net = (val_nll_net / float(args.val_tokens)).item()
            val_loss = val_nll_vote / float(args.val_tokens)
            print0(f"[val-breakdown] val_loss_net={val_loss_net:.6f} val_loss_chain={val_loss.item():.6f} "
                   f"chain_gain={val_loss.item() - val_loss_net:+.6f} (use_chain={use_chain})", console=True)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - course_t0
            val_value = val_loss.item()
            course_val.append((step, val_value, elapsed))
            print0(f"validation_step:{step}/{training_schedule.total_steps} val_loss:{val_value:.6f} wall_clock_seconds:{elapsed:.3f}", console=True)
            print0(f"step:{step}/{training_schedule.total_steps} val_loss:{val_value:.4f} pre_eval:{pre_eval_ms:.0f}ms total_wall:{1000*elapsed:.0f}ms step_avg:{pre_eval_ms/max(step, 1):.2f}ms", console=True)
            # CPLM diagnostics (token-averaged over all ranks)
            diag = uncompiled_model.cplm_diag.clone()
            dist.all_reduce(diag)
            n_tokens = diag[0].clamp_min(1)
            print0(f"step:{step} cplm_diag nll:{diag[1]/n_tokens:.4f} lm_nll:{diag[2]/n_tokens:.4f} "
                   f"alpha:{diag[3]/n_tokens:.4f} a_sink:{diag[4]/n_tokens:.4f} copy_share:{diag[5]/n_tokens:.4f}", console=True)
            # The clock is stopped: flush the log and collect the loop's garbage here.
            flush_log()
            gc.collect()
            model.train()
            # start the clock again
            torch.cuda.synchronize()
            t0 = time.perf_counter()

        if last_step:
            # The checkpoint has no n-gram table: it is sharded across ranks and this saves rank 0 only.
            if env.master_process and args.save_checkpoint:
                log = dict(step=step, code=code, model=model.state_dict(), optimizer=training_manager.get_state())
                os.makedirs(f"logs/{args.run_id}", exist_ok=True)
                torch.save(log, f"logs/{args.run_id}/state_step{step:06d}.pt")
            # the last step only has the validation loop, so break to avoid training
            break

        # --------------- TRAINING SECTION -----------------
        if use_chain and step in fit_set:
            _fb = batches.peek(step)
            _f_inp_cpu = _fb.inputs_cpu.copy()
            _f_tgt_cpu = _fb.targets_cpu.numpy().copy()
            _f_inp = _fb.inputs.clone()
            _f_tgt = _fb.targets.int().clone()
        train_step(training_manager, step_graphs, row_prefetch, sampled_softmax, batches, deferred_gathers,
                   online_cache, step, uncompiled_model.lm_head_f8_col, prefetch_next=step + 1 < training_schedule.total_steps,
                   loss_log=loss_log)
        if use_chain and step in fit_set:
            exact_fit_records.append((_f_inp, _f_tgt, _f_inp_cpu, _f_tgt_cpu,
                                      torch.exp(-uncompiled_model.fit_tok_loss[:S_fit].clone()),
                                      uncompiled_model.fit_hidden[:S_fit].clone()))
        tail_averages.tick(step)
        if canon_mask_builder is not None and step >= canon_upload_from:
            canon_mask_builder.poll_upload(model.canon_mask)
        if step == val_prefetch_at:
            val_prefetch.start()

        # logging, thinned to every PRINT_EVERY steps and the last two
        if (step + 1) % PRINT_EVERY == 0 or step + 1 >= training_schedule.total_steps - 1:
            approx_training_time_ms = 1000 * (time.perf_counter() - course_t0)
            print0(f"step:{step+1}/{training_schedule.total_steps} train_time:{approx_training_time_ms:.0f}ms step_avg:{approx_training_time_ms/(step + 1):.2f}ms", console=True)

    gc.enable()
    total = training_schedule.total_steps
    toks = [training_schedule.lookup(i)[0].batch_size // env.world_size for i in range(total)]
    losses = (loss_log.double().cpu() / torch.tensor(toks, dtype=torch.float64)).tolist()
    out_dir = os.environ.get("COURSE_OUT", "runs")
    model_out = os.path.join(out_dir, f"{args.run_id}_model")
    if env.master_process:
        os.makedirs(model_out, exist_ok=True)
    dist.barrier()
    if os.environ.get("SAVE_MODEL", "1") == "1":
        # Each rank saves its own <850MB n-gram shard in parallel (avoids >2GB FUSE write bugs & 3.3GB gather).
        ng_path = os.path.join(model_out, f"ngram-{env.rank:02d}.pt")
        torch.save(ngram_table.shard.detach().cpu(), ng_path)
    if env.master_process:
        val_at = {st: (v, sec) for st, v, sec in course_val}
        with open(os.path.join(out_dir, f"{args.run_id}.training"), "w") as f:
            for i in range(1, total + 1):
                f.write(f"step:{i}/{total} train_loss:{losses[i - 1]:.6f}\n")
                if i in val_at:
                    v, sec = val_at[i]
                    f.write(f"validation_step:{i}/{total} val_loss:{v:.6f} wall_clock_seconds:{sec:.3f}\n")
        final_step, final_loss, final_sec = course_val[-1]
        metrics = dict(
            run_id=args.run_id, world_size=env.world_size, steps=total,
            num_scheduled_iterations=args.num_scheduled_iterations,
            num_extension_iterations=args.num_extension_iterations,
            stage_batch_sizes=[st.batch_size for st in TRAINING_STAGES],
            tokens_seen=sum(training_schedule.lookup(i)[0].batch_size for i in range(total)),
            val_tokens=args.val_tokens, val_batch_size=args.val_batch_size,
            val_loss=final_loss, wall_clock_seconds=final_sec, qualified=final_loss <= 3.28,
            model_params=n_dense_moe, ngram_rows=NGRAM_VOCAB_SIZE, ngram_dim=NGRAM_DIM,
            ngram_params=NGRAM_VOCAB_SIZE * NGRAM_DIM, total_params=n_total_params,
            canon_mask=use_canon, lr_scale=float(os.environ.get("LR_SCALE", "1.0")),
            val_loss_net=val_loss_net, use_table_vote=use_vote,
            val_index_shards=args.val_index_shards, retrieval_audit=val_cache.index_audit,
            sampled_p_mode=os.environ.get("SAMPLED_P_MODE", "balanced"),
            warmup=warmup_info, val_records=course_val,
        )
        with open(os.path.join(out_dir, f"{args.run_id}.metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
        print0(f"CourseMetrics: {json.dumps({k: v for k, v in metrics.items() if k != 'val_records'})}", console=True)
        if os.environ.get("SAVE_MODEL", "1") == "1":
            state = {k: v.detach().cpu() for k, v in uncompiled_model.state_dict().items() if k != "ngram_cache"}
            dense_ckpt = dict(
                model=state,
                canon_mask=uncompiled_model.canon_mask.detach().cpu() if use_canon else None,
                ngram_rows=NGRAM_VOCAB_SIZE, ngram_dim=NGRAM_DIM, ngram_shards=env.world_size,
                chain_state=chain_state,
                metrics={k: v for k, v in metrics.items() if k != "val_records"},
            )
            torch.save(dense_ckpt, os.path.join(model_out, "dense.pt"))
            print0(f"saved sharded weights to {model_out} (dense.pt + ngram-00..{env.world_size-1:02d}.pt)", console=True)
    dist.barrier()
    if args.run_evals:
        model.eval()
        from evals import hellaswag

        def ngram_cache_slots(inputs):
            """hellaswag's get_bigram_hash hook: pulls the tokens' n-gram rows into the model's cache and
            returns their cache slots, which the forward takes as bigram_input_seq. A collective: every
            rank must score the same number of sequences."""
            return ngram_table.load_eval_batch(ngram_row_ids(inputs).to(env.device))

        hellaswag.evaluate(model=model, schedule_cfg=training_manager.get_forward_args(),
                           seq_len=val_tokens_per_rank, get_bigram_hash=ngram_cache_slots, print0=print0)

    print0(f"peak memory allocated: {torch.cuda.max_memory_allocated() // 1024 // 1024} MiB "
           f"reserved: {torch.cuda.max_memory_reserved() // 1024 // 1024} MiB", console=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
