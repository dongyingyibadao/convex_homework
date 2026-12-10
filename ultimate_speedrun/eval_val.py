#!/usr/bin/env python3
"""Independent exact 10,000,000 next-token FineWeb validation rescorer (single GPU) for ultimate_speedrun.

    python eval_val.py --model-dir model --val-file /path/to/fineweb_val_000000.bin --train-dir /path/to/fineweb10B

Rebuilds the deterministic 101-shard disjoint SlotIndex & 101-shard GPU ExactCounts from official
training shards only (shards[2:]), loads the saved neural weights and chain_state from model/, and
scores the exact first 10,000,000 next-token targets of fineweb_val_000000.bin in original order.
"""
import argparse
import glob
import hashlib
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

EXPECTED_VAL_SHA256 = "5b95c8e0966f0861685b307b23dc5ae42b228ef74b28cb499784ae021f201640"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_checkpoint(model_dir: str) -> dict:
    dense_path = os.path.join(model_dir, "dense.pt")
    if os.path.isfile(dense_path):
        ckpt = torch.load(dense_path, map_location="cpu", weights_only=False)
        n_shards = int(ckpt.get("ngram_shards", 4))
        shards = [torch.load(os.path.join(model_dir, f"ngram-{r:02d}.pt"), map_location="cpu", weights_only=False)
                  for r in range(n_shards)]
        ckpt["ngram_table"] = torch.cat(shards, dim=0)
        return ckpt
    return torch.load(os.path.join(model_dir, "model.pt"), map_location="cpu", weights_only=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="model")
    ap.add_argument("--val-file", required=True)
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--val-tokens", type=int, default=10_000_000)
    ap.add_argument("--chunk-tokens", type=int, default=262_144)
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--skip-sha256", action="store_true")
    args = ap.parse_args()
    assert args.chunk_tokens % 8192 == 0

    if not args.skip_sha256:
        digest = sha256_file(args.val_file)
        assert digest == EXPECTED_VAL_SHA256, f"val shard sha256 mismatch: {digest}"
        print(f"[val] verified official fineweb_val_000000.bin sha256={digest}")

    header = np.fromfile(args.val_file, dtype=np.int32, count=256)
    assert header[0] == 20240520 and header[1] == 1 and header[2] > args.val_tokens
    raw = np.memmap(args.val_file, dtype=np.uint16, mode="r", offset=1024)[:args.val_tokens + 1]

    ckpt = load_checkpoint(args.model_dir)
    meta = ckpt.get("metrics", {})
    chain_state = ckpt.get("chain_state")
    n_shards = int(meta.get("val_index_shards", 101))
    exclude = 2
    os.environ["NGRAM_ROWS"] = str(ckpt.get("ngram_rows", ckpt["ngram_table"].shape[0]))
    os.environ["CANON_MASK"] = "1" if ckpt.get("canon_mask") is not None else "0"

    from exact_match import SlotIndex, memfd
    from track_1_short.config import BLOCK_SIZE, TRAINING_STAGES, VIRTUAL_SEQ_CAP, WS_POST_YARN_EXT
    from track_1_short.doc_cache import EDGES as DOC_EDGES, doc_components
    from track_1_short.exact_counts import NBINS as EC_NBINS, ExactCounts, chain_prob, components, context_counts, gate_L
    from track_1_short.model.gpt import GPT, ForwardScheduleConfig
    from track_1_short.ngram_table import NGRAM_DIM, ngram_row_ids
    from track_1_short.retrieval import query_rows

    all_train = sorted(glob.glob(os.path.join(args.train_dir, "fineweb_train_*.bin")))
    slot_files = all_train[exclude:exclude + n_shards]
    assert len(slot_files) == n_shards, f"expected {n_shards} disjoint train shards, found {len(slot_files)}"

    t_idx = time.perf_counter()
    fd = memfd("eval-val-slot")
    index = SlotIndex.create(f"/proc/{os.getpid()}/fd/{fd}", slot_files, min(args.threads, len(os.sched_getaffinity(0))), [], [])
    index.build()
    index.release()
    print(f"[index] rebuilt {n_shards}-shard disjoint SlotIndex in {time.perf_counter() - t_idx:.2f}s")

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    exact_counts = None
    if chain_state is not None:
        t_ec = time.perf_counter()
        qi = torch.arange(args.val_tokens, device=device)
        q_chunk = (qi // args.chunk_tokens) * args.chunk_tokens
        exact_counts = ExactCounts(all_train, exclude=exclude, rank=0, world=1, device=device, q_chunk=q_chunk)
        exact_counts.load_corpus()
        vt = torch.from_numpy(np.array(raw, dtype=np.int32)).to(device)
        exact_counts.q_tok.copy_(vt[:-1])
        exact_counts.q_tgt.copy_(vt[1:])
        exact_counts.count()
        del exact_counts.corpus, exact_counts.tab, exact_counts.filt
        torch.cuda.empty_cache()
        print(f"[exact] counted 2..8-grams over {len(all_train) - exclude} disjoint shards on 1 GPU in {time.perf_counter() - t_ec:.2f}s")

    model = GPT(
        vocab_size=50257, num_layers=11, num_heads=6, head_dim=128, model_dim=768,
        max_seq_len=args.chunk_tokens, ngram_dim=NGRAM_DIM,
        ngram_cache_rows=ckpt["ngram_table"].shape[0],
        world_size=meta.get("world_size", 4), rank=0, device=device,
    ).to(device)
    model.cast_matrix_weights_bf16()
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    assert not unexpected, f"unexpected keys: {unexpected}"
    model.ngram_cache = ckpt["ngram_table"].to(device)
    if ckpt.get("canon_mask") is not None:
        model.canon_mask.copy_(ckpt["canon_mask"].to(device))

    for y in model.yarns:
        y.reset()
    ws_s, ws_l = TRAINING_STAGES[0].window_sizes
    for st in TRAINING_STAGES[1:]:
        ns, nl = st.window_sizes
        if nl != ws_l:
            model.yarn_wide.apply(ws_l * BLOCK_SIZE, nl * BLOCK_SIZE)
            for y in (model.yarn, model.yarn_paired_head):
                y.apply(ws_s * BLOCK_SIZE, ns * BLOCK_SIZE)
        ws_s, ws_l = ns, nl
    model.complete_yarn_tables()
    model.update_ssmax_window(ws_s * BLOCK_SIZE, WS_POST_YARN_EXT * BLOCK_SIZE)

    last = TRAINING_STAGES[-1]
    cfg = ForwardScheduleConfig(
        mtp_weights=torch.tensor(last.mtp_weights_end, device=device),
        prefix_weight=torch.tensor(0.0, device=device),
        ws_short=ws_s * BLOCK_SIZE, ws_short_bwd=ws_s * BLOCK_SIZE, ws_long=WS_POST_YARN_EXT * BLOCK_SIZE,
        train_max_seq_len=min(last.train_max_seq_len, VIRTUAL_SEQ_CAP),
    )
    model.eval()
    compiled = torch.compile(model, dynamic=False)

    if chain_state is not None:
        g_theta = chain_state["gate_theta"].to(device)
        g_W = chain_state["gate_W"].to(device)
        g_b = chain_state["gate_b"].to(device)
        n_groups = int(chain_state["n_groups"])
        doc_edges = torch.tensor(DOC_EDGES, device=device)

    t0 = time.perf_counter()
    nll_net, nll_chain, total_targets = 0.0, 0.0, 0
    num_chunks = (args.val_tokens + args.chunk_tokens - 1) // args.chunk_tokens
    need = num_chunks * args.chunk_tokens + 1
    full_tok = np.zeros(need, dtype=np.uint16)
    full_tok[:args.val_tokens + 1] = raw
    if args.val_tokens + 1 < need:
        full_tok[args.val_tokens + 1] = 50256

    try:
        with torch.no_grad():
            for c in range(num_chunks):
                start = c * args.chunk_tokens
                valid = min(args.chunk_tokens, args.val_tokens - start)
                buf_np = full_tok[start:start + args.chunk_tokens + 1]
                buf = torch.from_numpy(buf_np.astype(np.int64))
                inp = buf[:-1].to(torch.int32).to(device)
                tgt = buf[1:].to(device)
                eots = torch.nonzero(inp == 50256)[:, 0]
                cu = torch.full((max(1024, len(eots) + 2),), args.chunk_tokens, dtype=torch.int32, device=device)
                cu[0] = 0
                cu[1:len(eots) + 1] = eots.to(torch.int32)
                slots = ngram_row_ids(buf[:-1]).to(device)
                ret = query_rows(index, buf_np[:-1], valid, device)
                per_tok = compiled(inp, tgt, cu, slots, cfg, ret=ret)
                nll_net += per_tok[:valid].double().sum().item()
                if chain_state is not None:
                    v_offs = torch.arange(start, start + valid, device=device)
                    vN, vC = context_counts(exact_counts.out, v_offs)
                    v_sc = torch.from_numpy(index.query_counts(
                        np.ascontiguousarray(buf_np[:valid], dtype=np.uint16),
                        np.ascontiguousarray(buf_np[1:valid + 1], dtype=np.uint16),
                    ).reshape(-1, 6)).to(device)
                    v_slot_links = []
                    for lv in range(3):
                        N_lv, C_lv = v_sc[:, lv].float(), v_sc[:, 3 + lv].float()
                        q_lv = torch.where(N_lv > 0, C_lv / N_lv.clamp_min(1), 0.0)
                        g_lv = torch.where(N_lv > 0, torch.clamp(torch.floor(torch.log2(N_lv.clamp_min(1))), 0, EC_NBINS - 1).long(), -1)
                        v_slot_links.append((q_lv, g_lv, EC_NBINS))
                    v_first = torch.zeros(valid, dtype=torch.bool, device=device)
                    v_first[0] = True
                    v_doc_links = doc_components(inp[:valid], tgt[:valid], v_first, doc_edges)
                    vQ, vG, _ = components(vN, vC, v_slot_links + v_doc_links)
                    vL = gate_L(model.fit_hidden[:valid], vG, g_theta, g_W, g_b, n_groups)
                    v_prob = chain_prob(torch.exp(-per_tok[:valid].float()), vQ, vL)
                    nll_chain += (-torch.log(v_prob.clamp_min(1e-30))).sum().item()
                else:
                    nll_chain += per_tok[:valid].double().sum().item()
                total_targets += valid
    finally:
        os.close(fd)

    print(f"[rescore] targets={total_targets:,} val_loss_net={nll_net / total_targets:.6f} "
          f"val_loss_chain={nll_chain / total_targets:.6f} elapsed={time.perf_counter() - t0:.1f}s")
    if meta:
        print(f"[logged ] targets={meta.get('val_tokens'):,} val_loss={meta.get('val_loss'):.6f} "
              f"diff={(nll_chain / total_targets) - meta.get('val_loss', 0.0):+.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
