#!/usr/bin/env python3
"""Independent exact 10,000,000 next-token FineWeb validation rescorer (single GPU).

    python eval_val.py --model-dir model --val-file /path/to/fineweb_val_000000.bin

Scores the exact first 10,000,000 next-token targets (tokens[0..9,999,999] -> tokens[1..10,000,000])
of fineweb_val_000000.bin in original order using the trained model's bf16 eval forward.
"""
import argparse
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="model")
    ap.add_argument("--val-file", required=True)
    ap.add_argument("--val-tokens", type=int, default=10_000_000)
    ap.add_argument("--chunk-tokens", type=int, default=262_144)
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

    ckpt = torch.load(os.path.join(args.model_dir, "model.pt"), map_location="cpu", weights_only=False)
    meta = ckpt.get("metrics", {})
    os.environ["NGRAM_ROWS"] = str(ckpt.get("ngram_rows", ckpt["ngram_table"].shape[0]))
    os.environ["CANON_MASK"] = "1" if ckpt.get("canon_mask") is not None else "0"

    from track_1_short.config import BLOCK_SIZE, TRAINING_STAGES, VIRTUAL_SEQ_CAP, WS_POST_YARN_EXT
    from track_1_short.model.gpt import GPT, ForwardScheduleConfig
    from track_1_short.ngram_table import NGRAM_DIM, ngram_row_ids

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    model = GPT(
        vocab_size=50257, num_layers=11, num_heads=6, head_dim=128, model_dim=768,
        max_seq_len=args.chunk_tokens, ngram_dim=NGRAM_DIM,
        ngram_cache_rows=ckpt["ngram_table"].shape[0],
        world_size=meta.get("world_size", 4), rank=0, device=device,
    ).to(device)
    model.cast_matrix_weights_bf16()
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    assert not unexpected, f"unexpected keys: {unexpected}"
    assert all(k.startswith(("yarn", "ngram_cache", "canon_mask", "prefix_table", "ng_norm_map", "cplm_diag",
                             "copy_col_full", "_lm_head", "_mlp", "_attn", "_moe", "_ssmax")) for k in missing), f"missing keys: {missing}"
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

    t0 = time.perf_counter()
    total_nll = 0.0
    total_targets = 0
    num_chunks = (args.val_tokens + args.chunk_tokens - 1) // args.chunk_tokens
    need = num_chunks * args.chunk_tokens + 1
    full_tok = np.zeros(need, dtype=np.uint16)
    full_tok[:args.val_tokens + 1] = raw
    if args.val_tokens + 1 < need:
        full_tok[args.val_tokens + 1] = 50256

    with torch.no_grad():
        for c in range(num_chunks):
            start = c * args.chunk_tokens
            valid = min(args.chunk_tokens, args.val_tokens - start)
            buf = torch.from_numpy(full_tok[start:start + args.chunk_tokens + 1].astype(np.int64))
            inp = buf[:-1].to(torch.int32).to(device)
            tgt = buf[1:].to(device)
            eots = torch.nonzero(inp == 50256)[:, 0]
            cu = torch.full((max(1024, len(eots) + 2),), args.chunk_tokens, dtype=torch.int32, device=device)
            cu[0] = 0
            cu[1:len(eots) + 1] = eots.to(torch.int32)
            slots = ngram_row_ids(buf[:-1]).to(device)
            per_tok = compiled(inp, tgt, cu, slots, cfg)
            total_nll += per_tok[:valid].double().sum().item()
            total_targets += valid

    val_loss = total_nll / total_targets
    print(f"[rescore] targets={total_targets:,} val_loss={val_loss:.6f} elapsed={time.perf_counter() - t0:.1f}s")
    if meta:
        print(f"[logged ] targets={meta.get('val_tokens'):,} val_loss={meta.get('val_loss'):.6f} "
              f"diff={val_loss - meta.get('val_loss', val_loss):+.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
