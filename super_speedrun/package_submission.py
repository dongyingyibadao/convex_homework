#!/usr/bin/env python3
"""Package submissions/<team>/<run-no>/ and course-compliant TXT log from a finished super_speedrun run.

Complies with all course notices:
  * [Code] embeds the training entry, every in-project training module under track_1_short/,
    the offline inference script infer.py, eval_val.py, run_h200.sh, verify_log.py, and LICENSE.
  * Description and Parameters explicitly report warmup data, warmup duration, and every
    state restored before formal clock start.
  * Validation covers the exact first 10,000,000 next-token targets of fineweb_val_000000.bin.
"""
import argparse
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOP_FILES = ["train.py", "infer.py", "eval_val.py", "run_h200.sh", "package_submission.py", "verify_log.py", "LICENSE"]
TOKENIZER_FILES = ["tokenizer.json", "vocab.json", "merges.txt", "tokenizer_config.json", "special_tokens_map.json"]
TAG = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def collect_project_files() -> list[str]:
    files = []
    for rel in TOP_FILES:
        if os.path.isfile(os.path.join(HERE, rel)):
            files.append(rel)
    for dirpath, dirnames, filenames in os.walk(os.path.join(HERE, "track_1_short")):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for fn in sorted(filenames):
            if fn.endswith(".py"):
                full = os.path.join(dirpath, fn)
                files.append(os.path.relpath(full, HERE).replace("\\", "/"))
    return files


def build_header(m: dict, gpu_name: str) -> str:
    title = (f"MoE + CPLM + SSMax + Stratified-256-LUT ANVIL2 · {m['world_size']}x{gpu_name} · "
             f"{m['steps']} steps val_loss {m['val_loss']:.4f} in {m['wall_clock_seconds']:.2f}s")
    w = m["warmup"]
    desc = [
        f"Model: 11-layer mixed-width Transformer (d_model=768, 6 heads x 128, layers 7 & 9 skipped; top-1",
        f"  8-expert dropless FP8 MoE h=1024 on layers 1,3,5,6,8; dense ReLU² MLP h=2816 on 0,2,4,10 + parallel",
        f"  MLP on layer 8; MUDD dynamic dense residual connections; value embeddings; Centered Mask-Aware SSMax",
        f"  +42 scalars; causal CPLM copy-sink pointer head d=128; PR #375 GPT-2 vocab-normalized interleaved",
        f"  hashed n-gram memory {m['ngram_rows']:,}x{m['ngram_dim']}). Dense+MoE params={m['model_params']:,},",
        f"  n-gram params={m['ngram_params']:,}, total params={m['total_params']:,} (strictly within 500M < N < 2B).",
        f"Data: Official FineWeb GPT-2 training shards (fineweb_train_*.bin) only, BOS-aligned; validation",
        f"  scores the unmodified first {m['val_tokens']:,} next-token targets of fineweb_val_000000.bin in",
        f"  original order (full 50,304-way softmax + causal CPLM copy mixture, canon_mask={m.get('canon_mask', False)}).",
        f"Optimizer: 4-map Twin-Rail ANVIL (spectral steepest descent + lane energy equalizer, MoE bank margin 1.1)",
        f"  for matrix banks, row-sparse beta1=0 Adam for n-gram & value_embeds, Adam for head/embed/gates,",
        f"  4-GPU calibrated sampled softmax + 4-chunk Stratified 256-LUT CPLM + sampled lm_head dW +",
        f"  Stage-4 LR cooldown + tail weight averaging with Frobenius decontraction, lr_scale={m.get('lr_scale', 1.0)}.",
        f"Kernels: Hopper Gluon G3 fused FP8 dense & grouped MoE kernels + PR #417 CTA-level amax atomic +",
        f"  truncated short-layer attention backward + FA3 varlen attention + CUDA graph capture.",
        f"Warmup & State Restoration (off the clock):",
        f"  - Warmup duration: {w['total_warmup_seconds']}s total (synthetic val prewarm: {w['val_prewarm_seconds']}s).",
        f"  - Train graph capture data: {w['train_capture_data']}.",
        f"  - Validation prewarm data: {w['val_prewarm_data']}.",
        f"  - States restored before clock start: {'; '.join(w['restored_states'])}.",
        f"Timing: Continuous wall_clock_seconds from formal training step 1 through completion of exact",
        f"  {m['val_tokens']:,}-target validation: {m['wall_clock_seconds']:.3f}s (val_loss={m['val_loss']:.6f}).",
    ]
    preprocess = {
        "tokenizer": "openai-community/gpt2",
        "vocab_size": 50257,
        "padded_vocab_size": 50304,
        "validation_file": "fineweb_val_000000.bin",
        "validation_sha256": "5b95c8e0966f0861685b307b23dc5ae42b228ef74b28cb499784ae021f201640",
        "validation_target_tokens": m["val_tokens"],
        "validation_selection": "unmodified contiguous prefix in original shard order",
        "canon_mask": m.get("canon_mask", False),
    }
    arch = (f"11-layer mixed-width MoE+CPLM+SSMax Transformer (d=768, H=6, 8x1024 top-1 MoE on L1,3,5,6,8, "
            f"2816 ReLU^2 dense on L0,2,4,10+L8par, CPLM pointer d=128, normalized n-gram {m['ngram_rows']}x{m['ngram_dim']}), "
            f"total_params={m['total_params']}")
    params = {
        "steps": m["steps"],
        "num_scheduled_iterations": m["num_scheduled_iterations"],
        "num_extension_iterations": m["num_extension_iterations"],
        "world_size": m["world_size"],
        "tokens_seen": m["tokens_seen"],
        "stage_batch_sizes": m["stage_batch_sizes"],
        "lr_scale": m.get("lr_scale", 1.0),
        "sampled_p_mode": m.get("sampled_p_mode", "balanced"),
        "model_parameters": m["total_params"],
        "dense_moe_parameters": m["model_params"],
        "ngram_parameters": m["ngram_params"],
        "ngram_rows": m["ngram_rows"],
        "ngram_dim": m["ngram_dim"],
        "canon_mask": m.get("canon_mask", False),
        "val_tokens": m["val_tokens"],
        "val_loss": m["val_loss"],
        "wall_clock_seconds": m["wall_clock_seconds"],
        "warmup_seconds": w["total_warmup_seconds"],
        "val_prewarm_seconds": w["val_prewarm_seconds"],
        "warmup_train_data": w["train_capture_data"],
        "warmup_val_data": w["val_prewarm_data"],
        "warmup_restored_states": w["restored_states"],
    }
    lines = [f"Title: {title}", "Description:"] + ["  " + d for d in desc]
    lines += [
        "Dataset: FineWeb sample-10BT GPT-2 shards (course public fineweb10B)",
        f"Preprocess: {json.dumps(preprocess, ensure_ascii=False)}",
        f"Architecture: {arch}",
        f"Parameters: {json.dumps(params, ensure_ascii=False)}",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=os.path.join(HERE, "runs"))
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--smi-file", required=True)
    ap.add_argument("--team", required=True)
    ap.add_argument("--run-no", default="run-001")
    ap.add_argument("--model-tag", default="moe-cplm-ssmax")
    ap.add_argument("--data-tag", default="base")
    ap.add_argument("--params-tag", default="anvil2-strat-4gpu")
    ap.add_argument("--out-root", default=os.path.join(HERE, "submissions"))
    ap.add_argument("--exit-code", type=int, default=0)
    args = ap.parse_args()

    for name, tag in [("team", args.team), ("model", args.model_tag), ("data", args.data_tag), ("params", args.params_tag)]:
        if not TAG.match(tag):
            sys.exit(f"{name} tag '{tag}' must be lowercase alphanumeric + single hyphens")
    if not re.match(r"^run-\d{3,}$", args.run_no):
        sys.exit("run-no must look like run-001")
    if args.exit_code != 0:
        sys.exit(f"exit code {args.exit_code} != 0")

    with open(os.path.join(args.runs_dir, f"{args.run_id}.metrics.json"), encoding="utf-8") as f:
        metrics = json.load(f)
    with open(os.path.join(args.runs_dir, f"{args.run_id}.training"), encoding="utf-8") as f:
        training = f.read().rstrip("\n")
    with open(args.smi_file, encoding="utf-8") as f:
        smi = f.read().strip()

    gpu_m = re.search(r"NVIDIA (H\d+\w*|A\d+\w*|[A-Z]\d+\w*)", smi)
    gpu_name = gpu_m.group(1) if gpu_m else "GPU"

    project_files = collect_project_files()
    code_lines = []
    for rel in project_files:
        with open(os.path.join(HERE, rel), encoding="utf-8") as f:
            code_lines.append(json.dumps({"path": rel, "contents": f.read()}, ensure_ascii=False))

    log_txt = "\n".join([
        build_header(metrics, gpu_name),
        "", "[nvidia-smi]", smi,
        "", "[Code]", *code_lines,
        "", "[Training]", training,
        "", "[Run status]", f"Exit Code: {args.exit_code}", "",
    ])

    out = os.path.join(args.out_root, args.team, args.run_no)
    os.makedirs(os.path.join(out, "model"), exist_ok=True)
    fname = f"{args.team}__model-{args.model_tag}__data-{args.data_tag}__params-{args.params_tag}__{args.run_no}.txt"
    log_path = os.path.join(out, fname)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(log_txt)

    ckpt_src = os.path.join(args.runs_dir, f"{args.run_id}.model.pt")
    if os.path.isfile(ckpt_src):
        shutil.copy2(ckpt_src, os.path.join(out, "model", "model.pt"))
    for tok in TOKENIZER_FILES:
        src = os.path.join(HERE, "tokenizer", tok)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(out, "model", tok))
    shutil.copy2(os.path.join(HERE, "track_1_short", "norm_map_pr375.npy"),
                 os.path.join(out, "model", "norm_map_pr375.npy"))
    with open(os.path.join(out, "model", "config.json"), "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in metrics.items() if k != "val_records"}, f, indent=2)

    for rel in ["infer.py", "eval_val.py", "train.py", "run_h200.sh", "verify_log.py", "LICENSE"]:
        src = os.path.join(HERE, rel)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(out, rel))
    dst_pkg = os.path.join(out, "track_1_short")
    if os.path.exists(dst_pkg):
        shutil.rmtree(dst_pkg)
    shutil.copytree(os.path.join(HERE, "track_1_short"), dst_pkg,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    print(log_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
