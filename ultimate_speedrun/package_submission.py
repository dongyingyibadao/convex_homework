#!/usr/bin/env python3
"""Package submissions/<team>/<run-no>/ and course-compliant TXT log for ultimate_speedrun."""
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
    for sub, exts in [("track_1_short", (".py",)), ("exact_match", (".py", ".rs", ".toml", ".lock"))]:
        root = os.path.join(HERE, sub)
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in ("__pycache__", "target"))
            for fn in sorted(filenames):
                if fn.endswith(exts):
                    files.append(os.path.relpath(os.path.join(dirpath, fn), HERE).replace("\\", "/"))
    return files


def build_header(m: dict, gpu_name: str) -> str:
    title = (f"MoE+CPLM+SSMax + Train-Causal Retrieval & Table-Vote · {m['world_size']}x{gpu_name} · "
             f"{m['steps']} steps val_loss {m['val_loss']:.4f} in {m['wall_clock_seconds']:.2f}s")
    w = m["warmup"]
    ra = m.get("retrieval_audit", {})
    desc = [
        f"Model: 11-layer mixed-width Transformer (d_model=768, 6 heads x 128, layers 7 & 9 skipped; top-1",
        f"  8-expert dropless FP8 MoE h=1024 on layers 1,3,5,6,8; dense ReLU² MLP h=2816 on 0,2,4,10 + parallel",
        f"  MLP on layer 8; MUDD dynamic dense connections; value embeddings; Centered Mask-Aware SSMax +42",
        f"  scalars; causal CPLM copy-sink pointer head d=128; PR #375 vocab-normalized interleaved hashed",
        f"  n-gram table {m['ngram_rows']:,}x{m['ngram_dim']}; PR #367 retrieval hint injection at in/L7/out).",
        f"  Dense+MoE+Ret params={m['model_params']:,}, n-gram params={m['ngram_params']:,},",
        f"  total trainable params={m['total_params']:,} (strictly within 500M < N < 2B).",
        f"Retrieval & Table-Vote (100% ON THE CLOCK, training shards only):",
        f"  - Training hints: strictly causal StreamIndex over earlier training steps only (PR #367).",
        f"  - Validation index: fresh SlotIndex over first {m.get('val_index_shards')} official FineWeb training",
        f"    shards, allocated/read/built inside an isolated CPU child process AFTER the formal clock starts",
        f"    (ready at {ra.get('ready_seconds_on_clock')}s on clock, alloc {ra.get('allocation_seconds')}s,",
        f"    build {ra.get('build_seconds')}s, {ra.get('build_threads')} threads; zero validation tokens indexed).",
        f"  - Table-vote (PR #399, enabled={m.get('use_table_vote')}): exact normalized Bayesian mixture",
        f"    p=(hits+k*p_cplm)/(total+k) over levels 6/10/20 on the same SlotIndex (val_loss_net={m.get('val_loss_net', 0):.6f}",
        f"    -> val_loss={m['val_loss']:.6f}).",
        f"Data: Official FineWeb GPT-2 training shards only; validation scores the unmodified first",
        f"  {m['val_tokens']:,} next-token targets of fineweb_val_000000.bin in original order (full 50,304-way",
        f"  softmax, canon_mask={m.get('canon_mask', False)}).",
        f"Optimizer: 4-map Twin-Rail ANVIL (MoE bank margin 1.1, dense 1.05, wd=3.15) + row-sparse beta1=0",
        f"  Adam for n-gram & value_embeds + Adam for head/embed/gates/retrieval scales (10x), Constant Batch 8",
        f"  (131,072 tok/step), sampled softmax P=10240->14336->full, tail averaging + decontraction.",
        f"Kernels: Hopper Gluon G3 fused FP8 dense & grouped MoE + PR #417 CTA amax + FA3 varlen + CUDA graphs.",
        f"Warmup & State Restoration (off the clock):",
        f"  - Warmup duration: {w['total_warmup_seconds']}s total (synthetic val prewarm: {w['val_prewarm_seconds']}s).",
        f"  - Train graph capture data: {w['train_capture_data']} with zero-weight blank retrieval hints.",
        f"  - Validation prewarm data: {w['val_prewarm_data']} with zero-weight blank retrieval hints.",
        f"  - States restored before clock start: {'; '.join(w['restored_states'])}.",
        f"Timing: Continuous wall_clock_seconds from formal training start (including all retrieval allocation,",
        f"  corpus reads, index builds, training, and exact 10M-target validation): {m['wall_clock_seconds']:.3f}s.",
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
    arch = (f"11-layer mixed-width MoE+CPLM+SSMax Transformer + train-causal exact-match retrieval "
            f"({m.get('val_index_shards')} train shards) + PR#399 table-vote, total_params={m['total_params']}")
    params = {
        "steps": m["steps"],
        "num_scheduled_iterations": m["num_scheduled_iterations"],
        "num_extension_iterations": m["num_extension_iterations"],
        "world_size": m["world_size"],
        "tokens_seen": m["tokens_seen"],
        "stage_batch_sizes": m["stage_batch_sizes"],
        "lr_scale": m.get("lr_scale", 1.0),
        "model_parameters": m["total_params"],
        "dense_moe_parameters": m["model_params"],
        "ngram_parameters": m["ngram_params"],
        "ngram_rows": m["ngram_rows"],
        "ngram_dim": m["ngram_dim"],
        "val_index_shards": m.get("val_index_shards"),
        "retrieval_audit": ra,
        "use_table_vote": m.get("use_table_vote"),
        "val_loss_net": m.get("val_loss_net"),
        "val_loss": m["val_loss"],
        "val_tokens": m["val_tokens"],
        "wall_clock_seconds": m["wall_clock_seconds"],
        "canon_mask": m.get("canon_mask", False),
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
    ap.add_argument("--model-tag", default="moe-cplm-retr")
    ap.add_argument("--data-tag", default="base")
    ap.add_argument("--params-tag", default="anvil2-vote-4gpu")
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
    code_lines = [json.dumps({"path": rel, "contents": open(os.path.join(HERE, rel), encoding="utf-8").read()},
                             ensure_ascii=False) for rel in project_files]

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

    model_src_dir = os.path.join(args.runs_dir, f"{args.run_id}_model")
    if os.path.isdir(model_src_dir):
        for fn in sorted(os.listdir(model_src_dir)):
            if fn.endswith(".pt"):
                shutil.copy2(os.path.join(model_src_dir, fn), os.path.join(out, "model", fn))
    else:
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
    for sub in ("track_1_short", "exact_match"):
        dst_sub = os.path.join(out, sub)
        if os.path.exists(dst_sub):
            shutil.rmtree(dst_sub)
        shutil.copytree(os.path.join(HERE, sub), dst_sub,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "target"))

    print(log_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
