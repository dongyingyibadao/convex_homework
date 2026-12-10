"""Check the official data and independently rescore our checkpoint on CPU or CUDA.

python -m race.audit
python -m race.audit --run-dir /path/to/run-001
python -m race.audit --run-dir /path/to/run-001 --full --device cuda --batch-size 4
"""
import argparse
from array import array
import itertools
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

from .course_bundle import digest, inspect_bundle
from .precheck import precheck


ROOT = Path(__file__).resolve().parent.parent
DATA = Path("/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/public/fineweb10B")
VALID = "fineweb_val_000000.bin"
TARGETS = 99_999_999
VALID_DIGEST = "5b95c8e0966f0861685b307b23dc5ae42b228ef74b28cb499784ae021f201640"


def token_count(path):
    with path.open("rb") as f:
        header = struct.unpack("<256i", f.read(1024))
    n = header[2]
    if header[:2] != (20240520, 1) or n < 2 or path.stat().st_size != 1024 + 2*n:
        raise ValueError(f"Invalid FineWeb header or file length in {path}")
    return n


def check_data(directory):
    val = directory / VALID
    if token_count(val) != TARGETS + 1 or digest(val) != VALID_DIGEST:
        raise ValueError(f"Validation shard differs from the public FineWeb release: {val}")
    train = sorted(directory.glob("fineweb_train_*.bin"))
    if not train:
        raise ValueError(f"No public training shards in {directory}")
    return {"training_shards": len(train), "training_tokens": sum(map(token_count, train)),
            "validation_shard": str(val), "validation_sha256": VALID_DIGEST,
            "validation_targets": TARGETS}


def window_batches(n, context, batch_size, full, sample_windows):
    """Evenly space audit probes and always score the final partial context."""
    complete, remainder = divmod(n, context)
    if full or sample_windows >= complete:
        starts = range(complete)
    elif sample_windows == 1:
        starts = [0]
    else:
        starts = (i*(complete-1)//(sample_windows-1) for i in range(sample_windows))
    starts = iter(starts)
    while indices := list(itertools.islice(starts, batch_size)):
        yield indices, context
    if remainder:
        yield [complete], remainder


def token_losses(model, scores, targets):
    from torch.nn import functional as F

    if getattr(model, "adaptive_head", None) is not None:
        # Adaptive models return normalized log probabilities in vocabulary order.
        return -scores.gather(1, targets[:, None]).squeeze(1).float()
    return F.cross_entropy(scores.float(), targets, reduction="none")


def rescore(model, path, device, batch_size, full, sample_windows):
    import torch

    n = token_count(path) - 1
    context = model.config.block_size
    total_nll = 0.
    count = 0
    with torch.inference_mode(), path.open("rb") as f:
        for indices, length in window_batches(n, context, batch_size, full, sample_windows):
            rows = []
            for i in indices:
                f.seek(1024 + 2*i*context)
                ids = array("H")
                ids.fromfile(f, length + 1)
                if sys.byteorder != "little":
                    ids.byteswap()
                rows.append(ids.tolist())
            ids = torch.tensor(rows, dtype=torch.long, device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                logits = model(ids[:, :-1].contiguous())
            targets = ids[:, 1:].reshape(-1)
            losses = token_losses(model, logits.flatten(0, 1), targets)
            total_nll += losses.sum(dtype=torch.float64).item()
            count += targets.numel()
    if not math.isfinite(total_nll) or (full and count != n):
        raise ValueError(f"Invalid cross entropy sum {total_nll} over {count} targets")
    return {"scope": "full" if count == n else "sample", "device": str(device),
            "context": context, "evaluated_targets": count, "loss_nats": total_nll/count}


def check_run(args):
    import torch

    root = args.run_dir.resolve()
    logs = list(root.glob("*.txt"))
    if len(logs) != 1:
        raise ValueError(f"Expected one course TXT in {root}")
    parsed = precheck(logs[0], args.parser)
    bundle = inspect_bundle(root, logs[0])
    smoke = subprocess.run(
        [sys.executable, "infer.py", "--model-dir", "model", "--prompt", "Hello"],
        cwd=root, check=True, capture_output=True, text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1",
             "TRANSFORMERS_OFFLINE": "1"},
    )
    if not smoke.stdout.strip().startswith("Hello"):
        raise ValueError("Offline inference did not return the supplied prompt")
    sys.path.insert(0, str(root))
    from infer import load_model

    device = torch.device(args.device)
    model = load_model(root / "model", device)
    count = sum(p.numel() for p in model.parameters())
    if count != bundle["model_parameters"]:
        raise ValueError(f"Strictly loaded model has {count} parameters, log declares {bundle['model_parameters']}")
    score = rescore(model, args.data_dir/VALID, device, args.batch_size, args.full, args.sample_windows)
    result = {"course_precheck": parsed, "checkpoint_sha256": digest(root/"model/model.pt"),
              "parameters": count, "bundle": bundle, "offline_inference": smoke.stdout.strip(),
              "independent_evaluation": score}
    if score["scope"] == "full":
        result["checkpoint_meets_target"] = score["loss_nats"] <= 3.28
        if parsed.get("qualifying"):
            result["difference_from_logged_qualifier"] = score["loss_nats"] - parsed["qualifying"]["score"]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=DATA)
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--parser", type=Path, default=ROOT/"references/sources/2026-12-09/course-log.mjs")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--sample-windows", type=int, default=8)
    p.add_argument("--full", action="store_true", help="Score every public validation target")
    args = p.parse_args()
    if min(args.batch_size, args.sample_windows) < 1:
        p.error("Batch size and sample window count must be positive")
    result = check_data(args.data_dir)
    if args.run_dir:
        result.update(check_run(args))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
