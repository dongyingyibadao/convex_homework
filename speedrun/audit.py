"""Audit a completed SpeedrunGPT submission against its frozen source."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import torch


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))
from race.audit import DATA, TARGETS, VALID, VALID_DIGEST, token_count
from race.course_bundle import digest
from race.precheck import precheck


TOKENIZER = {
    "vocab.json": "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
    "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
}


def audit(run, parser, tokenizer_dependencies, *, recipe=None, targets=TARGETS):
    recipe = recipe or PROJECT / ".runtime/speedrun-source"
    logs = list(run.glob("*.txt"))
    if len(logs) != 1:
        raise ValueError("Expected exactly one official course log")
    log = logs[0]
    parsed = precheck(log, parser)
    qualifier = parsed.get("qualifying")
    if not qualifier or qualifier["score"] > 3.28:
        raise ValueError("The run did not qualify")
    header, source = log.read_text().split("\n[Code]\n", 1)
    parameters = json.loads(next(line.removeprefix("Parameters: ") for line in header.splitlines()
                                 if line.startswith("Parameters: ")))
    preprocess = json.loads(next(line.removeprefix("Preprocess: ") for line in header.splitlines()
                                 if line.startswith("Preprocess: ")))
    if preprocess["validation_target_tokens"] != targets or preprocess["validation_first_target_index"] != 1:
        raise ValueError("The log declares a different validation range")
    recorded_source = {}
    for row in source.split("\n[Training]\n", 1)[0].splitlines():
        if not row:
            continue
        record = json.loads(row)
        path = Path(record["path"])
        if path.is_absolute() or ".." in path.parts or path.as_posix() in recorded_source:
            raise ValueError(f"Invalid embedded source {path}")
        frozen = recipe / path
        if frozen.read_bytes() != record["contents"].encode():
            raise ValueError(f"Embedded source differs from the frozen recipe: {path}")
        recorded_source[path.as_posix()] = digest(frozen)
    expected_sources = {
        path.relative_to(recipe).as_posix() for path in recipe.rglob("*")
        if path.is_file() and not path.is_symlink()
        and path.suffix in (".py", ".sh", ".txt", ".json", ".mjs", ".md", ".cu")
        and not any(part.startswith(".") or part == "__pycache__" for part in path.relative_to(recipe).parts)
    }
    if set(recorded_source) != expected_sources:
        raise ValueError("The log source snapshot omits recipe files")
    original_infer = recipe / "upstream/infer.py"
    if digest(run / "infer.py") != digest(original_infer):
        raise ValueError("Saved inference script differs from the frozen course source")

    manifest = json.loads((run / "manifest.json").read_text())
    evaluations = [json.loads(line) for line in (run / "evaluations.jsonl").read_text().splitlines()]
    scored = evaluations[-1]
    if any(event["scope"] != "validation" or event["targets"] != targets for event in evaluations):
        raise ValueError("Validation events use an unexpected target range")
    if manifest["holdout_targets"] != targets:
        raise ValueError("Manifest disagrees with the official validation range")
    if not math.isclose(scored["loss"], qualifier["score"], abs_tol=5e-10) or not math.isclose(scored["wall_clock_seconds"], qualifier["wall_clock_seconds"], abs_tol=1e-6):
        raise ValueError("Course qualifier disagrees with the recorded full validation")
    devices = manifest["training_devices"]
    if len(devices) != 4 or len({uid for _, uid in devices}) != 4 or any("H200" not in name for name, _ in devices):
        raise ValueError("Invalid four-H200 hardware record")
    if manifest["arguments"]["eval_seq_len"] != 2048 or manifest["holdout"] != VALID:
        raise ValueError("Unexpected validation sequence geometry")
    if token_count(DATA / VALID) != TARGETS + 1 or digest(DATA / VALID) != VALID_DIGEST:
        raise ValueError("Official validation shard fingerprint differs")
    if not manifest["training_shards"] or any(
        not name.startswith("fineweb_train_") or name == "fineweb_train_000103.bin"
        for name in manifest["training_shards"]
    ):
        raise ValueError("Formal training shards are not isolated")
    if targets == 10_000_000 and "[warmup]" not in source.split("\n[Training]\n", 1)[1]:
        raise ValueError("Missing warmup information in the training log")

    model_dir = run / "model"
    model_path = model_dir / "model.pt"
    config = json.loads((model_dir / "config.json").read_text())
    if config != manifest["config"] or config != parameters["config"]:
        raise ValueError("Saved model config differs from the run log")
    payload = torch.load(model_path, map_location="cpu", weights_only=True, mmap=True)
    if payload["config"] != config:
        raise ValueError("Checkpoint config differs from the run log")
    if payload["metadata"]["val_tokens"] != targets:
        raise ValueError("Checkpoint metadata has an unexpected validation count")
    sys.path.insert(0, str(run))
    from infer import SpeedrunGPTV4Infer
    with torch.device("meta"):
        model = SpeedrunGPTV4Infer(config)
    model.load_state_dict(payload["state_dict"], strict=True, assign=True)
    count = sum(p.numel() for p in model.parameters())
    if count != parameters["model_parameters"] or count != manifest["model_parameters"] or not 500_000_000 < count < 2_000_000_000:
        raise ValueError(f"Unexpected checkpoint parameter count {count}")
    del model, payload
    for name, expected in TOKENIZER.items():
        if digest(model_dir / name) != expected:
            raise ValueError(f"Offline GPT-2 tokenizer fingerprint differs: {name}")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    if tokenizer_dependencies is not None:
        env["PYTHONPATH"] = str(tokenizer_dependencies)
    infer = subprocess.run([sys.executable, "-B", "infer.py", "--model-dir", "model", "--prompt", "Hello",
                            "--max-new-tokens", "4"], cwd=run, env=env, check=True, text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600)
    return {"course_precheck": parsed, "parameters": count, "checkpoint_sha256": digest(model_path),
            "validation_targets": targets, "validation_sha256": VALID_DIGEST,
            "training_devices": devices, "validation": scored, "logged_source_sha256": recorded_source,
            "offline_inference_prompt": "Hello", "offline_inference_continuation": infer.stdout.strip(),
            "tokenizer_sha256": TOKENIZER}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", required=True, type=Path)
    cli.add_argument("--parser", type=Path, default=PROJECT / "references/sources/2026-12-09/course-log.mjs")
    cli.add_argument("--tokenizer-dependencies", type=Path, default=None)
    cli.add_argument("--recipe", type=Path, default=PROJECT / ".runtime/speedrun-source")
    cli.add_argument("--targets", type=int, choices=(TARGETS, 10_000_000), default=10_000_000)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    result = audit(args.run.resolve(), args.parser, args.tokenizer_dependencies,
                   recipe=args.recipe.resolve(), targets=args.targets)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
