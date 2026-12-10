"""Launch the frozen four-H200 recipe from a standalone checkout."""

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import sys

ROOT = Path(__file__).resolve().parent
DATA = Path("/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/public/fineweb10B")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/run-350.json")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--fa3-package-root", type=Path, default=ROOT / ".runtime/fa3/vendor")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--run-id", required=True, help="Unique team run number, e.g. run-501")
    parser.add_argument("--team-slug", default="concave-pessimization")
    parser.add_argument("--pilot-steps", type=int, help="Stop early and evaluate the held-out training shard 103")
    parser.add_argument("--dry-run", action="store_true", help="Print the command without starting training")
    args = parser.parse_args()
    if not re.fullmatch(r"run-\d{3,}", args.run_id):
        parser.error("--run-id must be run- followed by at least three digits")
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", args.team_slug):
        parser.error("--team-slug must match the course filename rules")
    options = json.loads(args.config.read_text())
    reserved = {"--output-dir", "--data-dir", "--fa3-package-root", "--model-dir", "--run-id",
                "--mode", "--team-slug", "--pilot-step-limit"}
    if not isinstance(options, dict) or reserved.intersection(options):
        parser.error("Supply runtime paths and run identity as launcher arguments")
    if args.pilot_steps is not None and not 1 <= args.pilot_steps <= int(options["--steps"]):
        parser.error("--pilot-steps must be in 1..configured steps")
    output = (args.output_dir or ROOT / "local-output" / args.run_id).resolve()
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=4", "--",
               str(ROOT / "recipe/train.py"), "--model-dir", str(ROOT / "recipe"),
               "--data-dir", str(args.data_dir.resolve()), "--fa3-package-root", str(args.fa3_package_root.resolve()),
               "--output-dir", str(output), "--run-id", args.run_id, "--team-slug", args.team_slug,
               "--mode", "pilot" if args.pilot_steps is not None else "official"]
    for key, value in options.items():
        if not isinstance(key, str) or not key.startswith("--"):
            parser.error(f"Invalid training argument {key}")
        if value is True:
            command.append(key)
        elif value is not False:
            command.extend([key, json.dumps(value, separators=(",", ":")) if isinstance(value, dict) else str(value)])
    if args.pilot_steps is not None:
        command.extend(["--pilot-step-limit", str(args.pilot_steps)])
    shown = ["env", "-u", "PYTHONPATH", "PYTHONNOUSERSITE=1", f"PYTHON_EXEC={sys.executable}", *command]
    if args.dry_run:
        print(shlex.join(shown))
        return
    if output.exists():
        parser.error(f"Choose a fresh run/output directory: {output}")
    for path in (args.data_dir / "fineweb_train_000001.bin",
                 args.data_dir / ("fineweb_train_000103.bin" if args.pilot_steps is not None
                                  else "fineweb_val_000000.bin"),
                 args.fa3_package_root / "flash_attn3/__init__.py"):
        if not path.is_file():
            parser.error(f"Required input missing: {path}")
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(PYTHONNOUSERSITE="1", PYTHON_EXEC=sys.executable)
    os.execve(sys.executable, command, env)


if __name__ == "__main__":
    main()
