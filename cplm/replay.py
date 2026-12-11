"""Restore and launch the frozen run-1868 recipe from its course submission."""

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from speedrun.prepare import PUBLIC, ROOT, digest, verify_tree

HERE = Path(__file__).resolve().parent


def restore(manifest, public, output, log):
    assets = manifest["assets"]
    expected = manifest["files"] | {name: asset["sha256"] for name, asset in assets.items()}
    if output.exists():
        verify_tree(output, expected)
        return

    shared = public / manifest["shared_log"]
    if log:
        raw = log.read_bytes()
    elif shared.is_file():
        raw = shared.read_bytes()
    else:
        with urlopen(manifest["log_url"], timeout=45) as response:
            raw = response.read()
    if digest(raw) != manifest["log_sha256"]:
        raise ValueError("The course log does not match the run-1868 digest")

    source = raw.decode().split("\n[Code]\n", 1)[1].split("\n[Training]\n", 1)[0]
    prefix = manifest["source_prefix"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".cplm-source-") as temp:
        tree = Path(temp) / "source"
        tree.mkdir()
        for line in source.split("\n"):
            row = json.loads(line)
            if not row["path"].startswith(prefix):
                continue
            name = row["path"].removeprefix(prefix)
            target = tree / name
            if name not in manifest["files"] or not target.resolve().is_relative_to(tree) or target.exists():
                raise ValueError(f"Unexpected course source path: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(row["contents"].encode())
        for name, asset in assets.items():
            path = ROOT / asset["repository"] if "repository" in asset else public / asset["course"]
            dest = tree / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
        verify_tree(tree, expected)
        try:
            tree.rename(output)
        except OSError:
            if not output.is_dir():
                raise
            verify_tree(output, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", nargs="?")
    parser.add_argument("--log", type=Path, help="Use a local copy of course log 207")
    parser.add_argument("--source-dir", type=Path, default=ROOT / ".runtime/cplm-1868-source")
    parser.add_argument("--output", type=Path, help="Fresh private training output directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--print-command", action="store_true")
    args = parser.parse_args()
    if not args.prepare_only and not re.fullmatch(r"run-[0-9]{3,}", args.run_id or ""):
        parser.error("Provide an unused run ID such as run-1901")

    manifest = json.loads((HERE / "source.json").read_text())
    settings = json.loads((HERE / "run-1868.json").read_text())
    public = Path(os.environ.get("COURSE_PUBLIC_DIR", str(PUBLIC))).resolve()
    source = args.source_dir.resolve()
    restore(manifest, public, source, args.log)
    if args.prepare_only:
        print(source)
        return

    out = (args.output or ROOT / "local-output" / args.run_id).resolve()
    if out.name != args.run_id or out.exists():
        parser.error(f"Choose a fresh output directory named {args.run_id}")
    python_runtime = Path(os.environ.get("PROJECT2_PYTHON_RUNTIME", ROOT / ".runtime/cplm-python")).resolve()
    native_runtime = Path(os.environ.get("PROJECT2_NATIVE_RUNTIME", public / manifest["native_runtime"])).resolve()
    env = {
        "PROJECT2_PYTHON_RUNTIME": str(python_runtime),
        "PROJECT2_NATIVE_RUNTIME": str(native_runtime),
        "CUDA_HOME": os.environ.get("CUDA_HOME", settings["cuda_home"]),
    }
    cache = ROOT / ".runtime/cplm-compiler"
    command = ["bash", str(source / "launch.sh"), str(out), *settings["args"],
               "--local-compiler-cache", str(cache)]
    if args.print_command:
        print(shlex.join(["env", *(f"{key}={value}" for key, value in env.items()), *command]))
        return

    if not (python_runtime / "venv/bin/python").is_file():
        parser.error("Set PROJECT2_PYTHON_RUNTIME to the Python 3.12 runtime or follow cplm/README.md")
    if not (native_runtime / "cuda13/libcudart.so.13").is_file():
        parser.error("Set PROJECT2_NATIVE_RUNTIME to the published native runtime")
    os.execvpe(command[0], command, {**os.environ, **env})


if __name__ == "__main__":
    main()
