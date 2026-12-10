"""Restore the frozen SpeedrunGPT recipe from our archived course log."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path, PurePosixPath
import subprocess
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
PUBLIC = Path("/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/public")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify_tree(path, expected):
    actual = {
        file.relative_to(path).as_posix(): digest(file.read_bytes())
        for file in path.rglob("*")
        if file.is_file() and "__pycache__" not in file.parts
    }
    if actual != expected:
        raise ValueError(f"Source tree differs from the archived recipe: {path}")


def prepare(output, local_log=None, *, recipe_dir=HERE, public=PUBLIC):
    manifest = json.loads((recipe_dir / "source.json").read_text())
    patch = recipe_dir / "adaptation.patch"
    if digest(patch.read_bytes()) != manifest["adaptation_sha256"]:
        raise ValueError("Adaptation patch checksum mismatch")
    assets = manifest.get("assets", {})
    expected = manifest["files"] | {name: asset["sha256"] for name, asset in assets.items()}
    output = output.resolve()
    if output.exists():
        verify_tree(output, expected)
        return output
    shared = public / manifest["shared_log"]
    if local_log is not None:
        raw = local_log.read_bytes()
    elif shared.is_file():
        raw = shared.read_bytes()
    else:
        with urlopen(manifest["base_url"], timeout=45) as response:
            raw = response.read()
    if digest(raw) != manifest["base_sha256"]:
        raise ValueError("The source log does not match the pinned course submission")
    source = raw.decode().split("\n[Code]\n", 1)[1].split("\n[Training]\n", 1)[0]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".course-source-") as temporary:
        tree = Path(temporary) / "source"
        tree.mkdir()
        for line in source.splitlines():
            row = json.loads(line)
            name = PurePosixPath(row["path"])
            if name.as_posix() in manifest.get("skip_base_files", []):
                continue
            if (name.is_absolute() or ".." in name.parts or name.as_posix() not in manifest["base_files"]
                    or (tree / name).exists()):
                raise ValueError(f"Unexpected source entry: {name}")
            file = tree / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(row["contents"].encode())
        verify_tree(tree, manifest["base_files"])
        subprocess.run(["patch", "--batch", "--fuzz=0", "-p1", "-i", str(patch)],
                       cwd=tree, check=True, stdout=subprocess.DEVNULL)
        verify_tree(tree, manifest["files"])
        for name, asset in assets.items():
            input_file = ROOT / asset["repository"] if "repository" in asset else public / asset["course"]
            dest = tree / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(input_file, dest)
        verify_tree(tree, expected)
        try:
            tree.rename(output)
        except OSError:
            if not output.is_dir():
                raise
            verify_tree(output, expected)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, help="Local copy of the original course log 108")
    parser.add_argument("--output", type=Path, default=ROOT / ".runtime/speedrun-source")
    args = parser.parse_args()
    print(prepare(args.output, args.log))


if __name__ == "__main__":
    main()
