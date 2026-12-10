"""Build upstream FA3 for BF16 packed attention on SM90a with the local CUDA toolkit."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import os
import shlex
import shutil
import subprocess
import sysconfig
import sys
import tarfile
from urllib.request import urlopen

import torch


ROOT = Path(__file__).resolve().parent
CACHE = ROOT.parent / ".runtime" / "fa3-sources"
SOURCE = CACHE / "sources" / "flash-attention"
HOPPER = SOURCE / "hopper"
CUTLASS = CACHE / "sources" / "cutlass"
FLASH_COMMIT = "5231d95fe13733fb534c01895f7ea88c6a6c7793"
CUTLASS_COMMIT = "c506e16788cb08416a4a57e11a9067beeee29420"
FLASH_REPO = "Dao-AILab/flash-attention"
CUTLASS_REPO = "NVIDIA/cutlass"
ARCHIVE = CACHE / "flash_attn-2.7.4.post1.tar.gz"
ARCHIVE_SHA = "f03485c9a49a4d68d0733acdcad80ab0e72afa025a777fdc2966ceccf9d51765"
ARCHIVE_URL = ("https://files.pythonhosted.org/packages/11/34/"
               "9bf60e736ed7bbe15055ac2dab48ec67d9dbd088d2b4ae318fd77190ab4e/" + ARCHIVE.name)
TORCH = Path(torch.__file__).resolve().parent
CUDA = Path(os.getenv("FA3_CUDA_ROOT", os.getenv("CUDA_HOME",
            "/usr/local/cuda-12.4" if Path("/usr/local/cuda-12.4").is_dir() else "/usr/local/cuda")))
FEATURES_OFF = (
    "PAGEDKV", "SPLIT", "APPENDKV", "SOFTCAP", "PACKGQA", "FP16", "FP8", "HDIM96", "HDIM192", "HDIM256", "SM8x",
)
KERNELS = tuple(f"hopper/instantiations/flash_{direction}_hdim{width}_bf16_sm90.cu"
                for direction in ("fwd", "bwd") for width in (64, 128))


def pinned_blobs(path, repo, commit, prefix):
    path.mkdir(exist_ok=True)
    git = ["git", "-C", str(path)]
    if not (path / ".git").exists():
        subprocess.run([*git, "init", "-q"], check=True)
    probe = subprocess.run([*git, "cat-file", "-e", commit + "^{commit}"], capture_output=True)
    if probe.returncode:
        subprocess.run([*git, "-c", "protocol.version=2", "fetch", "--no-tags", "--depth", "1",
                        "--filter=blob:none", f"https://github.com/{repo}.git", commit], check=True)
    listing = subprocess.check_output([*git, "ls-tree", "-r", commit, *prefix], text=True)
    return {filename: entry.split()[2] for entry, filename in (line.split("\t") for line in listing.splitlines())}


def git_blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def verified_file(root, repo, commit, filename, digest):
    target = root / filename
    if target.is_file() and git_blob(target.read_bytes()) == digest:
        return
    with urlopen(f"https://raw.githubusercontent.com/{repo}/{commit}/{filename}", timeout=30) as response:
        data = response.read()
    if git_blob(data) != digest:
        raise ValueError(f"Git blob mismatch for {repo}/{filename}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def prepare_sources():
    CACHE.mkdir(parents=True, exist_ok=True)
    flash = pinned_blobs(CACHE / "flash-verifier", FLASH_REPO, FLASH_COMMIT, ("hopper", "LICENSE"))
    cutlass = pinned_blobs(CACHE / "cutlass-verifier", CUTLASS_REPO, CUTLASS_COMMIT, ("include", "LICENSE.txt"))
    required_flash = {"LICENSE", "hopper/flash_api.cpp", "hopper/flash_attn_interface.py", *KERNELS}
    required_flash.update(path for path in flash if path.endswith((".h", ".hpp", ".cuh", ".inl")))
    if not ARCHIVE.is_file():
        with urlopen(ARCHIVE_URL, timeout=30) as response:
            archive_data = response.read()
        if hashlib.sha256(archive_data).hexdigest() != ARCHIVE_SHA:
            raise ValueError("Unexpected official PyPI source archive SHA-256")
        ARCHIVE.write_bytes(archive_data)
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Unexpected cached PyPI source archive SHA-256")
    prefix = "flash_attn-2.7.4.post1/csrc/cutlass/"
    with tarfile.open(ARCHIVE) as archive:
        for member in archive:
            filename = member.name.removeprefix(prefix)
            if member.isfile() and member.name.startswith(prefix) and filename in cutlass:
                data = archive.extractfile(member).read()
                if git_blob(data) == cutlass[filename]:
                    target = CUTLASS / filename
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
    specs = [(SOURCE, FLASH_REPO, FLASH_COMMIT, filename, flash[filename]) for filename in sorted(required_flash)]
    specs.extend((CUTLASS, CUTLASS_REPO, CUTLASS_COMMIT, filename, digest) for filename, digest in cutlass.items())
    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(lambda args: verified_file(*args), specs))
    print(f"Verified {len(required_flash)} FA3 files and {len(cutlass)} CUTLASS files", flush=True)


def compile_object(spec, build_dir):
    source, flags, compiler = spec
    obj = build_dir / f"{source.stem}.o"
    log = obj.with_suffix(".log")
    command = [*compiler, *flags, "-c", str(source), "-o", str(obj)]
    print(source.name, flush=True)
    with log.open("w") as output:
        output.write(shlex.join(command) + "\n")
        output.flush()
        subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, check=True)
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT.parent / ".runtime/fa3")
    args = parser.parse_args()
    abi = int(torch.compiled_with_cxx11_abi())
    target = (torch.__version__, torch.version.cuda, abi)
    if target != ("2.10.0+cu128", "12.8", 1) or sys.version_info[:2] != (3, 10):
        raise RuntimeError(f"Unrecognized local Torch build target {target}")

    if not (CUDA / "bin/nvcc").is_file():
        parser.error("Set FA3_CUDA_ROOT to an installed CUDA toolkit with nvcc")
    prepare_sources()
    build_dir = args.output_dir.resolve() / "build"
    vendor_dir = args.output_dir.resolve() / "vendor"
    build_dir.mkdir(parents=True, exist_ok=True)
    vendor_dir.mkdir(parents=True, exist_ok=True)
    nvcc = [str(CUDA / "bin" / "nvcc")]
    cxx = shlex.split(os.getenv("FA3_CXX", "g++"))
    common = ["-O3", "-std=c++17", "-DNDEBUG", f"-D_GLIBCXX_USE_CXX11_ABI={abi}"]
    common += [f"-DFLASHATTENTION_DISABLE_{feature}" for feature in FEATURES_OFF]
    common += [f"-I{path}" for path in (
        HOPPER, CUTLASS / "include", TORCH / "include", TORCH / "include" / "torch" / "csrc" / "api" / "include",
        CUDA / "include", sysconfig.get_path("include"),
    )]
    host = common + ["-fPIC", "-DTORCH_EXTENSION_NAME=flash_attn_3_cuda"]
    for key in ("COMPILER_TYPE", "STDLIB", "BUILD_ABI"):
        name = "PYBIND11_" + key
        value = getattr(torch._C, "_" + name, None)
        if value is not None:
            host.append(f'-D{name}="{value}"')
    device = common + [
        "-Xcompiler=-fPIC", "--use_fast_math", "--threads=2", "-lineinfo", "--expt-relaxed-constexpr",
        "-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
        "-D__CUDA_NO_BFLOAT16_CONVERSIONS__", "-D__CUDA_NO_HALF2_OPERATORS__",
        "-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED", "-gencode=arch=compute_90a,code=sm_90a",
    ]
    specs = [(HOPPER / "flash_api.cpp", host, cxx)]
    specs += [(SOURCE / path, device, nvcc) for path in KERNELS]
    with ThreadPoolExecutor(max_workers=len(specs)) as pool:
        jobs = [pool.submit(compile_object, spec, build_dir) for spec in specs]
        objects = [job.result() for job in jobs]
    extension = vendor_dir / ("flash_attn_3_cuda" + sysconfig.get_config_var("EXT_SUFFIX"))
    command = [*cxx, "-shared", "-o", str(extension.with_suffix(".tmp")), *map(str, objects),
               f"-L{TORCH / 'lib'}", f"-L{CUDA / 'lib64'}", f"-Wl,-rpath,{TORCH / 'lib'}",
               "-ltorch", "-ltorch_cpu", "-ltorch_cuda", "-lc10", "-lc10_cuda", "-ltorch_python", "-lcudart"]
    subprocess.run(command, check=True)
    extension.with_suffix(".tmp").replace(extension)
    package = vendor_dir / "flash_attn3"
    package.mkdir(exist_ok=True)
    shutil.copyfile(HOPPER / "flash_attn_interface.py", package / "upstream.py")
    shutil.copyfile(ROOT / "adapter.py", package / "__init__.py")
    shutil.copyfile(SOURCE / "LICENSE", vendor_dir / "LICENSE.flash-attention")
    shutil.copyfile(CUTLASS / "LICENSE.txt", vendor_dir / "LICENSE.cutlass")
    metadata = {
        "flash_attention_commit": FLASH_COMMIT,
        "cutlass_commit": CUTLASS_COMMIT,
        "extension": extension.name,
        "sha256": hashlib.sha256(extension.read_bytes()).hexdigest(),
        "torch": str(torch.__version__),
        "cxx11_abi": bool(abi),
        "build_toolkit": subprocess.check_output([*nvcc, "--version"], text=True).strip(),
        "python_sources_sha256": {
            name: hashlib.sha256((vendor_dir / name).read_bytes()).hexdigest()
            for name in ("flash_attn3/__init__.py", "flash_attn3/upstream.py")
        },
    }
    info = vendor_dir / "build-info.json"
    temporary = info.with_suffix(".tmp")
    temporary.write_text(json.dumps(metadata, indent=2) + "\n")
    temporary.replace(info)
    print(extension, flush=True)


if __name__ == "__main__":
    main()
