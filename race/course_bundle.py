"""Verify our submitted training source, inference dependencies, model config and GPT-2 assets."""
import ast
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import packages_distributions
import json
from pathlib import Path
import sys
import symtable


# Hopper training can use FlashAttention-3 and Triton. CPU inference uses torch.
COURSE_THIRD_PARTY_MODULES = {"flash_attn3", "numpy", "torch", "triton"}


GPT2_DIGESTS = {
    "encoder.json": "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
    "vocab.bpe": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
}


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_for(run):
    """Queue lanes may write runs into another lane's output directory."""
    if not run.name.startswith("train-") or not (run.parent / "queue").is_dir():
        return None
    candidates = set()
    for request in run.parent.parent.glob("*/queue/*/request.json"):
        argv = json.loads(request.read_text())["argv"]
        if "--output-dir" not in argv or Path(argv[argv.index("--output-dir")+1]).resolve() != run:
            continue
        scripts = [Path(a) for a in argv if Path(a).name == "train.py"]
        if len(scripts) != 1 or not scripts[0].is_file():
            raise ValueError(f"Missing frozen training entry in {request}")
        candidates.add(scripts[0].resolve().parent)
    if len(candidates) != 1:
        raise ValueError(f"Expected one frozen training entry for {run}, found {len(candidates)}")
    return candidates.pop()


@lru_cache(maxsize=1)
def installed_modules():
    return packages_distributions().keys()


def closure(sources, entry):
    """Walk static imports without importing or executing the logged source."""
    pending = [entry]
    visited = set()

    def module_file(parts):
        base = "/".join(parts)
        return next((p for p in (base+".py", base+"/__init__.py") if p in sources), None)

    def include(parts, *, relative=False):
        for depth in range(1, len(parts)+1):
            file = module_file(parts[:depth])
            if file:
                pending.append(file)
        if parts and not module_file(parts):
            top = parts[0]
            external = (not relative and not module_file([top]) and
                        top not in {"model", "muon", "sparse_optim"} and
                        (top in sys.stdlib_module_names or top in COURSE_THIRD_PARTY_MODULES or top in installed_modules()))
            if not external:
                raise ValueError(f"{file_path} imports missing local module {'.'.join(parts)}")

    while pending:
        file_path = pending.pop()
        if file_path in visited:
            continue
        if file_path not in sources:
            raise ValueError(f"Missing embedded source {file_path}")
        visited.add(file_path)
        tree = ast.parse(sources[file_path], filename=file_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    include(alias.name.split("."))
            elif isinstance(node, ast.ImportFrom):
                parent = list(Path(file_path).parent.parts)
                if node.level > len(parent):
                    raise ValueError(f"Invalid relative import in {file_path}")
                prefix = parent[:len(parent)-node.level+1] if node.level else []
                module = prefix + (node.module.split(".") if node.module else [])
                include(module, relative=bool(node.level))
                for alias in node.names:
                    child = module + [alias.name]
                    if module_file(child):
                        include(child, relative=bool(node.level))
                    else:
                        init = module_file(module)
                        if not init or not init.endswith("/__init__.py") or alias.name == "*":
                            continue
                        symbols = symtable.symtable(sources[init], init, "exec")
                        name = alias.name
                        if name in symbols.get_identifiers():
                            symbol = symbols.lookup(name)
                            if symbol.is_assigned() or symbol.is_namespace():
                                continue
                            if symbol.is_imported() and init != file_path:
                                continue
                        raise ValueError(f"{file_path} imports missing local module {'.'.join(child)}")
    return sorted(visited)


def inspect_bundle(run, log):
    run = run.resolve()
    raw = log.read_text()
    header, body = raw.split("\n[Code]\n", 1)
    params = json.loads(next(line.removeprefix("Parameters: ") for line in header.splitlines()
                             if line.startswith("Parameters: ")))
    sources = {}
    for line in body.split("\n[Training]\n", 1)[0].splitlines():
        record = json.loads(line)
        path = Path(record["path"])
        if (path.parts[:1] != ("course",) or ".." in path.parts
                or (path.suffix != ".py" and path != Path("course/LICENSE"))):
            raise ValueError(f"Invalid course source path {path}")
        rel = path.relative_to("course").as_posix()
        if rel in sources:
            raise ValueError(f"Duplicate embedded source {rel}")
        sources[rel] = record["contents"]
    train_files = closure(sources, "train.py")
    infer_files = closure(sources, "infer.py")
    frozen = snapshot_for(run)
    code_hashes = {p: sha256(src.encode("utf-8")).hexdigest() for p, src in sources.items()}
    if frozen:
        snapshot_hashes = {p.relative_to(frozen).as_posix(): digest(p) for p in frozen.rglob("*.py")}
        if (frozen / "LICENSE").is_file():
            snapshot_hashes["LICENSE"] = digest(frozen / "LICENSE")
        if code_hashes != snapshot_hashes:
            changed = sorted(k for k in code_hashes.keys() | snapshot_hashes.keys()
                             if code_hashes.get(k) != snapshot_hashes.get(k))
            raise ValueError(f"Logged source differs from frozen queue snapshot {frozen}: {changed}")
    config_path = run / "model/config.json"
    if json.loads(config_path.read_text()) != params.get("config"):
        raise ValueError("model/config.json differs from logged Parameters.config")
    count = params.get("model_parameters")
    if type(count) is not int or not 500_000_000 < count < 2_000_000_000:
        raise ValueError(f"Invalid logged model parameter count {count}")
    files = {"model/config.json": digest(config_path)}
    bundle_sources = infer_files + (["LICENSE"] if "LICENSE" in sources else [])
    for name in bundle_sources:
        if digest(run/name) != code_hashes[name]:
            raise ValueError(f"Bundled file differs from embedded source: {name}")
        files[name] = code_hashes[name]
    for name, expected in GPT2_DIGESTS.items():
        rel = f"model/tokenizer/{name}"
        if digest(run/rel) != expected:
            raise ValueError(f"Offline GPT-2 tokenizer fingerprint mismatch: {name}")
        files[rel] = expected
    return {"snapshot": str(frozen) if frozen else None, "logged_source_sha256": code_hashes,
            "training_source_files": train_files, "inference_source_files": infer_files,
            "model_parameters": count, "bundle_sha256": files}
