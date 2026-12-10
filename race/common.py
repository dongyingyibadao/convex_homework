import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def signature(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def run_command(command, *, cwd, env, log, timeout, input_text=None, cancelled=None):
    """Wait on an owned process group and stop it on failure, timeout or cancellation."""
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(mode="w+b") as stdin, log.open("ab") as output:
        if input_text is not None:
            stdin.write(input_text.encode("utf-8"))
            stdin.seek(0)
        proc = subprocess.Popen(command, cwd=cwd, env={**os.environ, **env},
                                stdin=stdin if input_text is not None else subprocess.DEVNULL,
                                stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + timeout
        try:
            while proc.poll() is None:
                if cancelled and cancelled():
                    raise RuntimeError(f"Command cancelled. See {log}")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Command exceeded {timeout:g}s. See {log}")
                try:
                    proc.wait(timeout=min(0.25, remaining))
                except subprocess.TimeoutExpired:
                    continue
            if proc.returncode:
                raise RuntimeError(f"Command exited with code {proc.returncode}. See {log}")
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            raise
