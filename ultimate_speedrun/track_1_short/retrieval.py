"""Train-causal exact-match retrieval (PR #367) + validation table-vote mixture (PR #399).

Course compliance:
  * Training rows come from a StreamIndex over strictly earlier training steps only.
  * Validation rows & table-vote counts come from a fresh SlotIndex over the configured
    official training shards only (no validation shard ever enters the index).
  * Every allocation, corpus read, index build, and query executes strictly AFTER the formal
    training clock starts. During warmup/graph-capture, zero-weight `blank()` hints are used.
"""
import glob
import json
import os
import subprocess
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np
import torch
import torch.distributed as dist
from exact_match import SlotIndex, StreamIndex, memfd

BUILD_THREADS = int(os.environ.get("RETR_BUILD_THREADS", "64"))
TRAIN_ENTRIES = int(os.environ.get("RETRAIN_CANDIDATES", "2"))
VAL_ENTRIES = int(os.environ.get("REVAL_CANDIDATES", "8"))

# Pseudo-counts per match length (6, 10, 20) from PR #399 (table-vote).
VOTE_K = (
    float(os.environ.get("VOTE_K6", "706.6")),
    float(os.environ.get("VOTE_K10", "43.39")),
    float(os.environ.get("VOTE_K20", "2.694")),
)


def blank(n: int, entries: int, device=None) -> torch.Tensor:
    """Rows of `n` positions with no retrieval match (cell=0, padding entries carry count 0)."""
    out = torch.zeros(n + 2 * entries, dtype=torch.int32, device=device)
    out[n::2] = torch.arange(entries, device=device) % n
    return out


def shared(group, create, attach):
    """Rank 0 creates a memfd-backed shared object and broadcasts /proc/<pid>/fd/<fd> to peers."""
    rank = dist.get_rank(group)
    fd = memfd("exact-match") if rank == 0 else None
    path = [f"/proc/{os.getpid()}/fd/{fd}" if rank == 0 else None]
    dist.broadcast_object_list(path, src=0, group=group)
    index = create(path[0]) if rank == 0 else None
    dist.barrier(group)
    if rank != 0:
        index = attach(path[0])
    dist.barrier(group)
    if rank == 0:
        os.close(fd)
    return index


def query_rows(index: SlotIndex, tokens: np.ndarray, count: int, device=None) -> torch.Tensor:
    """Query exact `count` causal tokens and right-pad to `len(tokens)` with zero-weight blank entries."""
    n = len(tokens)
    capacity = VAL_ENTRIES * n
    if count == 0:
        return blank(n, capacity, device)
    rows, lost = index.query(np.ascontiguousarray(tokens[:count], dtype=np.uint16), capacity)
    if lost:
        raise RuntimeError(f"{lost} retrieval entries exceed batch capacity {capacity}")
    if count != n:
        padded = np.zeros(n + 2 * capacity, dtype=np.int32)
        padded[:count] = rows[:count]
        padded[n:] = rows[count:]
        rows = padded
    return torch.from_numpy(rows).to(device) if device is not None else torch.from_numpy(rows)


def table_vote(per_tok_losses: torch.Tensor, index: SlotIndex, inputs_u16: np.ndarray,
               targets_u16: np.ndarray, count: int) -> torch.Tensor:
    """PR #399 Bayesian table vote applied to the first `count` valid per-token losses.

    p_final = (hits_L + k_L * p_prev) / (total_L + k_L) for L in (6, 10, 20).
    Exact normalized probability distribution over the vocabulary (sum_v p_final(v) == 1).
    """
    if count == 0:
        return per_tok_losses[:0]
    counts = index.query_counts(
        np.ascontiguousarray(inputs_u16[:count], dtype=np.uint16),
        np.ascontiguousarray(targets_u16[:count], dtype=np.uint16),
    ).reshape(-1, 6)
    c = torch.from_numpy(counts.astype(np.float64)).to(per_tok_losses.device)
    p = torch.exp(-per_tok_losses[:count].double())
    for level, k in enumerate(VOTE_K):
        p = (c[:, 3 + level] + k * p) / (c[:, level] + k)
    return -torch.log(p.clamp_min(1e-30)).float()


class OnlineCache:
    """Strictly causal training retrieval rows (StreamIndex), created and built on the clock."""

    def __init__(self, files, schedule, rank: int, world: int, device: torch.device, lookahead: int, group):
        file_list = sorted(glob.glob(files))
        entries = [TRAIN_ENTRIES * n for n, _ in schedule]
        threads = min(BUILD_THREADS, len(os.sched_getaffinity(0)))
        self.index = shared(
            group,
            lambda path: StreamIndex.create(path, file_list, schedule, world, threads, [], entries),
            lambda path: StreamIndex.attach(path, file_list, schedule, rank, world, entries),
        )
        self.rank = rank
        self.builder = ThreadPoolExecutor(max_workers=1)
        self.worker = ThreadPoolExecutor(max_workers=1, initializer=torch.cuda.set_device, initargs=(device,))
        max_len = max((1 + 2 * TRAIN_ENTRIES) * n for n, _ in schedule)
        self.ring = torch.zeros((lookahead + 2, max_len), dtype=torch.int32, pin_memory=True)
        self.uploaded = [torch.cuda.Event() for _ in range(len(self.ring))]
        self.device = device
        self.jobs: dict[int, Future] = {}
        self.step0 = None

    def start(self):
        if self.rank == 0:
            self.ready = self.builder.submit(self.index.build)
        else:
            self.ready = Future()
            self.ready.set_result(None)

    def submit(self, step: int, batch):
        self.jobs[step] = self.worker.submit(self._rows, step, *batch.docs)

    def _rows(self, step: int, size: int, starts, ends):
        rows = self.index.rows(step, size, starts, ends)
        i = step % len(self.ring)
        self.uploaded[i].synchronize()
        slot = self.ring[i, :len(rows)]
        slot.numpy()[:] = rows
        return slot

    def rows(self, step: int, n: int) -> torch.Tensor:
        job = self.jobs.pop(step, None)
        if job is None or step == 0:
            self.step0 = (job, n)
            return blank(n, TRAIN_ENTRIES * n, self.device)
        if step == 1 and self.step0 is not None and self.step0[0] is not None:
            job0, n0 = self.step0
            assert job0.result().equal(blank(n0, TRAIN_ENTRIES * n0)), "step 0 had non-blank retrieval"
        rows = job.result().to(self.device, non_blocking=True)
        self.uploaded[step % len(self.ring)].record()
        return rows


class ValidationCache:
    """Fresh SlotIndex over official training shards, allocated & built in a child process on the clock."""

    def __init__(self, train_files: str, shards: int, group, print0, exclude: int = 2):
        self.print0 = print0
        all_files = sorted(glob.glob(train_files))
        self.files = all_files[exclude:exclude + shards]
        assert len(self.files) >= min(shards, len(all_files) - exclude) and len(self.files) > 0, \
            f"requested {shards} train shards after exclude={exclude}, found {len(self.files)}"
        self.group, self.rank = group, dist.get_rank(group)
        self.threads = min(BUILD_THREADS, len(os.sched_getaffinity(0)))
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.worker.submit(lambda: None).result()
        self.index: SlotIndex | None = None
        self.index_audit: dict = {}
        self.timing = ""

    def start(self, after: Future, clock_t0: float):
        self.built = self.worker.submit(self._build, after, clock_t0)

    def _build(self, after: Future, t0: float):
        error = None
        fd = None
        path = [None]
        timing = None
        proc = None
        try:
            after.result()
            if self.rank == 0:
                fd = memfd("validation-retrieval")
                path[0] = f"/proc/{os.getpid()}/fd/{fd}"
                req = {"path": path[0], "files": self.files, "threads": self.threads, "cpus": []}
                proc = subprocess.Popen(
                    [sys.executable, "-m", "track_1_short.retrieval_worker"],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                )
                proc.stdin.write(json.dumps(req) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    err_txt = proc.stderr.read()
                    raise RuntimeError(f"retrieval_worker failed: {err_txt}")
                timing = json.loads(line.strip())
        except BaseException as e:
            error = e
        failed = [error is not None]
        dist.broadcast_object_list(failed, src=0, group=self.group)
        try:
            if error is not None:
                raise error
            if failed[0]:
                raise RuntimeError("rank 0 validation SlotIndex build failed")
            dist.broadcast_object_list(path, src=0, group=self.group)
            self.index = SlotIndex.attach(path[0], [])
            dist.barrier(self.group)
            if self.rank == 0:
                ready = time.perf_counter() - t0
                self.index_audit = {
                    "shards": len(self.files),
                    "build_threads": self.threads,
                    "ready_seconds_on_clock": round(ready, 3),
                    **timing,
                }
                self.timing = (f"SlotIndex ({len(self.files)} shards, {self.threads}T) ready at {ready:.2f}s on clock "
                               f"(alloc {timing['allocation_seconds']:.2f}s, build {timing['build_seconds']:.2f}s)")
        finally:
            if proc is not None and proc.stdin is not None:
                try:
                    proc.stdin.close()  # child now releases arena asynchronously while GPU runs validation
                except OSError:
                    pass
            if fd is not None:
                os.close(fd)

    def wait(self):
        self.built.result()
        if self.rank == 0 and self.timing:
            self.print0(f"[retrieval] {self.timing}", console=True)

    def rows(self, batches: list[tuple[np.ndarray, int]], device: torch.device):
        assert self.index is not None
        jobs = [self.worker.submit(query_rows, self.index, toks, cnt) for toks, cnt in batches]
        for job in jobs:
            yield job.result().to(device)
