"""Build one fresh validation SlotIndex in an isolated CPU process during formal training."""
import json
import sys
import time

from exact_match import SlotIndex


def main():
    req = json.loads(sys.stdin.readline())
    t0 = time.perf_counter()
    index = SlotIndex.create(req["path"], req["files"], req["threads"], req["cpus"], [])
    t1 = time.perf_counter()
    index.build()
    t2 = time.perf_counter()
    # Signal parent immediately once the table is built; do NOT stall the clock on 100 GiB arena munmap.
    print(json.dumps({
        "allocation_seconds": round(t1 - t0, 3),
        "build_seconds": round(t2 - t1, 3),
        "release_seconds": 0.0,
    }), flush=True)
    # Keep memfd/mapping alive until parent closes stdin after all ranks attach, then free scratch asynchronously.
    sys.stdin.read()
    index.release()
    del index


if __name__ == "__main__":
    main()
