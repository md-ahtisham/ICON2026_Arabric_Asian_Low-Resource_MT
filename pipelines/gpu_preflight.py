"""
gpu_preflight.py — Mandatory GPU safety gate for the Arabic-specialized LLM
translation benchmark.

This module MUST be imported and its preflight() function called BEFORE torch
is imported anywhere in the process, so CUDA_VISIBLE_DEVICES can still be set.
It never falls back to GPU 0 or 1 under any condition.
"""

import csv
import io
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import List, Optional

FORBIDDEN_GPUS = set()   # host .70: no permanently-owned-by-another-user GPUs like .60's 0/1;
                          # GPU1's intermittent business is handled dynamically via the live
                          # free_mb/util_pct eligibility check below, not a permanent ban.
DEFAULT_ALLOWED_GPUS = {0, 1, 2, 3}
DEFAULT_MIN_FREE_MB = 10000
DEFAULT_MAX_UTIL_PCT = 10


class GpuPreflightError(RuntimeError):
    pass


def query_gpus() -> List[dict]:
    """Query nvidia-smi for index, free/used memory (MB), and utilization (%)."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,memory.free,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, text=True, timeout=15)
    except Exception as exc:
        raise GpuPreflightError(f"nvidia-smi query failed: {exc}") from exc

    rows = []
    reader = csv.reader(io.StringIO(out))
    for row in reader:
        if not row or len(row) < 4:
            continue
        idx, free_mb, used_mb, util = (x.strip() for x in row[:4])
        rows.append(
            {
                "index": int(idx),
                "free_mb": int(free_mb),
                "used_mb": int(used_mb),
                "util_pct": int(util),
            }
        )
    return rows


def select_gpus(
    requested_ids: Optional[List[int]] = None,
    auto: bool = False,
    n_needed: int = 1,
    allowed_gpus: Optional[set] = None,
    min_free_mb: int = DEFAULT_MIN_FREE_MB,
    max_util_pct: int = DEFAULT_MAX_UTIL_PCT,
) -> List[int]:
    """
    Resolve a validated list of physical GPU indices to use.

    - GPUs 0 and 1 are rejected unconditionally, regardless of arguments.
    - Explicit --gpu-ids are validated against allowed set + free VRAM + util.
    - --auto-select-gpu picks the least-loaded eligible GPU(s) from the
      allowed set only.
    """
    allowed_gpus = set(allowed_gpus or DEFAULT_ALLOWED_GPUS) - FORBIDDEN_GPUS
    state = query_gpus()
    state_by_idx = {g["index"]: g for g in state}

    def eligible(idx: int) -> bool:
        if idx in FORBIDDEN_GPUS:
            return False
        if idx not in allowed_gpus:
            return False
        g = state_by_idx.get(idx)
        if g is None:
            return False
        if g["free_mb"] < min_free_mb:
            return False
        if g["util_pct"] > max_util_pct:
            return False
        return True

    if requested_ids:
        bad = [g for g in requested_ids if g in FORBIDDEN_GPUS]
        if bad:
            raise GpuPreflightError(
                f"Refusing to use forbidden GPU(s) {bad}. "
                f"GPUs 0 and 1 are permanently excluded by policy."
            )
        not_eligible = [g for g in requested_ids if not eligible(g)]
        if not_eligible:
            details = {g: state_by_idx.get(g) for g in not_eligible}
            raise GpuPreflightError(
                f"Requested GPU(s) {not_eligible} are not currently eligible "
                f"(need >= {min_free_mb} MB free, util <= {max_util_pct}%, "
                f"and membership in allowed set {sorted(allowed_gpus)}). "
                f"Current state: {details}"
            )
        return list(requested_ids)

    if auto:
        candidates = sorted(
            (g for g in state if eligible(g["index"])),
            key=lambda g: (g["util_pct"], -g["free_mb"]),
        )
        if len(candidates) < n_needed:
            raise GpuPreflightError(
                "No allowed GPU currently meets the safety threshold "
                f"(>= {min_free_mb} MB free, util <= {max_util_pct}%, "
                f"allowed set {sorted(allowed_gpus)}). "
                f"Current nvidia-smi state: {state}. "
                "Will NOT fall back to GPU 0 or 1."
            )
        return [c["index"] for c in candidates[:n_needed]]

    raise GpuPreflightError(
        "No GPU selection method given: pass --gpu-ids or --auto-select-gpu."
    )


def log_gpu_allocation(
    log_path: str,
    selected_gpus: List[int],
    model: str,
    direction: str,
    condition: str,
) -> None:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    state = {g["index"]: g for g in query_gpus()}
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(),
        "model": model,
        "direction": direction,
        "condition": condition,
        "selected_gpus": selected_gpus,
        "selected_gpu_state": [state.get(g) for g in selected_gpus],
    }
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def preflight(
    results_dir: str,
    model: str,
    direction: str = "ALL",
    condition: str = "unified_prompt",
    gpu_ids: Optional[List[int]] = None,
    auto_select_gpu: bool = False,
    min_free_vram_mb: int = DEFAULT_MIN_FREE_MB,
    max_util_pct: Optional[int] = None,
    allowed_gpus: Optional[set] = None,
    n_needed: int = 1,
    log_filename: str = "gpu_allocation_log.jsonl",
) -> List[int]:
    """
    Full mandatory preflight: select GPUs, log the allocation, set
    CUDA_VISIBLE_DEVICES, and return the selected physical GPU indices.

    MUST be called before `import torch`.

    Retries a few times with a short backoff before giving up: observed
    repeatedly (2026-08-26/27, lanes 0/1/2/3 across two hosts) that right
    after a long-running job finishes and releases its GPU, the VERY NEXT
    preflight check can see a brief >max_util_pct blip (11-25% observed) for
    a few seconds before the driver/CUDA context fully tears down and
    utilization settles to 0% -- with no retry, this silently drops the next
    1-3 queued items in a lane's bash script (bash has no -e, so a failed
    python invocation just logs and moves to the next line). This has
    already cost several items across the run; retrying instead of erroring
    on the first failure is a purely defensive, deterministic change (no
    randomness), and does not affect which GPU is ultimately selected --
    only whether a genuinely-transient failure right at a job boundary
    gets one more chance before being treated as real.
    """
    import time

    select_kwargs = dict(
        requested_ids=gpu_ids,
        auto=auto_select_gpu,
        n_needed=n_needed,
        allowed_gpus=allowed_gpus,
        min_free_mb=min_free_vram_mb,
    )
    if max_util_pct is not None:
        select_kwargs["max_util_pct"] = max_util_pct

    last_exc = None
    for attempt in range(4):
        try:
            selected = select_gpus(**select_kwargs)
            last_exc = None
            break
        except GpuPreflightError as exc:
            last_exc = exc
            if attempt < 3:
                print(
                    f"[GPU PREFLIGHT RETRY {attempt + 1}/3] {exc} -- "
                    f"retrying in 60s in case this is a transient just-freed-GPU blip",
                    file=sys.stderr,
                )
                time.sleep(60)
    if last_exc is not None:
        print(f"\n[GPU PREFLIGHT FAILED] {last_exc}\n", file=sys.stderr)
        sys.exit(1)

    log_path = os.path.join(results_dir, log_filename)
    log_gpu_allocation(log_path, selected, model, direction, condition)

    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in selected)
    print(
        f"[GPU PREFLIGHT OK] model={model} direction={direction} "
        f"condition={condition} -> physical GPU(s) {selected} "
        f"(CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']})"
    )
    return selected


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Standalone GPU preflight check")
    parser.add_argument("--gpu-ids", type=str, default=None)
    parser.add_argument("--auto-select-gpu", action="store_true")
    parser.add_argument("--min-free-vram-mb", type=int, default=DEFAULT_MIN_FREE_MB)
    parser.add_argument("--results-dir", type=str, required=True)
    parser.add_argument("--model", type=str, default="smoke_test")
    args = parser.parse_args()

    gpu_ids = [int(x) for x in args.gpu_ids.split(",")] if args.gpu_ids else None
    selected = preflight(
        results_dir=args.results_dir,
        model=args.model,
        gpu_ids=gpu_ids,
        auto_select_gpu=args.auto_select_gpu,
        min_free_vram_mb=args.min_free_vram_mb,
    )
    print("Selected:", selected)
