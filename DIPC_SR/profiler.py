"""
profiler.py
=============================================================================
Phase 5: Profiling & Validation Module.

Tracks and audits across all execution phases (Baseline, Phase 2 Incremental,
Phase 3 Full DIPC-SR):
  1. Wall-clock CPU time & OS user/system CPU time (time.perf_counter + psutil).
  2. Peak Python heap allocations (tracemalloc) & process RSS footprint (psutil).
  3. GPU device detection & memory telemetry (CUDA via PyTorch / nvidia-smi hook).
  4. Fine-grained cache hit/miss ratios & operation mix per swarm iteration.
  5. Mathematical Exactness Validation against independent StaticRSTEvaluator.
=============================================================================
"""

import os
import subprocess
import time
import tracemalloc
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple

import psutil

from .datasets import RSTDataset
from .baseline_rst import StaticRSTEvaluator


@dataclass
class GPUTelemetry:
    available: bool
    backend: str
    device_name: str
    peak_vram_mb: float
    note: str


@dataclass
class PhaseProfileRecord:
    dataset_name: str
    phase_name: str
    mode: str
    reduct: Tuple[int, ...]
    reduct_cardinality: int
    n_features: int
    n_objects: int
    reduction_ratio_pct: float
    reported_gamma: float
    verified_static_gamma: float
    exact_match_validated: bool
    wall_time_s: float
    cpu_user_s: float
    cpu_sys_s: float
    peak_heap_mb: float
    rss_before_mb: float
    rss_after_mb: float
    rss_delta_mb: float
    gpu_info: GPUTelemetry
    eval_requests: int
    actual_partition_ops: int
    lru_hits: int
    trie_exact_hits: int
    trie_mono_hits: int
    inc_refine_ops: int
    inc_swap_ops: int
    fallback_full_scans: int
    direct_full_scans: int
    zero_scan_inherits: int
    cache_evictions: int
    cache_peak_kb: float
    trie_peak_kb: float
    rows_scanned: int
    static_equivalent_rows: int
    row_scan_reduction_pct: float
    cache_hit_rate_pct: float
    iteration_trace: List[Dict[str, Any]] = field(default_factory=list)


_CACHED_CUDA_UNAVAILABLE: Optional[GPUTelemetry] = None


def probe_gpu_telemetry() -> GPUTelemetry:
    """Inspects CUDA GPU availability via PyTorch or nvidia-smi CLI safely (caches non-GPU result)."""
    global _CACHED_CUDA_UNAVAILABLE
    if _CACHED_CUDA_UNAVAILABLE is not None:
        return _CACHED_CUDA_UNAVAILABLE

    try:
        import torch  # type: ignore
        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            name = torch.cuda.get_device_name(idx)
            peak_mb = torch.cuda.max_memory_allocated(idx) / (1024.0 * 1024.0)
            return GPUTelemetry(
                available=True,
                backend="PyTorch CUDA",
                device_name=name,
                peak_vram_mb=peak_mb,
                note="Active CUDA device",
            )
    except Exception:
        pass

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        if out:
            parts = out.splitlines()[0].split(",")
            return GPUTelemetry(
                available=True,
                backend="nvidia-smi",
                device_name=parts[0].strip(),
                peak_vram_mb=float(parts[1].strip()) if len(parts) > 1 else 0.0,
                note="Detected via nvidia-smi",
            )
    except Exception:
        pass

    _CACHED_CUDA_UNAVAILABLE = GPUTelemetry(
        available=False,
        backend="CPU Only",
        device_name="None (No CUDA GPU detected)",
        peak_vram_mb=0.0,
        note="Executed on CPU; GPU telemetry verified inactive",
    )
    return _CACHED_CUDA_UNAVAILABLE


@contextmanager
def resource_monitor():
    """Context manager measuring CPU wall/user/sys time, tracemalloc peak, and RSS."""
    gpu_info = probe_gpu_telemetry()
    proc = psutil.Process(os.getpid())
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()

    cpu_before = proc.cpu_times()
    rss_before = proc.memory_info().rss / (1024.0 * 1024.0)
    t0 = time.perf_counter()

    metrics: Dict[str, Any] = {}
    try:
        yield metrics
    finally:
        wall = time.perf_counter() - t0
        cpu_after = proc.cpu_times()
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        rss_after = proc.memory_info().rss / (1024.0 * 1024.0)

        metrics["wall_time_s"] = wall
        metrics["cpu_user_s"] = max(0.0, cpu_after.user - cpu_before.user)
        metrics["cpu_sys_s"] = max(0.0, cpu_after.system - cpu_before.system)
        metrics["peak_heap_mb"] = peak_bytes / (1024.0 * 1024.0)
        metrics["rss_before_mb"] = rss_before
        metrics["rss_after_mb"] = rss_after
        metrics["rss_delta_mb"] = max(0.0, rss_after - rss_before)
        metrics["gpu_info"] = gpu_info


def validate_reduct_independently(
    dataset: RSTDataset,
    reduct: Tuple[int, ...],
    reported_gamma: float,
    atol: float = 1e-9,
) -> Tuple[float, bool]:
    """
    Independently verifies that the reduct's dependency computed by Phase 2/3
    matches classical static Rough Set POS_R(D) calculation with zero error.
    """
    static_ev = StaticRSTEvaluator(dataset)
    verified = static_ev.compute_gamma_only(tuple(sorted(reduct)))
    is_valid = abs(verified - reported_gamma) <= atol
    return verified, is_valid

