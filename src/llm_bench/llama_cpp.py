"""Runner wrapping a prebuilt llama.cpp `llama-bench` binary.

llama-bench is invoked once per repetition with `-r 1 -o json`; this module does the
warm-up, repetition, median/p95 aggregation and peak-RSS sampling. The binary is never
downloaded here.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import psutil

from llm_bench.runner import (
    ModelInfo,
    RunOutcome,
    RunParams,
    coefficient_of_variation,
    median,
    percentile,
)

# Rough KV-cache + runtime overhead used only for the pre-run RAM check.
_KV_BYTES_PER_TOKEN = 128 * 1024
_MODEL_OVERHEAD = 1.15
_OOM_MARKERS = ("out of memory", "failed to allocate", "bad_alloc", "cudamalloc failed")


@dataclass
class ExecResult:
    returncode: int
    stdout: str
    stderr: str
    wall_ms: float
    peak_rss_bytes: int


ExecFn = Callable[[list[str]], ExecResult]


class _TreeRssSampler:
    """Sum RSS of a process and its descendants.

    `children(recursive=True)` walks the whole process table and dominates sampling cost, so
    the child list is cached and only rebuilt every `refresh_every` samples; between
    refreshes only the cached processes are read. A child that spawned and exited between
    refreshes is missed, but any long-lived worker (what dominates peak RSS) is picked up
    within `refresh_every * poll` seconds.
    """

    def __init__(self, pid: int, refresh_every: int = 10) -> None:
        self._root = psutil.Process(pid)
        self._refresh_every = max(1, refresh_every)
        self._children: list[psutil.Process] = []
        self._count = 0

    @staticmethod
    def _rss(proc: psutil.Process) -> int:
        with proc.oneshot():
            return int(proc.memory_info().rss)

    def sample(self) -> int:
        """Return current tree RSS in bytes; raises psutil.Error if the root is gone."""
        if self._count % self._refresh_every == 0:
            try:
                self._children = self._root.children(recursive=True)
            except psutil.Error:
                self._children = []
        self._count += 1
        rss = self._rss(self._root)
        alive: list[psutil.Process] = []
        for child in self._children:
            try:
                rss += self._rss(child)
            except psutil.NoSuchProcess:
                continue
            except psutil.Error:
                pass
            alive.append(child)
        self._children = alive
        return rss


def default_exec(cmd: list[str], poll_s: float = 0.05) -> ExecResult:
    """Run cmd, sampling RSS of the process tree with psutil to find the peak."""
    peak = 0
    start = time.perf_counter()
    with (
        tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as out,
        tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as err,
    ):
        proc = subprocess.Popen(cmd, stdout=out, stderr=err)
        try:
            sampler: _TreeRssSampler | None = _TreeRssSampler(proc.pid)
        except psutil.Error:
            sampler = None
        while proc.poll() is None:
            if sampler is not None:
                try:
                    peak = max(peak, sampler.sample())
                except psutil.Error:
                    pass
            time.sleep(poll_s)
        wall_ms = (time.perf_counter() - start) * 1000
        out.seek(0)
        err.seek(0)
        return ExecResult(proc.returncode, out.read(), err.read(), wall_ms, peak)


def parse_llama_bench(stdout: str) -> dict[str, Any]:
    """Extract pp/tg tokens-per-second and model info from llama-bench JSON output."""
    data = json.loads(stdout)
    if isinstance(data, dict):
        data = [data]
    pp = tg = None
    for row in data:
        n_prompt, n_gen = int(row.get("n_prompt", 0)), int(row.get("n_gen", 0))
        if n_prompt > 0 and n_gen == 0:
            pp = row
        elif n_gen > 0 and n_prompt == 0:
            tg = row
    if pp is None or tg is None:
        raise ValueError("llama-bench output lacks prompt and generation rows")
    return {
        "pp_ts": float(pp["avg_ts"]),
        "tg_ts": float(tg["avg_ts"]),
        "n_prompt": int(pp["n_prompt"]),
        "n_gen": int(tg["n_gen"]),
        "params": int(pp.get("model_n_params", 0)),
        "build": str(pp.get("build_commit") or pp.get("build_number") or "unknown"),
        "backend": str(pp.get("backends", "cpu")).split(",")[0].strip().lower() or "cpu",
    }


def estimate_required_bytes(model: ModelInfo, params: RunParams) -> int:
    return int(model.file_size_bytes * _MODEL_OVERHEAD) + params.n_ctx * _KV_BYTES_PER_TOKEN


class LlamaCppRunner:
    name = "llama.cpp"

    def __init__(
        self,
        bin_path: str = "llama-bench",
        exec_fn: ExecFn = default_exec,
        available_ram_fn: Callable[[], int] = lambda: int(psutil.virtual_memory().available),
    ) -> None:
        self.bin_path = bin_path
        self.exec_fn = exec_fn
        self.available_ram_fn = available_ram_fn
        self.version = "unknown"
        self.backend = "cpu"

    def build_command(self, model: ModelInfo, params: RunParams) -> list[str]:
        n_prompt = max(1, min(params.n_prompt, params.n_ctx - params.n_predict))
        cmd = [
            self.bin_path,
            "-m",
            str(model.path),
            "-p",
            str(n_prompt),
            "-n",
            str(params.n_predict),
            "-ngl",
            str(params.n_gpu_layers),
            "-r",
            "1",
            "-o",
            "json",
        ]
        if params.threads:
            cmd += ["-t", str(params.threads)]
        return cmd

    def run(self, model: ModelInfo, params: RunParams) -> RunOutcome:
        need, avail = estimate_required_bytes(model, params), self.available_ram_fn()
        if params.n_gpu_layers == 0 and need > avail:
            return RunOutcome(
                status="skipped",
                error=f"insufficient available RAM: need ~{need} bytes, have {avail} bytes",
            )
        cmd = self.build_command(model, params)
        samples: list[dict[str, Any]] = []
        peak_rss = 0
        load_ms: float | None = None
        for i in range(params.warmup + params.runs):
            res = self.exec_fn(cmd)
            if res.returncode != 0:
                text = res.stderr.lower()
                status = "oom" if any(m in text for m in _OOM_MARKERS) else "error"
                tail = res.stderr.strip()[-300:] or f"exit code {res.returncode}"
                return RunOutcome(status=status, error=tail)
            try:
                parsed = parse_llama_bench(res.stdout)
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                return RunOutcome(status="error", error=f"cannot parse llama-bench output: {exc}")
            ttft = parsed["n_prompt"] / parsed["pp_ts"] * 1000
            latency = ttft + parsed["n_gen"] / parsed["tg_ts"] * 1000
            if load_ms is None:
                # Estimate: wall time of the first process minus its measured compute time.
                load_ms = max(0.0, res.wall_ms - latency)
            if i < params.warmup:
                continue
            peak_rss = max(peak_rss, res.peak_rss_bytes)
            samples.append({**parsed, "ttft": ttft, "latency": latency})
        if not samples:
            return RunOutcome(status="error", error="no measured runs (runs must be >= 1)")
        pp = [s["pp_ts"] for s in samples]
        tg = [s["tg_ts"] for s in samples]
        lat = [s["latency"] for s in samples]
        self.version = samples[-1]["build"]
        self.backend = samples[-1]["backend"]
        return RunOutcome(
            status="ok",
            params_count=samples[-1]["params"] or 1,
            metrics={
                "promptTokensPerSec": median(pp),
                "genTokensPerSec": median(tg),
                "ttftMs": median([s["ttft"] for s in samples]),
                "peakRssBytes": peak_rss,
                "loadTimeMs": load_ms or 0.0,
                "latencyMs": {"p50": median(lat), "p95": percentile(lat, 95)},
            },
            cv={
                "promptTokensPerSec": coefficient_of_variation(pp),
                "genTokensPerSec": coefficient_of_variation(tg),
            },
            runtime_version=self.version,
            backend=self.backend,
        )
