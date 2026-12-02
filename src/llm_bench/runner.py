"""Runner protocol, shared run types, statistics helpers and a deterministic FakeRunner."""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

Metrics = dict[str, Any]


@dataclass(frozen=True)
class RunParams:
    threads: int | None = None
    n_ctx: int = 4096
    n_predict: int = 128
    n_prompt: int = 512
    runs: int = 5
    warmup: int = 1
    n_gpu_layers: int = 0


@dataclass(frozen=True)
class ModelInfo:
    path: Path
    name: str
    quant: str
    file_size_bytes: int


@dataclass
class RunOutcome:
    """Result of benchmarking one model. `status` is ok/error/skipped/oom."""

    status: str
    params_count: int = 1
    metrics: Metrics | None = None
    error: str | None = None
    cv: dict[str, float] = field(default_factory=dict)
    runtime_version: str | None = None
    backend: str | None = None


class Runner(Protocol):
    name: str
    version: str
    backend: str

    def run(self, model: ModelInfo, params: RunParams) -> RunOutcome: ...


def median(values: list[float]) -> float:
    return float(statistics.median(values))


def percentile(values: list[float], pct: float) -> float:
    """Linear-interpolated percentile, pct in [0, 100]."""
    if not values:
        raise ValueError("percentile of empty list")
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct / 100.0
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return float(ordered[low] + (ordered[high] - ordered[low]) * (rank - low))


def coefficient_of_variation(values: list[float]) -> float:
    """stdev / mean as a fraction; 0 for fewer than two samples."""
    if len(values) < 2:
        return 0.0
    mean = statistics.fmean(values)
    return float(statistics.stdev(values) / mean) if mean else 0.0


class FakeRunner:
    """Deterministic runner for tests and dry runs. Never touches the model file."""

    name = "fake"
    version = "0.0.0"
    backend = "cpu"

    def __init__(self, gen_tps: float = 20.0, outcomes: dict[str, RunOutcome] | None = None):
        self.gen_tps = gen_tps
        self.outcomes = outcomes or {}
        self.calls: list[tuple[ModelInfo, RunParams]] = []

    def run(self, model: ModelInfo, params: RunParams) -> RunOutcome:
        self.calls.append((model, params))
        key = f"{model.name}:{model.quant}"
        if key in self.outcomes:
            return self.outcomes[key]
        gb = max(model.file_size_bytes, 1) / 1e9
        gen = self.gen_tps / max(gb, 0.1) * 4.0
        return RunOutcome(
            status="ok",
            params_count=max(int(model.file_size_bytes * 2), 1),
            metrics={
                "promptTokensPerSec": gen * 15,
                "genTokensPerSec": gen,
                "ttftMs": 300.0,
                "peakRssBytes": int(model.file_size_bytes * 1.15),
                "loadTimeMs": 1000.0,
                "latencyMs": {"p50": 2000.0, "p95": 2500.0},
            },
            cv={"genTokensPerSec": 0.02, "promptTokensPerSec": 0.02},
        )
