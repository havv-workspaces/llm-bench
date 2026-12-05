from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from llm_bench.fetch import FetchError, fetch
from llm_bench.llama_cpp import ExecResult, LlamaCppRunner, parse_llama_bench
from llm_bench.runner import ModelInfo, RunParams

MODEL = ModelInfo(Path("m.gguf"), "m", "Q4_K_M", 1_000_000_000)


def _out(pp: float, tg: float) -> str:
    base = {"model_n_params": 1_500_000_000, "build_commit": "abc123", "backends": "CUDA"}
    return json.dumps(
        [
            {**base, "n_prompt": 512, "n_gen": 0, "avg_ts": pp},
            {**base, "n_prompt": 0, "n_gen": 128, "avg_ts": tg},
        ]
    )


def _runner(
    results: list[ExecResult], avail: int = 10**12
) -> tuple[LlamaCppRunner, list[list[str]]]:
    calls: list[list[str]] = []
    it = iter(results)

    def fake_exec(cmd: list[str]) -> ExecResult:
        calls.append(cmd)
        return next(it)

    return LlamaCppRunner("llama-bench", fake_exec, lambda: avail), calls


def test_parse_llama_bench() -> None:
    p = parse_llama_bench(_out(1000, 50))
    assert (p["pp_ts"], p["tg_ts"], p["params"], p["backend"]) == (1000, 50, 1_500_000_000, "cuda")


def test_parse_missing_rows() -> None:
    with pytest.raises(ValueError):
        parse_llama_bench("[]")


def test_warmup_repeats_and_aggregation() -> None:
    rs = [ExecResult(0, _out(1000, 50), "", 5000, 100)]  # warm-up
    rs += [
        ExecResult(0, _out(1000, tg), "", 4000, rss)
        for tg, rss in ((40, 500), (50, 900), (60, 700))
    ]
    runner, calls = _runner(rs)
    out = runner.run(MODEL, RunParams(runs=3, warmup=1, threads=4))
    assert len(calls) == 4 and "-t" in calls[0] and "4" in calls[0]
    assert out.status == "ok" and out.params_count == 1_500_000_000
    m = out.metrics
    assert m is not None
    assert m["genTokensPerSec"] == 50 and m["peakRssBytes"] == 900
    assert m["latencyMs"]["p95"] >= m["latencyMs"]["p50"]
    assert m["ttftMs"] == pytest.approx(512 / 1000 * 1000)
    assert m["loadTimeMs"] > 0
    assert out.cv["genTokensPerSec"] == pytest.approx(0.2)
    assert out.backend == "cuda" and out.runtime_version == "abc123"


def test_skipped_when_ram_insufficient_and_binary_not_run() -> None:
    runner, calls = _runner([], avail=10_000)
    out = runner.run(MODEL, RunParams())
    assert out.status == "skipped" and "RAM" in (out.error or "") and not calls


def test_oom_and_error_statuses() -> None:
    runner, _ = _runner([ExecResult(1, "", "CUDA error: out of memory", 1, 0)])
    assert runner.run(MODEL, RunParams()).status == "oom"
    runner, _ = _runner([ExecResult(2, "", "boom", 1, 0)])
    out = runner.run(MODEL, RunParams())
    assert out.status == "error" and out.error == "boom"


def test_bad_output_is_error() -> None:
    runner, _ = _runner([ExecResult(0, "not json", "", 1, 0)])
    assert runner.run(MODEL, RunParams()).status == "error"


def test_fetch_verifies_sha256(tmp_path: Path) -> None:
    src = tmp_path / "src.bin"
    src.write_bytes(b"hello model")
    good = hashlib.sha256(b"hello model").hexdigest()
    dest = tmp_path / "models" / "m.gguf"
    fetch(src.as_uri(), good, dest)
    assert dest.read_bytes() == b"hello model"
    bad_dest = tmp_path / "models" / "bad.gguf"
    with pytest.raises(FetchError):
        fetch(src.as_uri(), "0" * 64, bad_dest)
    assert not bad_dest.exists() and not list(bad_dest.parent.glob("*.part"))


def test_fetch_rejects_bad_scheme_and_digest(tmp_path: Path) -> None:
    with pytest.raises(FetchError):
        fetch("http://example.invalid/x", "0" * 64, tmp_path / "x")
    with pytest.raises(FetchError):
        fetch("https://example.invalid/x", "zz", tmp_path / "x")


class _FakeProc:
    def __init__(self, rss: int, dead_after: int | None = None) -> None:
        self.rss, self.dead_after, self.reads = rss, dead_after, 0

    def oneshot(self):  # type: ignore[no-untyped-def]
        import contextlib

        return contextlib.nullcontext()

    def memory_info(self):  # type: ignore[no-untyped-def]
        import types

        import psutil

        if self.dead_after is not None and self.reads >= self.dead_after:
            raise psutil.NoSuchProcess(1)
        self.reads += 1
        return types.SimpleNamespace(rss=self.rss)


def test_tree_sampler_caches_children_and_tolerates_exit() -> None:
    from llm_bench.llama_cpp import _TreeRssSampler

    root, stable, dying = _FakeProc(100), _FakeProc(10), _FakeProc(1000, dead_after=1)
    calls = {"n": 0}

    def children(recursive: bool = False) -> list[_FakeProc]:
        calls["n"] += 1
        return [stable, dying]

    root.children = children  # type: ignore[attr-defined]
    s = _TreeRssSampler(__import__("os").getpid(), refresh_every=3)
    s._root = root  # type: ignore[assignment]
    got = [s.sample() for _ in range(6)]
    assert got[0] == 1110  # peak is not lost: first sample sees the whole tree
    assert got[1:] == [110] * 5  # dying child dropped without raising
    assert calls["n"] == 2  # refreshed at samples 0 and 3 only


def test_tree_sampler_sees_real_child() -> None:
    import subprocess
    import sys

    from llm_bench.llama_cpp import _TreeRssSampler

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        import os

        s = _TreeRssSampler(os.getpid(), refresh_every=1)
        import psutil

        own = psutil.Process().memory_info().rss
        assert s.sample() > own  # includes the child's RSS
    finally:
        child.kill()
        child.wait()
