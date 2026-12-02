from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_bench import capacity
from llm_bench.runner import (
    FakeRunner,
    ModelInfo,
    RunParams,
    coefficient_of_variation,
    median,
    percentile,
)

ROOT = Path(__file__).resolve().parent.parent
FULL = json.loads((ROOT / "examples" / "valid-full.json").read_text(encoding="utf-8"))


def test_stats() -> None:
    assert median([1, 3, 2]) == 2
    assert percentile([1, 2, 3, 4, 5], 95) == pytest.approx(4.8)
    assert percentile([7], 95) == 7
    assert coefficient_of_variation([10, 10, 10]) == 0
    assert coefficient_of_variation([5]) == 0
    assert coefficient_of_variation([9, 11]) > 0


def test_fake_runner_is_deterministic_and_records_calls() -> None:
    runner = FakeRunner()
    model = ModelInfo(Path("m.gguf"), "m", "Q4_K_M", 4_000_000_000)
    a, b = runner.run(model, RunParams()), runner.run(model, RunParams())
    assert a == b and a.status == "ok"
    assert len(runner.calls) == 2


def test_write_roundtrip_and_no_tmp_left(tmp_path: Path) -> None:
    out = tmp_path / "sub" / "capacity.json"
    capacity.write_capacity(out, FULL)
    assert capacity.read_capacity(out) == FULL
    assert [p.name for p in out.parent.iterdir()] == ["capacity.json"]


def test_invalid_doc_not_written(tmp_path: Path) -> None:
    out = tmp_path / "capacity.json"
    bad = dict(FULL, schemaVersion="2.0.0")
    with pytest.raises(capacity.ValidationError):
        capacity.write_capacity(out, bad)
    assert not out.exists()


def test_failed_write_keeps_previous_file(tmp_path: Path) -> None:
    out = tmp_path / "capacity.json"
    capacity.write_capacity(out, FULL)
    with pytest.raises(capacity.ValidationError):
        capacity.write_capacity(out, {"schemaVersion": "1.0.0"})
    assert capacity.read_capacity(out) == FULL
    assert [p.name for p in tmp_path.iterdir()] == ["capacity.json"]


def test_read_rejects_foreign_major(tmp_path: Path) -> None:
    out = tmp_path / "c.json"
    out.write_text(json.dumps(dict(FULL, schemaVersion="2.0.0")), encoding="utf-8")
    with pytest.raises(capacity.ValidationError):
        capacity.read_capacity(out)


def test_upsert_replaces_same_model_quant() -> None:
    results = [{"model": "a", "quant": "Q4", "x": 1}, {"model": "b", "quant": "Q4", "x": 1}]
    out = capacity.upsert_result(results, {"model": "a", "quant": "Q4", "x": 2})
    assert [r["x"] for r in out if r["model"] == "a"] == [2]
    assert len(out) == 2
