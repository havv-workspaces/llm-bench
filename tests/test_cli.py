from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from llm_bench.cli import main


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "llm-bench" in capsys.readouterr().out


def test_probe_prints_machine_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["probe"]) == 0
    assert "cpu" in json.loads(capsys.readouterr().out)


def _model(tmp_path: Path, name: str, size: int) -> Path:
    p = tmp_path / name
    p.write_bytes(b"\0" * size)
    return p


def test_run_show_validate_recommend_flow(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "capacity.json"
    a, b = _model(tmp_path, "a.gguf", 1000), _model(tmp_path, "b.gguf", 2000)
    base = ["run", "--runner", "fake", "--out", str(out), "--runs", "3", "--threads", "2"]
    assert main([*base, "--model", str(a), "--quant", "Q4_K_M"]) == 0
    assert main([*base, "--model", str(b), "--quant", "Q8_0", "--name", "bb"]) == 0
    assert main([*base, "--model", str(a), "--quant", "Q4_K_M"]) == 0  # replaces, no duplicate
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert [(r["model"], r["quant"]) for r in doc["results"]] == [("bb", "Q8_0"), ("a", "Q4_K_M")]
    assert doc["runtime"]["params"]["threads"] == 2
    assert sum(n.startswith("cv[") for n in doc["recommendations"]["notes"]) == 2
    assert [p.name for p in tmp_path.iterdir() if p.suffix == ".tmp"] == []

    capsys.readouterr()
    assert main(["validate", "--out", str(out)]) == 0
    assert main(["show", "--out", str(out)]) == 0
    assert "parallel agents" in capsys.readouterr().out
    assert main(["recommend", "--out", str(out), "--headroom-gib", "1"]) == 0
    doc2 = json.loads(out.read_text(encoding="utf-8"))
    assert sum(n.startswith("cv[") for n in doc2["recommendations"]["notes"]) == 2


def test_validate_rejects_bad_file(tmp_path: Path) -> None:
    bad = tmp_path / "c.json"
    bad.write_text(json.dumps({"schemaVersion": "2.0.0"}), encoding="utf-8")
    assert main(["validate", "--out", str(bad)]) == 1
    assert main(["validate", "--out", str(tmp_path / "missing.json")]) == 1


def test_run_missing_model_file(tmp_path: Path) -> None:
    code = main(["run", "--model", str(tmp_path / "no.gguf"), "--quant", "Q4", "--out", "x"])
    assert code == 2


def test_run_skipped_writes_valid_file_and_exit_1(tmp_path: Path) -> None:
    out = tmp_path / "c.json"
    model = _model(tmp_path, "huge.gguf", 10)
    # Real runner with an absurd context so the RAM pre-check skips without running anything.
    code = main(
        ["run", "--model", str(model), "--quant", "Q4", "--out", str(out), "--ctx", str(10**9)]
    )
    assert code == 1
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["results"][0]["status"] == "skipped"


def test_fetch_command(tmp_path: Path) -> None:
    src = tmp_path / "s.bin"
    src.write_bytes(b"abc")
    dest = tmp_path / "d" / "m.gguf"
    args = ["fetch", "--url", src.as_uri(), "--dest", str(dest)]
    assert main([*args, "--sha256", hashlib.sha256(b"abc").hexdigest()]) == 0
    assert main([*args, "--sha256", "0" * 64]) == 1
