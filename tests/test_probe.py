from __future__ import annotations

import json
import platform
import re
import subprocess
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from llm_bench import probe

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = json.loads((ROOT / "schema" / "capacity.schema.json").read_text(encoding="utf-8"))
MACHINE_SCHEMA = {
    "$schema": SCHEMA["$schema"],
    **SCHEMA["properties"]["machine"],
}


def test_machine_id_is_16_hex_of_sha256() -> None:
    assert re.fullmatch(r"[0-9a-f]{16}", probe.machine_id("abc"))
    assert probe.machine_id("abc") == "ba7816bf8f01cfea"


def test_probe_machine_matches_schema_and_hides_identity() -> None:
    machine = probe.probe_machine()
    assert not list(Draft202012Validator(MACHINE_SCHEMA).iter_errors(machine))
    blob = json.dumps(machine)
    node = platform.node().lower()
    if len(node) >= 4:
        assert node not in blob.lower()
    assert machine["cpu"]["logicalCores"] >= machine["cpu"]["physicalCores"] >= 1


def test_parse_nvidia_smi() -> None:
    gpus = probe.parse_nvidia_smi("NVIDIA GeForce RTX 3060, 12288, 11264, 552.44\n")
    assert gpus == [
        {
            "name": "NVIDIA GeForce RTX 3060",
            "vramTotalBytes": 12288 * 1024 * 1024,
            "vramFreeBytes": 11264 * 1024 * 1024,
            "driver": "552.44",
        }
    ]


def test_missing_nvidia_smi_gives_empty_gpu() -> None:
    def boom(*_a: Any, **_k: Any) -> Any:
        raise FileNotFoundError("nvidia-smi")

    assert probe.probe_gpus(run=boom) == []


def test_failing_nvidia_smi_gives_empty_gpu() -> None:
    def fail(*_a: Any, **_k: Any) -> Any:
        return subprocess.CompletedProcess([], 9, stdout="garbage", stderr="")

    assert probe.probe_gpus(run=fail) == []


def test_garbage_nvidia_smi_output_ignored() -> None:
    assert probe.parse_nvidia_smi("no devices\n\n") == []
