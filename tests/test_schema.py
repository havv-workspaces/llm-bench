from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator, FormatChecker

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = json.loads((ROOT / "schema" / "capacity.schema.json").read_text(encoding="utf-8"))
VALID = sorted((ROOT / "examples").glob("valid-*.json"))
INVALID = sorted((ROOT / "examples" / "invalid").glob("*.json"))


def _errors(doc: dict[str, Any]) -> list[str]:
    validator = Draft202012Validator(SCHEMA, format_checker=FormatChecker())
    return [e.message for e in validator.iter_errors(doc)]


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _full() -> dict[str, Any]:
    return copy.deepcopy(_load(ROOT / "examples" / "valid-full.json"))


def test_schema_is_valid() -> None:
    Draft202012Validator.check_schema(SCHEMA)


def test_examples_present() -> None:
    assert len(VALID) >= 2
    assert len(INVALID) >= 5


@pytest.mark.parametrize("path", VALID, ids=lambda p: p.name)
def test_valid_examples(path: Path) -> None:
    assert _errors(_load(path)) == []


@pytest.mark.parametrize("path", INVALID, ids=lambda p: p.name)
def test_invalid_examples(path: Path) -> None:
    assert _errors(_load(path))


def test_no_gpu_example_has_empty_gpu() -> None:
    assert _load(ROOT / "examples" / "valid-no-gpu.json")["machine"]["gpu"] == []


# Compatibility rules: MINOR adds optional fields (readers ignore unknown), MAJOR is rejected.


def test_minor_bump_with_unknown_fields_is_accepted() -> None:
    doc = _full()
    doc["schemaVersion"] = "1.7.3"
    doc["futureTopLevel"] = {"x": 1}
    doc["machine"]["futureField"] = True
    doc["results"][0]["metrics"]["futureMetric"] = 1.5
    doc["recommendations"]["futureHint"] = "ok"
    assert _errors(doc) == []


@pytest.mark.parametrize("version", ["0.9.0", "2.0.0", "10.0.0", "1.0", "v1.0.0", "1.0.0-beta"])
def test_foreign_or_malformed_version_rejected(version: str) -> None:
    doc = _full()
    doc["schemaVersion"] = version
    assert _errors(doc)


@pytest.mark.parametrize(
    "field",
    ["schemaVersion", "tool", "machine", "runtime", "results", "recommendations"],
)
def test_required_top_level_fields(field: str) -> None:
    doc = _full()
    del doc[field]
    assert _errors(doc)


def test_no_compaction_thresholds_in_schema() -> None:
    props = SCHEMA["properties"]["recommendations"]["properties"]
    assert set(props) == {"parallelAgents", "models", "notes"}


def test_parallel_agents_requires_structured_fields() -> None:
    for field in ("availableRamBytes", "agentRssBytes"):
        doc = _full()
        del doc["recommendations"]["parallelAgents"][field]
        assert _errors(doc)


def test_runtime_params_optional_and_open() -> None:
    doc = _full()
    del doc["runtime"]["params"]
    assert _errors(doc) == []
    doc["runtime"]["params"] = {"threads": 2, "nCtx": 2048, "nGpuLayers": 0, "flashAttn": True}
    assert _errors(doc) == []
    doc["runtime"]["params"]["nCtx"] = 0
    assert _errors(doc)
