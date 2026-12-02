"""Build, validate and atomically write capacity.json."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

from llm_bench import __version__
from llm_bench.runner import ModelInfo, RunOutcome

SCHEMA_VERSION = "1.0.0"
DEFAULT_PATH = Path.home() / ".llm-bench" / "capacity.json"
_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "schema" / "capacity.schema.json"


class ValidationError(ValueError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def load_schema() -> dict[str, Any]:
    return json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def validate(doc: Any) -> list[str]:
    """Return human-readable schema errors (empty when valid)."""
    validator = Draft202012Validator(load_schema(), format_checker=FormatChecker())
    return [
        f"{'/'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message}"
        for e in sorted(validator.iter_errors(doc), key=lambda e: list(e.absolute_path))
    ]


def read_capacity(path: Path) -> dict[str, Any]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    errors = validate(doc)
    if errors:
        raise ValidationError(errors)
    return doc  # type: ignore[no-any-return]


def write_capacity(path: Path, doc: dict[str, Any]) -> None:
    """Validate, then write via a temp file in the same directory and rename."""
    errors = validate(doc)
    if errors:
        raise ValidationError(errors)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(doc, f, indent=2)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def result_entry(model: ModelInfo, outcome: RunOutcome) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "model": model.name,
        "quant": model.quant,
        "fileSizeBytes": model.file_size_bytes,
        "params": max(outcome.params_count, 1),
        "status": outcome.status,
    }
    if outcome.error:
        entry["error"] = outcome.error
    elif outcome.status in ("error", "oom"):
        entry["error"] = outcome.status
    if outcome.metrics is not None and outcome.status == "ok":
        entry["metrics"] = outcome.metrics
    return entry


def upsert_result(results: list[dict[str, Any]], entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Replace the entry with the same model+quant, else append."""
    out = [r for r in results if (r["model"], r["quant"]) != (entry["model"], entry["quant"])]
    out.append(entry)
    return out


def build_document(
    machine: dict[str, Any],
    runtime: dict[str, Any],
    results: list[dict[str, Any]],
    recommendations: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schemaVersion": SCHEMA_VERSION,
        "generatedAt": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tool": {"name": "llm-bench", "version": __version__},
        "machine": machine,
        "runtime": runtime,
        "results": results,
        "recommendations": recommendations,
    }
