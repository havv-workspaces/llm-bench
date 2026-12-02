"""Command line interface: probe | run | show | validate | recommend | fetch."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from llm_bench import __version__, capacity, probe
from llm_bench.fetch import FetchError, fetch
from llm_bench.llama_cpp import LlamaCppRunner
from llm_bench.recommend import GIB, MIB, RecommendConfig, compute_recommendations
from llm_bench.runner import FakeRunner, ModelInfo, Runner, RunParams

CV_PREFIX = "cv["


def _cv_note(model: ModelInfo, cv: dict[str, float], runs: int) -> str:
    parts = ", ".join(f"{k}={v * 100:.1f}%" for k, v in sorted(cv.items()))
    return f"{CV_PREFIX}{model.name}/{model.quant}]: {parts} over {runs} runs"


def _config(args: argparse.Namespace) -> RecommendConfig:
    headroom = None if args.headroom_gib is None else int(args.headroom_gib * GIB)
    return RecommendConfig(
        headroom_bytes=headroom, default_agent_rss_bytes=int(args.default_agent_rss_mib * MIB)
    )


def _add_rec_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--headroom-gib", type=float, default=None, help="RAM reserved for the OS")
    p.add_argument("--default-agent-rss-mib", type=float, default=512, help="used if no agents run")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llm-bench")
    p.add_argument("-V", "--version", action="version", version=f"llm-bench {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    out_kw: dict[str, Any] = {"type": Path, "default": capacity.DEFAULT_PATH}

    sub.add_parser("probe", help="print the machine block as JSON")

    r = sub.add_parser("run", help="benchmark one model and update capacity.json")
    r.add_argument("--model", type=Path, required=True, help="path to a .gguf file")
    r.add_argument("--quant", required=True, help="quantization label, e.g. Q4_K_M")
    r.add_argument("--name", help="model name (default: file stem)")
    r.add_argument("--params", type=int, default=1, help="parameter count if runner cannot tell")
    r.add_argument("--out", **out_kw)
    r.add_argument("--runs", type=int, default=5)
    r.add_argument("--warmup", type=int, default=1)
    r.add_argument("--threads", type=int)
    r.add_argument("--ctx", type=int, default=4096)
    r.add_argument("--n-predict", type=int, default=128)
    r.add_argument("--n-gpu-layers", type=int, default=0)
    r.add_argument("--llama-bench", default="llama-bench", help="path to llama-bench binary")
    r.add_argument("--runner", choices=["llama.cpp", "fake"], default="llama.cpp")
    _add_rec_flags(r)

    s = sub.add_parser("show", help="summarize capacity.json")
    s.add_argument("--out", **out_kw)

    v = sub.add_parser("validate", help="validate a capacity.json against the schema")
    v.add_argument("--out", **out_kw)

    rc = sub.add_parser("recommend", help="recompute recommendations of an existing file")
    rc.add_argument("--out", **out_kw)
    _add_rec_flags(rc)

    f = sub.add_parser("fetch", help="download a model and verify its sha256")
    f.add_argument("--url", required=True)
    f.add_argument("--sha256", required=True)
    f.add_argument("--dest", type=Path, required=True)
    return p


def _cmd_probe(_: argparse.Namespace) -> int:
    print(json.dumps(probe.probe_machine(), indent=2))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    if not args.model.is_file():
        print(f"error: model file not found: {args.model}", file=sys.stderr)
        return 2
    runner: Runner = FakeRunner() if args.runner == "fake" else LlamaCppRunner(args.llama_bench)
    model = ModelInfo(
        args.model, args.name or args.model.stem, args.quant, args.model.stat().st_size
    )
    params = RunParams(
        threads=args.threads,
        n_ctx=args.ctx,
        n_predict=args.n_predict,
        runs=args.runs,
        warmup=args.warmup,
        n_gpu_layers=args.n_gpu_layers,
    )
    outcome = runner.run(model, params)
    if outcome.status in ("skipped", "error", "oom") and outcome.params_count == 1:
        outcome.params_count = args.params
    machine = probe.probe_machine()
    results: list[dict[str, Any]] = []
    prev_notes: list[str] = []
    if args.out.exists():
        try:
            prev = capacity.read_capacity(args.out)
            results = prev["results"]
            prev_notes = prev["recommendations"]["notes"]
        except (capacity.ValidationError, json.JSONDecodeError, OSError) as exc:
            print(f"warning: ignoring unreadable existing file ({exc})", file=sys.stderr)
    results = capacity.upsert_result(results, capacity.result_entry(model, outcome))
    tag = f"{CV_PREFIX}{model.name}/{model.quant}]"
    notes = [n for n in prev_notes if n.startswith(CV_PREFIX) and not n.startswith(tag)]
    if outcome.cv:
        notes.append(_cv_note(model, outcome.cv, params.runs))
    runtime: dict[str, Any] = {
        "name": runner.name,
        "version": outcome.runtime_version or runner.version,
        "backend": outcome.backend or runner.backend,
        "params": {"nCtx": params.n_ctx, "nGpuLayers": params.n_gpu_layers},
    }
    if params.threads:
        runtime["params"]["threads"] = params.threads
    recs = compute_recommendations(machine, results, _config(args), notes=notes)
    doc = capacity.build_document(machine, runtime, results, recs)
    capacity.write_capacity(args.out, doc)
    print(
        f"{model.name} {model.quant}: {outcome.status}"
        + (f" ({outcome.error})" if outcome.error else "")
    )
    print(f"wrote {args.out}")
    return 0 if outcome.status == "ok" else 1


def _load(path: Path) -> dict[str, Any] | None:
    try:
        return capacity.read_capacity(path)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: cannot read {path}: {exc}", file=sys.stderr)
    except capacity.ValidationError as exc:
        print(f"error: {path} is invalid:", file=sys.stderr)
        for e in exc.errors:
            print(f"  {e}", file=sys.stderr)
    return None


def _cmd_show(args: argparse.Namespace) -> int:
    doc = _load(args.out)
    if doc is None:
        return 1
    m, pa = doc["machine"], doc["recommendations"]["parallelAgents"]
    print(
        f"machine {m['id']} | {m['cpu']['model']} | RAM {m['memory']['totalBytes'] / GIB:.1f} GiB"
    )
    print(f"GPU: {', '.join(g['name'] for g in m['gpu']) or 'none'}")
    print(
        f"runtime: {doc['runtime']['name']} {doc['runtime']['version']} ({doc['runtime']['backend']})"
    )
    for r in doc["results"]:
        mt = r.get("metrics")
        speed = f"{mt['genTokensPerSec']:.1f} tok/s" if mt else r.get("error", "")
        print(f"  {r['model']} {r['quant']}: {r['status']} {speed}")
    print(f"parallel agents: safe={pa['safe']} max={pa['max']}")
    for rec in doc["recommendations"]["models"]:
        print(f"  recommend {rec['model']} {rec['quant']}: {rec['reason']}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    if _load(args.out) is None:
        return 1
    print(f"{args.out}: valid")
    return 0


def _cmd_recommend(args: argparse.Namespace) -> int:
    doc = _load(args.out)
    if doc is None:
        return 1
    notes = [n for n in doc["recommendations"]["notes"] if n.startswith(CV_PREFIX)]
    machine = probe.probe_machine()
    recs = compute_recommendations(machine, doc["results"], _config(args), notes=notes)
    new = capacity.build_document(machine, doc["runtime"], doc["results"], recs)
    capacity.write_capacity(args.out, new)
    print(f"updated recommendations in {args.out}")
    return 0


def _cmd_fetch(args: argparse.Namespace) -> int:
    try:
        digest = fetch(args.url, args.sha256, args.dest)
    except (FetchError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"saved {args.dest} (sha256 {digest})")
    return 0


_COMMANDS = {
    "probe": _cmd_probe,
    "run": _cmd_run,
    "show": _cmd_show,
    "validate": _cmd_validate,
    "recommend": _cmd_recommend,
    "fetch": _cmd_fetch,
}


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    return _COMMANDS[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
