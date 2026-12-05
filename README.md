# llm-bench

[Tiếng Việt](README.vi.md) · MIT licensed · version 0.1.x (early)

A CLI that probes your hardware (CPU, RAM, optional GPU) and benchmarks local LLM inference at several quantisation levels (tokens per second, time to first token, peak RAM) using [llama.cpp](https://github.com/ggml-org/llama.cpp). The result is written to `capacity.json` with a `schemaVersion`, together with computed recommendations: how many agents can safely run in parallel on this machine, and which model and quantisation to use.

`capacity.json` is a contract with two other tools, which only read it: [agentdeck](https://github.com/havv-workspaces/agentdeck) (display) and [workspaces-mcp](https://github.com/havv-workspaces/workspaces-mcp) (`get_capacity`). llm-bench is the only writer and the single place that defines the schema (`schema/capacity.schema.json`).

## Status

- Done: hardware probe, a llama.cpp runner (wraps the `llama-bench` binary), the CLI, schema v1, recommendation logic, and a checksum-verified model download. The test suite needs neither network nor a model.
- Run for real on one Windows machine: `llm-bench probe` only (it detected the CPU, RAM, an NVIDIA GPU and a machine id). Only NVIDIA GPUs are probed (via `nvidia-smi`).
- **Not yet verified:** no real model benchmark has been run. The JSON field names of `llama-bench` output (`n_prompt`, `n_gen`, `avg_ts`, `model_n_params`) are only checked against a mock; one real run is needed to confirm them, and the measured numbers are unvalidated until then. The recommendation thresholds (70% for `safe`, 85% RAM, 1.2x VRAM, 5 and 10 tokens/s) are uncalibrated defaults.
- llm-bench never downloads a binary or a model on its own; every download is an explicit call (`llm-bench fetch`).

## Install

Requires Python 3.12+ (runtime dependencies: `psutil`, `jsonschema`). To benchmark a real model you also need a [llama.cpp](https://github.com/ggml-org/llama.cpp) build that provides the `llama-bench` binary, and a GGUF model file; llm-bench installs neither.

| OS | Command |
|---|---|
| Windows (PowerShell) | `python -m venv .venv; .venv\Scripts\pip install -e ".[dev]"` |
| macOS / Linux | `python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"` |

Install it editable (`-e`) because the schema is read from the repo's `schema/` folder. Check with `pytest && ruff check . && black --check .`. The commands below run as `.venv\Scripts\llm-bench` (Windows) or `.venv/bin/llm-bench` (macOS/Linux), or activate the venv first.

## Commands

| Command | Does |
|---|---|
| `llm-bench probe` | print the `machine` block (CPU, RAM, GPU if any, hashed machine id). No GPU or driver gives `gpu: []`, exit code 0. |
| `llm-bench run --model M.gguf --quant Q4_K_M` | benchmark one model, merge it into `capacity.json` (same model + quant is replaced), recompute the recommendations. |
| `llm-bench show` | human-readable summary. |
| `llm-bench validate` | check against the schema (exit code 1 if invalid, including an unknown major version). |
| `llm-bench recommend` | recompute the recommendations from existing results and the current machine state. |
| `llm-bench fetch --url U --sha256 H --dest P` | explicit model download with a sha256 check (https or file URLs only). |

Common flags: `--out` (default `~/.llm-bench/capacity.json`), `--runs`, `--warmup`, `--threads`, `--ctx`, `--n-predict`, `--n-gpu-layers`, `--llama-bench <path>`, `--name`, `--params`. Recommendation flags: `--headroom-gib`, `--default-agent-rss-mib`. `--runner fake` gives deterministic fake numbers without running a model (to try the flow).

`run` exits 0 on status `ok` and 1 on `error`, `oom` or `skipped` (the result is still written). `skipped` means the estimated memory need exceeds available RAM and no GPU layers were requested; the binary is not started.

A step-by-step guide to a real benchmark (download a prebuilt llama.cpp, download a GGUF model, run several quantisations): [docs/usage.md](docs/usage.md).

## Recommendations (`recommendations`)

- `parallelAgents`: how many agents can run in parallel safely (`safe`) and at most (`max`), computed from available RAM minus a reserve for the OS (default: the larger of 2 GiB and 15% of RAM), divided by the RAM of one agent process, and capped by the CPU core count. That per-process figure is measured from running `claude`/`node`/`playwright` processes (by process name only, command lines are never read); if there are none a configurable default is used and `basis` says so.
- `models`: for each model, the largest quantisation that fits RAM/VRAM and reaches at least 10 tokens/s generation; if none does, the fastest one that reaches 5 tokens/s. The formulas are in [docs/usage.md](docs/usage.md).
- There are no compact/clear thresholds here: those belong to agentdeck and the session-handoff plugin.

## Layout

```
src/llm_bench/   probe.py (hardware), runner.py (Runner + FakeRunner, statistics), llama_cpp.py (llama-bench wrapper),
                 capacity.py (atomic write + validation), recommend.py, fetch.py, cli.py
schema/capacity.schema.json   data contract (semver schemaVersion)
docs/            usage.md (how to run, how it measures), schema.md (every field, units, compatibility)
tests/
```

## Compatibility rules

A MINOR change only adds optional fields; a MAJOR change renames, removes or adds required fields. Readers must ignore unknown fields and reject an unsupported major version. Changing the shape affects agentdeck and workspaces-mcp, so it needs the repository owner's approval. Details: [docs/schema.md](docs/schema.md).

## Privacy

`capacity.json` contains no hostname or user name: the machine id is the first 16 hex characters of a sha256 of the machine GUID; the model name comes from the file name (or `--name`) and the model path is never recorded.

## Releases

`.github/workflows/version-bump.yml` bumps the patch version on `dev` once per release cycle (`pyproject.toml` and `__version__` together); `.github/workflows/release.yml` publishes a GitHub Release once a day when the version on `main` has no tag yet.

## License

[MIT](LICENSE) © 2026 Vu Van Ha
