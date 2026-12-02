# llm-bench usage

## Install

```
python -m venv .venv
.venv\Scripts\pip install -e .[dev]     # Windows
pytest && ruff check . && black --check .
```

Requires Python 3.12+. Runtime deps: `psutil`, `jsonschema`. The schema is read from
`schema/capacity.schema.json` in the repo checkout (use an editable install).

## Commands

| Command | Purpose |
|---|---|
| `llm-bench probe` | Print the `machine` block (CPU, RAM, optional GPU, hashed machine id). No GPU/driver gives `gpu: []`, exit 0. |
| `llm-bench run --model M.gguf --quant Q4_K_M` | Benchmark one model, merge into capacity.json (same model+quant is replaced), recompute recommendations. |
| `llm-bench show` | Human summary of capacity.json. |
| `llm-bench validate` | Validate against the schema (exit 1 if invalid, including foreign major version). |
| `llm-bench recommend` | Recompute `recommendations` from the existing results and the current machine state. |
| `llm-bench fetch --url U --sha256 H --dest P` | Explicit model download, verified by sha256 (https or file URLs only). Nothing is fetched implicitly. |

Common flags: `--out` (default `~/.llm-bench/capacity.json`), `--runs` (5), `--warmup` (1),
`--threads`, `--ctx` (4096), `--n-predict` (128), `--n-gpu-layers` (0), `--llama-bench PATH`,
`--name`, `--params`. Recommendation flags: `--headroom-gib` (default max(2 GiB, 15% RAM)),
`--default-agent-rss-mib` (512, used only when no agent process is running).
`--runner fake` produces deterministic fake numbers without any model run (for dry runs).

`run` exits 0 on `ok`, 1 for `error`/`oom`/`skipped` (the file is still written with that status).
It is skipped, without running the binary, when estimated need (model x 1.15 + KV cache for `--ctx`)
exceeds available RAM and no GPU layers are requested.

## Running a real benchmark yourself

llm-bench never downloads binaries or models on its own.

1. Get a prebuilt llama.cpp release for your platform and unpack it; note the path of `llama-bench`.
2. Download a GGUF model, either manually or with the verified fetch:
   `llm-bench fetch --url https://.../model-Q4_K_M.gguf --sha256 <hash> --dest models\model-Q4_K_M.gguf`
   (`models/` is git-ignored).
3. Run: `llm-bench run --model models\model-Q4_K_M.gguf --quant Q4_K_M --llama-bench C:\path\llama-bench.exe`
4. Repeat for other quantizations, then `llm-bench show`.

Close heavy applications first; available RAM at run time feeds the recommendations.

## How measurements are taken

- One `llama-bench -r 1 -o json` process per repetition: `warmup` unmeasured runs, then `runs` measured.
- `promptTokensPerSec`, `genTokensPerSec`, `ttftMs`: medians. `latencyMs.p50/p95`: percentiles of
  per-run latency = TTFT + generation time. TTFT is derived from prompt speed (`n_prompt / pp t/s`).
- `peakRssBytes`: peak resident memory of the llama-bench process tree, sampled with psutil every 50 ms.
- `loadTimeMs`: estimate = wall time of the first process minus its measured compute time.
- Run-to-run coefficient of variation (CV) is written to `recommendations.notes` as
  `cv[model/quant]: ...` (the schema has no dedicated field; see "Open points").

## Recommendations

- `parallelAgents`: `ramMax = (availableRamBytes - headroom) / agentRssBytes`;
  `max = min(ramMax, logicalCores)`; `safe = min(70% of ramMax, physicalCores, max)`.
  `agentRssBytes` is the median RSS of running `claude`/`node`/`playwright` processes (matched by
  process name only, command lines are never read); with none running, the configured default is used and
  `basis` says so.
- `models`: per model, among results that fit (VRAM free >= 1.2 x file size, or peak RSS <= 85% of
  available RAM) and run at >= 5 tokens/s: the largest quant with >= 10 tokens/s, else the fastest.

## Compatibility rules

See `docs/schema.md`: MINOR only adds optional fields; MAJOR renames/removes/adds required fields;
readers ignore unknown fields and reject an unsupported major. Changing the shape needs user approval
(it is a contract with agentdeck and workspaces-mcp).

## Open points

- Schema v1 has no CV field; adding optional `metrics.cv` would be a 1.1.0 change.
- `params` is unknown for skipped/failed runs unless `--params` is given (defaults to 1).
- Only NVIDIA GPUs are probed (via `nvidia-smi`).
