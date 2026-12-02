# capacity.json schema v1

Contract between `llm-bench` (writer) and `agentdeck` / `workspaces-mcp` (readers).
Definition: `schema/capacity.schema.json` (JSON Schema 2020-12; no `$id` until a real repo URL exists). Examples: `examples/`.

Default location: `~/.llm-bench/capacity.json` (proposed; overridable by CLI flag).

## Units

- Sizes: bytes (integer). No KB/MB/GB in data.
- Durations: milliseconds (`*Ms`).
- Throughput: tokens per second (`*TokensPerSec`).
- Timestamps: RFC 3339 UTC.

## Fields

| Path | Type | Req | Meaning |
|---|---|---|---|
| `schemaVersion` | string | yes | Semver, e.g. `1.0.0`. This schema accepts major 1 only. |
| `generatedAt` | string | yes | When the report was produced (UTC). |
| `tool.name`, `tool.version` | string | yes | Producer, e.g. `llm-bench` / `0.1.0`. |
| `machine.id` | string | yes | First 16 hex chars of sha256 of the machine GUID (Windows MachineGuid). Never the hostname. |
| `machine.os` | string | yes | OS name and version. |
| `machine.cpu.model` | string | yes | CPU brand string. |
| `machine.cpu.physicalCores`, `logicalCores` | int | yes | Core counts. |
| `machine.cpu.maxMhz` | number | no | Max clock, MHz. |
| `machine.cpu.flags` | string[] | no | Relevant ISA flags (avx2, avx512f...). |
| `machine.memory.totalBytes` | int | yes | Installed RAM. |
| `machine.memory.availableBytes` | int | yes | RAM available at measurement time. |
| `machine.gpu[]` | array | yes | Empty array if no GPU/driver. |
| `machine.gpu[].name` | string | yes | GPU name. |
| `machine.gpu[].vramTotalBytes`, `vramFreeBytes` | int | no | VRAM. |
| `machine.gpu[].driver` | string | no | Driver version. |
| `runtime.name`, `version`, `backend` | string | yes | e.g. `llama.cpp`, `b4000`, `cuda`/`cpu`. |
| `runtime.params` | object | no | Run parameters: `threads` (int >=1), `nCtx` (context tokens, int >=1), `nGpuLayers` (int >=0); unknown keys allowed. |
| `results[]` | array | yes | One entry per model x quant. |
| `results[].model`, `quant` | string | yes | Model name and quantization (e.g. `Q4_K_M`). |
| `results[].fileSizeBytes` | int | yes | Model file size. |
| `results[].params` | int | yes | Parameter count (absolute). |
| `results[].status` | enum | yes | `ok`, `error`, `skipped`, `oom`. |
| `results[].error` | string | if `error`/`oom` | Message. |
| `results[].metrics` | object | if `ok` | See below. |
| `metrics.promptTokensPerSec` | number | yes | Prompt processing speed. |
| `metrics.genTokensPerSec` | number | yes | Generation speed. |
| `metrics.ttftMs` | number | yes | Time to first token. |
| `metrics.peakRssBytes` | int | yes | Peak resident memory of the run. |
| `metrics.loadTimeMs` | number | yes | Model load time. |
| `metrics.latencyMs.p50`, `p95` | number | yes | Per-request latency percentiles. |
| `recommendations.parallelAgents.safe` | int | yes | Conservative concurrent agent processes. |
| `recommendations.parallelAgents.max` | int | yes | Upper bound before swap/OOM risk. |
| `recommendations.parallelAgents.availableRamBytes` | int | yes | RAM available when computed (bytes). Required: v1 is not yet released, so structured inputs are part of the contract. |
| `recommendations.parallelAgents.agentRssBytes` | int | yes | Sampled RSS of one agent process (bytes), the per-agent cost used. |
| `recommendations.parallelAgents.basis` | string | yes | Human-readable description of how safe/max were computed (informational only; readers use the numeric fields). |
| `recommendations.models[]` | array | yes | `{model, quant, reason}` suggested models. |
| `recommendations.notes[]` | string[] | yes | Free-form remarks. |

Compact/clear thresholds are intentionally NOT in this schema (agentdeck's concern).

## Compatibility (semver)

- PATCH: docs/clarifications only, no shape change.
- MINOR: only adds optional fields.
- MAJOR: renames/removes fields, adds required fields, changes types/semantics.
- Readers MUST ignore unknown fields and MUST reject an unsupported major version.
- The v1 schema allows additional properties and pins `schemaVersion` to `1.x.y`.
