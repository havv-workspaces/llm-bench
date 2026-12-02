"""Compute the `recommendations` block from machine facts and measured results."""

from __future__ import annotations

import statistics
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import psutil

GIB = 1024**3
MIB = 1024**2
AGENT_PROCESS_NAMES = ("claude", "node", "playwright")
DEFAULT_AGENT_RSS_BYTES = 512 * MIB
MIN_GEN_TPS = 5.0  # below this a model is not usable interactively
GOOD_GEN_TPS = 10.0  # preferred floor when choosing the largest quant
SAFE_RAM_FRACTION = 0.70  # safe = 70% of what RAM alone would allow
MODEL_RAM_FRACTION = 0.85  # model peak RSS must fit in this share of available RAM
VRAM_OVERHEAD = 1.2


@dataclass(frozen=True)
class RecommendConfig:
    headroom_bytes: int | None = None  # None -> max(2 GiB, 15% of total RAM)
    default_agent_rss_bytes: int = DEFAULT_AGENT_RSS_BYTES


def _norm(name: str) -> str:
    name = name.lower()
    return name.removesuffix(".exe")


def sample_agent_rss(
    process_iter: Callable[..., Iterable[Any]] = psutil.process_iter,
) -> list[int]:
    """RSS of running claude/node/playwright processes. Filters by process name only;
    command lines are never requested."""
    sizes: list[int] = []
    for proc in process_iter(["name", "memory_info"]):
        try:
            info = proc.info
            name = _norm(info.get("name") or "")
            mem = info.get("memory_info")
            if mem and (name in AGENT_PROCESS_NAMES or name.startswith("playwright")):
                sizes.append(int(mem.rss))
        except (psutil.Error, AttributeError):
            continue
    return sizes


def parallel_agents(
    machine: dict[str, Any], sampled_rss: list[int], cfg: RecommendConfig
) -> dict[str, Any]:
    avail = int(machine["memory"]["availableBytes"])
    total = int(machine["memory"]["totalBytes"])
    headroom = (
        cfg.headroom_bytes if cfg.headroom_bytes is not None else max(2 * GIB, total * 15 // 100)
    )
    if sampled_rss:
        rss = int(statistics.median(sampled_rss))
        rss_note = f"median of {len(sampled_rss)} sampled claude/node/playwright processes"
    else:
        rss = cfg.default_agent_rss_bytes
        rss_note = "no agent processes found, using configured default"
    rss = max(rss, 1)
    cpu = machine["cpu"]
    ram_max = max(0, avail - headroom) // rss
    max_agents = min(ram_max, cpu["logicalCores"])
    safe = min(int(ram_max * SAFE_RAM_FRACTION), cpu["physicalCores"], max_agents)
    basis = (
        f"{avail / GIB:.1f} GiB available RAM minus {headroom / GIB:.1f} GiB OS headroom; "
        f"per-agent RSS {rss / MIB:.0f} MiB ({rss_note}); RAM allows {ram_max}; "
        f"max capped by {cpu['logicalCores']} logical cores, safe = 70% of RAM limit capped by "
        f"{cpu['physicalCores']} physical cores"
    )
    return {
        "safe": safe,
        "max": max_agents,
        "availableRamBytes": avail,
        "agentRssBytes": rss,
        "basis": basis,
    }


def _fits(machine: dict[str, Any], r: dict[str, Any]) -> str | None:
    """Return 'VRAM' or 'RAM' if the result fits, else None."""
    for gpu in machine["gpu"]:
        free = gpu.get("vramFreeBytes")
        if free and r["fileSizeBytes"] * VRAM_OVERHEAD <= free:
            return "VRAM"
    if r["metrics"]["peakRssBytes"] <= machine["memory"]["availableBytes"] * MODEL_RAM_FRACTION:
        return "RAM"
    return None


def recommend_models(
    machine: dict[str, Any], results: list[dict[str, Any]]
) -> list[dict[str, str]]:
    """Per model pick the largest quant that fits and stays >= 10 tokens/s; otherwise the
    fastest fitting quant that is still >= 5 tokens/s."""
    by_model: dict[str, list[tuple[dict[str, Any], str]]] = {}
    for r in results:
        if r["status"] != "ok":
            continue
        where = _fits(machine, r)
        if where and r["metrics"]["genTokensPerSec"] >= MIN_GEN_TPS:
            by_model.setdefault(r["model"], []).append((r, where))
    picks: list[tuple[dict[str, Any], str, str]] = []
    for cands in by_model.values():
        good = [c for c in cands if c[0]["metrics"]["genTokensPerSec"] >= GOOD_GEN_TPS]
        if good:
            r, where = max(good, key=lambda c: c[0]["fileSizeBytes"])
            why = "largest quant"
        else:
            r, where = max(cands, key=lambda c: c[0]["metrics"]["genTokensPerSec"])
            why = "fastest quant"
        picks.append((r, where, why))
    picks.sort(key=lambda p: p[0]["metrics"]["genTokensPerSec"], reverse=True)
    return [
        {
            "model": r["model"],
            "quant": r["quant"],
            "reason": (
                f"{why} that fits in {where} at {r['metrics']['genTokensPerSec']:.1f} tokens/s "
                f"(peak RSS {r['metrics']['peakRssBytes'] / GIB:.1f} GiB)"
            ),
        }
        for r, where, why in picks
    ]


def compute_recommendations(
    machine: dict[str, Any],
    results: list[dict[str, Any]],
    cfg: RecommendConfig = RecommendConfig(),
    sampled_rss: list[int] | None = None,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    sampled = sample_agent_rss() if sampled_rss is None else sampled_rss
    out_notes = list(notes or [])
    if not machine["gpu"]:
        out_notes.append("No GPU detected; recommendations are CPU/RAM based")
    for r in results:
        if r["status"] != "ok":
            out_notes.append(f"{r['model']} {r['quant']}: {r['status']}" + _err(r))
    return {
        "parallelAgents": parallel_agents(machine, sampled, cfg),
        "models": recommend_models(machine, results),
        "notes": out_notes,
    }


def _err(r: dict[str, Any]) -> str:
    return f" ({r['error']})" if r.get("error") else ""
