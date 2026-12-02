from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

from llm_bench.recommend import (
    GIB,
    MIB,
    RecommendConfig,
    compute_recommendations,
    recommend_models,
    sample_agent_rss,
)

MACHINE: dict[str, Any] = {
    "id": "0" * 16,
    "os": "x",
    "cpu": {"model": "c", "physicalCores": 6, "logicalCores": 12},
    "memory": {"totalBytes": 32 * GIB, "availableBytes": 16 * GIB},
    "gpu": [],
}


def _res(model: str, quant: str, size_gib: float, tps: float, rss_gib: float) -> dict[str, Any]:
    return {
        "model": model,
        "quant": quant,
        "fileSizeBytes": int(size_gib * GIB),
        "params": 1,
        "status": "ok",
        "metrics": {
            "promptTokensPerSec": 100.0,
            "genTokensPerSec": tps,
            "ttftMs": 1.0,
            "peakRssBytes": int(rss_gib * GIB),
            "loadTimeMs": 1.0,
            "latencyMs": {"p50": 1.0, "p95": 2.0},
        },
    }


def test_parallel_agents_default_when_no_processes() -> None:
    cfg = RecommendConfig(headroom_bytes=4 * GIB, default_agent_rss_bytes=1 * GIB)
    pa = compute_recommendations(MACHINE, [], cfg, sampled_rss=[])["parallelAgents"]
    assert pa["agentRssBytes"] == GIB and pa["availableRamBytes"] == 16 * GIB
    assert pa["max"] == 12 and pa["safe"] == 6  # RAM allows 12; safe capped by 6 physical cores
    assert "default" in pa["basis"]


def test_parallel_agents_uses_sampled_median_and_limits_by_ram() -> None:
    cfg = RecommendConfig(headroom_bytes=4 * GIB)
    pa = compute_recommendations(MACHINE, [], cfg, sampled_rss=[2 * GIB, 4 * GIB, 3 * GIB])[
        "parallelAgents"
    ]
    assert pa["agentRssBytes"] == 3 * GIB
    assert pa["max"] == 4 and pa["safe"] == 2
    assert "sampled" in pa["basis"]


def test_parallel_agents_never_negative_when_headroom_exceeds_ram() -> None:
    cfg = RecommendConfig(headroom_bytes=64 * GIB)
    pa = compute_recommendations(MACHINE, [], cfg, sampled_rss=[])["parallelAgents"]
    assert pa["safe"] == 0 and pa["max"] == 0


def test_sampling_filters_by_name_only() -> None:
    def proc(name: str, rss: int) -> SimpleNamespace:
        return SimpleNamespace(info={"name": name, "memory_info": SimpleNamespace(rss=rss)})

    procs = [proc("claude.exe", 5), proc("Node.exe", 7), proc("chrome.exe", 99), proc("x", 1)]
    assert sorted(sample_agent_rss(lambda _attrs: procs)) == [5, 7]


def test_model_choice_prefers_largest_fast_enough_quant() -> None:
    results = [
        _res("m", "Q8_0", 8, 12.0, 9),
        _res("m", "Q4_K_M", 4, 25.0, 5),
        _res("m", "Q2_K", 2, 40.0, 3),
        _res("big", "Q4_K_M", 40, 2.0, 41),  # too slow and does not fit
    ]
    recs = recommend_models(MACHINE, results)
    assert [(r["model"], r["quant"]) for r in recs] == [("m", "Q8_0")]
    assert "largest quant" in recs[0]["reason"] and "RAM" in recs[0]["reason"]


def test_model_choice_falls_back_to_fastest_and_vram() -> None:
    slow = [_res("m", "Q8_0", 8, 6.0, 9), _res("m", "Q4_K_M", 4, 8.0, 5)]
    assert recommend_models(MACHINE, slow)[0]["quant"] == "Q4_K_M"
    gpu_machine = copy.deepcopy(MACHINE)
    gpu_machine["gpu"] = [{"name": "g", "vramFreeBytes": 8 * GIB}]
    huge_rss = [_res("m", "Q4_K_M", 4, 30.0, 40)]
    assert "VRAM" in recommend_models(gpu_machine, huge_rss)[0]["reason"]
    assert recommend_models(MACHINE, huge_rss) == []


def test_notes_include_no_gpu_and_failures() -> None:
    failed = {**_res("m", "Q4", 1, 1, 1), "status": "oom", "error": "no mem"}
    failed.pop("metrics")
    notes = compute_recommendations(MACHINE, [failed], sampled_rss=[])["notes"]
    assert any("No GPU" in n for n in notes) and any("oom (no mem)" in n for n in notes)
    assert MIB == 1024 * 1024
