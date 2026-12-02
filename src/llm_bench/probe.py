"""Hardware probe. Never records hostname, username or home paths."""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
import uuid
from collections.abc import Callable
from typing import Any

import psutil

_MIB = 1024 * 1024
_KNOWN_FLAGS = ("sse4_2", "avx", "avx2", "avx512f", "fma", "f16c", "avx_vnni")
# Windows IsProcessorFeaturePresent ids.
_WIN_FEATURES = {"avx": 39, "avx2": 40, "avx512f": 41}


def machine_id(guid: str) -> str:
    """First 16 hex chars of sha256 of the machine GUID."""
    return hashlib.sha256(guid.encode("utf-8")).hexdigest()[:16]


def read_machine_guid() -> str:
    """Windows MachineGuid; /etc/machine-id on Linux; MAC-derived fallback."""
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"SOFTWARE\Microsoft\Cryptography",
                0,
                winreg.KEY_READ | winreg.KEY_WOW64_64KEY,
            ) as key:
                return str(winreg.QueryValueEx(key, "MachineGuid")[0])
        except OSError:
            pass
    else:
        for path in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
            try:
                with open(path, encoding="ascii") as f:
                    value = f.read().strip()
                if value:
                    return value
            except OSError:
                continue
    return f"fallback-{uuid.getnode():012x}"


def _read_cpuinfo() -> dict[str, str]:
    info: dict[str, str] = {}
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
            for line in f:
                key, _, value = line.partition(":")
                info.setdefault(key.strip(), value.strip())
    except OSError:
        pass
    return info


def _cpu_model() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            ) as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    name = _read_cpuinfo().get("model name")
    return name or platform.processor() or platform.machine() or "unknown"


def _cpu_flags() -> list[str]:
    if sys.platform == "win32":
        import ctypes

        found = []
        for name, feature in _WIN_FEATURES.items():
            if ctypes.windll.kernel32.IsProcessorFeaturePresent(feature):  # type: ignore[attr-defined]
                found.append(name)
        return found
    raw = _read_cpuinfo().get("flags", "").split()
    return [f for f in _KNOWN_FLAGS if f in raw]


def probe_cpu() -> dict[str, Any]:
    logical = psutil.cpu_count(logical=True) or os.cpu_count() or 1
    physical = psutil.cpu_count(logical=False) or logical
    cpu: dict[str, Any] = {
        "model": _cpu_model(),
        "physicalCores": physical,
        "logicalCores": logical,
    }
    try:
        freq = psutil.cpu_freq()
        if freq and freq.max and freq.max > 0:
            cpu["maxMhz"] = float(freq.max)
    except (OSError, NotImplementedError):
        pass
    try:
        flags = _cpu_flags()
    except Exception:  # noqa: BLE001 - flags are best effort
        flags = []
    if flags:
        cpu["flags"] = flags
    return cpu


def probe_memory() -> dict[str, int]:
    vm = psutil.virtual_memory()
    return {"totalBytes": int(vm.total), "availableBytes": int(vm.available)}


def parse_nvidia_smi(output: str) -> list[dict[str, Any]]:
    """Parse `--query-gpu=name,memory.total,memory.free,driver_version` csv (nounits, MiB)."""
    gpus: list[dict[str, Any]] = []
    for line in output.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4 or not parts[0]:
            continue
        gpu: dict[str, Any] = {"name": parts[0]}
        try:
            gpu["vramTotalBytes"] = int(float(parts[1])) * _MIB
            gpu["vramFreeBytes"] = int(float(parts[2])) * _MIB
        except ValueError:
            pass
        if parts[3]:
            gpu["driver"] = parts[3]
        gpus.append(gpu)
    return gpus


def probe_gpus(run: Callable[..., Any] = subprocess.run) -> list[dict[str, Any]]:
    """Optional NVIDIA probe via nvidia-smi. Any failure yields an empty list."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = run(cmd, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return []
    if getattr(proc, "returncode", 1) != 0:
        return []
    return parse_nvidia_smi(proc.stdout or "")


def probe_os() -> str:
    """OS name and version only (no node name)."""
    return f"{platform.system()} {platform.release()} {platform.version()}".strip()


def probe_machine() -> dict[str, Any]:
    """Return the `machine` block of capacity.json."""
    return {
        "id": machine_id(read_machine_guid()),
        "os": probe_os(),
        "cpu": probe_cpu(),
        "memory": probe_memory(),
        "gpu": probe_gpus(),
    }
