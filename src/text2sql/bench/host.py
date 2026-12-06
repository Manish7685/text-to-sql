"""The laptop the SQL-5 benchmark runs on: free-RAM and mains-power gates, peak memory and a
hardware/software record for ``meta.json`` (P1-R20: trade-offs on documented hardware).

``psutil`` is part of the optional ``sql5-cpu`` group, so it is imported lazily and every
function takes it as an argument for tests.
"""

from __future__ import annotations

import platform
import sys
from importlib import metadata
from typing import Any

GIB = 2**30
MIB = 2**20
PACKAGES = ("text2sql", "llama-cpp-python", "torch", "transformers", "peft", "psutil", "numpy")


class GateError(SystemExit):
    """A safety gate (free RAM, mains power) refused to start a memory-heavy step."""


def _psutil(ps: Any = None) -> Any:
    if ps is not None:
        return ps
    import psutil

    return psutil


def free_ram_gib(ps: Any = None) -> float:
    return round(float(_psutil(ps).virtual_memory().available) / GIB, 2)


def require_free_ram(min_gib: float, what: str, ps: Any = None) -> float:
    """Raise :class:`GateError` unless at least ``min_gib`` GiB of RAM is available now."""
    free = free_ram_gib(ps)
    if free < min_gib:
        raise GateError(
            f"{what}: {free:.2f} GiB RAM free, {min_gib:.1f} GiB required. Close other "
            "programs and try again (nothing was started)."
        )
    return free


def on_ac_power(ps: Any = None) -> bool | None:
    """True on mains power, False on battery, None if the machine reports no battery."""
    battery = _psutil(ps).sensors_battery()
    return None if battery is None else bool(battery.power_plugged)


def require_ac_power(what: str, ps: Any = None) -> None:
    if on_ac_power(ps) is False:
        raise GateError(
            f"{what}: the laptop is on battery. Plug it in (CPU speed drops on battery)."
        )


def memory_mib(ps: Any = None) -> dict[str, float | None]:
    """Current and peak resident memory of this process (MiB).

    Windows reports the peak working set over the process lifetime (``peak_wset``); it includes
    the memory-mapped model pages that were touched. Elsewhere ``ru_maxrss`` is used.
    """
    info = _psutil(ps).Process().memory_info()
    peak = getattr(info, "peak_wset", None)
    if peak is None and sys.platform != "win32":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # KiB on Linux
    return {
        "rss_mib": round(info.rss / MIB, 1),
        "peak_rss_mib": round(peak / MIB, 1) if peak is not None else None,
    }


def cpu_name() -> str:
    """Marketing name of the CPU (Windows registry; ``platform.processor()`` elsewhere)."""
    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def versions() -> dict[str, str]:
    out = {"python": sys.version.split()[0]}
    for pkg in PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            continue
    return out


def host_info(ps: Any = None, llama_system_info: str | None = None) -> dict[str, Any]:
    """Hardware and software of this run (no user names, paths or secrets)."""
    p = _psutil(ps)
    return {
        "cpu": cpu_name(),
        "cores_physical": p.cpu_count(logical=False),
        "cores_logical": p.cpu_count(logical=True),
        "ram_total_gib": round(float(p.virtual_memory().total) / GIB, 2),
        "ram_free_gib_at_start": free_ram_gib(p),
        "ac_power": on_ac_power(p),
        "os": platform.platform(),
        "gpu_used": False,
        "versions": versions(),
        **({"llama_system_info": llama_system_info} if llama_system_info else {}),
    }
