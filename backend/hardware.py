"""Host capability probes for the inference extension (plan 65, Phase 1).

Everything here answers one question: *what can this box actually run?* The
answers feed :mod:`advisor`, which turns them into a verdict per model.

Three rules shape this module:

- **Probe, never assume.** Device paths, group ids, driver names and toolkit
  locations all differ across hosts. Anything that could be hardcoded and be
  wrong on the next distro is read instead.
- **The NVIDIA driver and the NVIDIA Container Toolkit fail independently.**
  A host can have working GPUs and still run every container on the CPU,
  because Docker cannot pass the devices through. That failure is silent --
  the container starts, it is just 15-20x slower -- so the two are probed
  separately and reported separately.
- **Windows-safe.** Development happens on Windows; the service layer is
  Linux. Every Unix-only path is guarded so the dev server still boots.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional

# A probe result is good for this long. Hardware does not change under a
# running panel, but the advisor asks per model and per quant, so without a
# cache one catalog render would shell out to nvidia-smi a hundred times.
_TTL_SECONDS = 60
_cache: Dict[str, Any] = {}
_cache_lock = threading.Lock()

GIB = 1024 ** 3


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _run(command: List[str], timeout: int = 5) -> Optional[str]:
    """Run *command*, returning stdout, or None if it is unavailable/fails.

    Never raises: a missing binary is the normal case on most hosts, not an
    error worth propagating to a catalog render.
    """
    executable = shutil.which(command[0])
    if not executable:
        return None
    try:
        completed = subprocess.run(
            [executable, *command[1:]],
            capture_output=True, text=True, timeout=timeout, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


# ---------------------------------------------------------------------------
# CPU / memory / disk
# ---------------------------------------------------------------------------
def cpu_cores() -> int:
    return os.cpu_count() or 1


def memory() -> Dict[str, int]:
    """Total and **available** RAM in bytes.

    Available, not free: the number that matters for "can I load this model"
    is what the kernel would hand over, which includes reclaimable cache. The
    standing project rule is to size from available memory, and the same
    reasoning applies here.
    """
    try:
        import psutil  # noqa: PLC0415 - optional dependency
        virtual = psutil.virtual_memory()
        return {'total': int(virtual.total), 'available': int(virtual.available)}
    except Exception:
        pass

    # Fallback for hosts without psutil.
    if os.name != 'nt' and os.path.exists('/proc/meminfo'):
        values: Dict[str, int] = {}
        try:
            with open('/proc/meminfo', 'r', encoding='utf-8') as handle:
                for line in handle:
                    key, _, rest = line.partition(':')
                    parts = rest.split()
                    if parts:
                        values[key.strip()] = int(parts[0]) * 1024
        except (OSError, ValueError):
            return {'total': 0, 'available': 0}
        total = values.get('MemTotal', 0)
        available = values.get('MemAvailable', values.get('MemFree', 0))
        return {'total': total, 'available': available}

    return {'total': 0, 'available': 0}


def disk_free(path: Optional[str] = None) -> int:
    """Free bytes on the filesystem that will hold the weights.

    Defaults to Docker's data root when it can be determined, because that is
    where a pulled model actually lands -- checking ``/`` would happily green
    light a 600 GB pull onto a host whose Docker volume lives on a small
    separate disk.
    """
    target = path or docker_data_root() or os.path.abspath(os.sep)
    try:
        return int(shutil.disk_usage(target).free)
    except OSError:
        return 0


def docker_data_root() -> Optional[str]:
    output = _run(['docker', 'info', '--format', '{{json .}}'], timeout=10)
    if not output:
        return None
    try:
        info = json.loads(output)
    except ValueError:
        return None
    root = info.get('DockerRootDir')
    return root if isinstance(root, str) and os.path.isdir(root) else None


# ---------------------------------------------------------------------------
# GPUs
# ---------------------------------------------------------------------------
def gpus() -> List[Dict[str, Any]]:
    """One entry per NVIDIA GPU: name, VRAM bytes, compute capability.

    Uses ``nvidia-smi`` directly rather than depending on the serverkit-gpu
    extension -- that extension gives richer live metrics and this one must
    work without it. When both are installed they simply agree.
    """
    output = _run([
        'nvidia-smi',
        '--query-gpu=name,memory.total,compute_cap',
        '--format=csv,noheader,nounits',
    ])
    if not output:
        return []

    found: List[Dict[str, Any]] = []
    for line in output.strip().splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 2:
            continue
        try:
            vram_mib = float(parts[1])
        except ValueError:
            continue
        capability = parts[2] if len(parts) > 2 else ''
        found.append({
            'name': parts[0],
            'vram_bytes': int(vram_mib * 1024 * 1024),
            'compute_capability': capability,
            # MXFP4/NVFP4 need native FP4, which arrived with Blackwell
            # (compute capability 10.0). Older cards still run the quant, just
            # without the hardware path -- worth surfacing, never a blocker.
            'supports_fp4': _capability_at_least(capability, 10.0),
        })
    return found


def _capability_at_least(capability: str, minimum: float) -> bool:
    try:
        return float(capability) >= minimum
    except (TypeError, ValueError):
        return False


def total_vram(gpu_list: Optional[List[Dict[str, Any]]] = None) -> int:
    return sum(g['vram_bytes'] for g in (gpu_list if gpu_list is not None else gpus()))


# ---------------------------------------------------------------------------
# NVIDIA Container Toolkit
# ---------------------------------------------------------------------------
def container_toolkit() -> Dict[str, Any]:
    """Can Docker actually hand a GPU to a container?

    This is the probe that matters most in the whole module. Without the
    toolkit, a compose file carrying ``deploy.resources.reservations.devices``
    still starts -- it just silently runs on the CPU. Reporting "you have a
    GPU" without reporting "Docker cannot reach it" is how operators end up
    debugging a 20x slowdown for an afternoon.
    """
    version_output = _run(['nvidia-ctk', '--version'])
    runtimes = _docker_runtimes()
    available = bool(version_output) or 'nvidia' in runtimes

    return {
        'available': available,
        'cli_version': (version_output or '').strip() or None,
        'docker_runtimes': runtimes,
        'nvidia_runtime_registered': 'nvidia' in runtimes,
    }


def _docker_runtimes() -> List[str]:
    output = _run(['docker', 'info', '--format', '{{json .Runtimes}}'], timeout=10)
    if not output:
        return []
    try:
        parsed = json.loads(output)
    except ValueError:
        return []
    return sorted(parsed.keys()) if isinstance(parsed, dict) else []


def gpu_passthrough_smoke_test() -> Dict[str, Any]:
    """Actually run a throwaway container with ``--gpus all``.

    The cheap probes above can both look healthy on a host where passthrough
    is still broken (mismatched driver/toolkit versions, a runtime registered
    but misconfigured, cgroup issues). This is the only check that proves it,
    so it is offered as an explicit preflight rather than run on every render.
    """
    output = _run([
        'docker', 'run', '--rm', '--gpus', 'all',
        'nvidia/cuda:12.4.0-base-ubuntu22.04',
        'nvidia-smi', '--query-gpu=name', '--format=csv,noheader',
    ], timeout=180)
    if output is None:
        return {'ok': False, 'gpus_visible': [],
                'error': 'container could not see a GPU (image pull failed, or '
                         'passthrough is not working)'}
    visible = [line.strip() for line in output.strip().splitlines() if line.strip()]
    return {'ok': bool(visible), 'gpus_visible': visible, 'error': None}


# ---------------------------------------------------------------------------
# Aggregate
# ---------------------------------------------------------------------------
def probe(force: bool = False) -> Dict[str, Any]:
    """Full host profile, memoized for ``_TTL_SECONDS``."""
    if not force:
        with _cache_lock:
            entry = _cache.get('profile')
            if entry and entry['expires'] > time.monotonic():
                return entry['profile']

    gpu_list = gpus()
    memory_info = memory()
    toolkit = container_toolkit()

    profile = {
        'platform': os.name,
        'cpu_cores': cpu_cores(),
        'ram_total_bytes': memory_info['total'],
        'ram_available_bytes': memory_info['available'],
        'disk_free_bytes': disk_free(),
        'gpus': gpu_list,
        'gpu_count': len(gpu_list),
        'vram_total_bytes': total_vram(gpu_list),
        'container_toolkit': toolkit,
        # The single most useful derived fact: GPUs exist AND Docker can reach
        # them. Anything less means a GPU deployment will quietly run on CPU.
        'gpu_usable_in_docker': bool(gpu_list) and toolkit['available'],
    }

    with _cache_lock:
        _cache['profile'] = {'profile': profile,
                             'expires': time.monotonic() + _TTL_SECONDS}
    return profile


def invalidate() -> None:
    """Drop the cached profile (after installing the toolkit, say)."""
    with _cache_lock:
        _cache.pop('profile', None)
