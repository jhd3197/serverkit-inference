"""Sizing advisor: will this model actually run on this box? (plan 65, Phase 1)

Anyone can start an inference container. What nobody tells the operator --
before they spend two hours and 600 GB of disk -- is that the model they picked
needs sixteen GPUs. That is what this module is for, and it is deliberately
only arithmetic: the catalog carries measured constants, this file adds them up.

The misunderstanding it exists to prevent
----------------------------------------
For a Mixture-of-Experts model, **memory scales with TOTAL parameters and
compute scales with ACTIVE parameters**. Every expert must be resident even
though only a few run per token. So "Kimi K3 activates only 104B of its 2.8T
parameters" does not mean 104B worth of VRAM -- it means ~1.4 TB of weights and
a two-node deployment. Reporting the active count as if it were the memory cost
is the single most common way to be confidently wrong about this, so
:func:`explain` says it out loud whenever the architecture is MoE.

Units: computed in binary (1 GB = 1024^3 bytes) and labelled "GB", matching how
GPU VRAM is universally quoted -- an "80 GB" H100 has 80 GiB.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

GIB = 1024 ** 3
TIB = 1024 ** 4

FITS_VRAM = 'fits_vram'
FITS_OFFLOAD = 'fits_offload'
FITS_RAM = 'fits_ram'
INSUFFICIENT = 'insufficient'

VERDICT_LABELS = {
    FITS_VRAM: 'Fits in VRAM',
    FITS_OFFLOAD: 'Fits with CPU offload (slow)',
    FITS_RAM: 'RAM only (very slow)',
    INSUFFICIENT: 'Will not fit on this host',
}

# A GPU cannot dedicate 100% of its VRAM to weights + KV: the CUDA context,
# activations, fragmentation and the engine's own allocator all take a slice.
# Engines default to similar reserves (vLLM's gpu_memory_utilization defaults
# to 0.9); 0.92 here is the same idea, applied to the *advice* rather than the
# runtime.
VRAM_USABLE_FRACTION = 0.92

# Leave the host an operating margin rather than advising an OOM.
RAM_RESERVE_BYTES = 2 * GIB

# Engines that can genuinely spill layers into system RAM. llama.cpp -- and
# Ollama, which wraps it -- offload by design. vLLM and SGLang expect the model
# resident across the GPUs, so for a quantization only they can serve, "it
# would fit if you counted RAM" describes a deployment you cannot actually run.
# Without this distinction the advisor cheerfully reports that Kimi K3 fits on
# 8xH200 with CPU offload, which is arithmetically true and practically false.
OFFLOAD_CAPABLE_ENGINES = frozenset({'ollama', 'llamacpp'})

# Per-engine fixed cost (runtime, CUDA graphs, tokenizer, server process).
# Rough by nature -- it is a rounding error next to the weights for any model
# worth deploying, and being explicit beats hiding it inside the weight figure.
ENGINE_OVERHEAD_BYTES = {
    'ollama': int(1.0 * GIB),
    'llamacpp': int(0.7 * GIB),
    'vllm': int(2.0 * GIB),
    'sglang': int(2.0 * GIB),
}
DEFAULT_OVERHEAD_BYTES = int(1.5 * GIB)

# Reference card used only to phrase "you would need about N GPUs" when the
# catalog does not publish a topology for this quant. Labelled as an estimate
# wherever it is used.
REFERENCE_GPU_BYTES = 80 * GIB
REFERENCE_GPU_NAME = '80 GB class (A100/H100)'


# ---------------------------------------------------------------------------
# Requirement
# ---------------------------------------------------------------------------
def kv_bytes_per_token(model: Dict[str, Any]) -> Optional[int]:
    """KV-cache cost per token, or None when the model does not declare its
    attention shape.

    ``2`` because K and V are both cached. Returning None rather than guessing
    is deliberate -- a fabricated KV figure would silently shift every verdict
    for long contexts, and :func:`assess` marks such results as estimates.
    """
    kv = model.get('kv')
    if not isinstance(kv, dict):
        return None
    try:
        return int(2
                   * int(kv['layers'])
                   * int(kv['kv_heads'])
                   * int(kv['head_dim'])
                   * int(kv['dtype_bytes']))
    except (KeyError, TypeError, ValueError):
        return None


def find_quant(model: Dict[str, Any], quant_id: str) -> Optional[Dict[str, Any]]:
    for quant in model.get('quants', []):
        if quant.get('id') == quant_id:
            return quant
    return None


def requirement(model: Dict[str, Any], quant_id: str, *, context: Optional[int] = None,
                concurrency: int = 1, engine: Optional[str] = None) -> Dict[str, Any]:
    """Bytes this model needs at this quant, context and concurrency.

        need = weights + kv_per_token * context * concurrency + engine overhead
    """
    quant = find_quant(model, quant_id)
    if quant is None:
        raise ValueError(f"model '{model.get('id')}' has no quant '{quant_id}'")

    context_max = int(model.get('context_max') or 0)
    requested_context = int(context or model.get('context_default') or 8192)
    clamped = bool(context_max and requested_context > context_max)
    effective_context = min(requested_context, context_max) if context_max else requested_context
    concurrency = max(1, int(concurrency))

    weights = int(quant['weights_bytes'])
    per_token = kv_bytes_per_token(model)
    kv_total = int(per_token * effective_context * concurrency) if per_token else 0
    overhead = ENGINE_OVERHEAD_BYTES.get(engine or '', DEFAULT_OVERHEAD_BYTES)

    return {
        'weights_bytes': weights,
        'kv_bytes': kv_total,
        'kv_bytes_per_token': per_token,
        'kv_estimated': per_token is None,
        'overhead_bytes': overhead,
        'total_bytes': weights + kv_total + overhead,
        'context': effective_context,
        'context_clamped': clamped,
        'concurrency': concurrency,
    }


# ---------------------------------------------------------------------------
# Verdict
# ---------------------------------------------------------------------------
def assess(model: Dict[str, Any], quant_id: str, profile: Dict[str, Any], *,
           context: Optional[int] = None, concurrency: int = 1,
           engine: Optional[str] = None) -> Dict[str, Any]:
    """Score one model+quant against one host profile.

    Never refuses. The verdict is advice -- the standing project rule is that a
    feature is never hard-gated on detected hardware, so an ``insufficient``
    row still renders and still installs behind an acknowledgment.
    """
    need = requirement(model, quant_id, context=context,
                       concurrency=concurrency, engine=engine)
    total = need['total_bytes']

    vram_total = int(profile.get('vram_total_bytes') or 0)
    usable_vram = int(vram_total * VRAM_USABLE_FRACTION)
    ram_available = int(profile.get('ram_available_bytes') or 0)
    usable_ram = max(0, ram_available - RAM_RESERVE_BYTES)

    # Whether RAM counts at all depends on the engine, not just the totals.
    engines = set((find_quant(model, quant_id) or {}).get('engines', []))
    can_offload = bool(engines & OFFLOAD_CAPABLE_ENGINES)

    if usable_vram and total <= usable_vram:
        verdict = FITS_VRAM
    elif usable_vram and can_offload and total <= usable_vram + usable_ram:
        verdict = FITS_OFFLOAD
    elif can_offload and total <= usable_ram:
        verdict = FITS_RAM
    else:
        verdict = INSUFFICIENT

    result = {
        'model_id': model.get('id'),
        'quant_id': quant_id,
        'verdict': verdict,
        'label': VERDICT_LABELS[verdict],
        'requirement': need,
        'usable_vram_bytes': usable_vram,
        'usable_ram_bytes': usable_ram,
        'warnings': _warnings(model, quant_id, need, profile, verdict),
    }
    result['explanation'] = explain(model, quant_id, result, profile)
    return result


def _warnings(model: Dict[str, Any], quant_id: str, need: Dict[str, Any],
              profile: Dict[str, Any], verdict: str) -> List[Dict[str, str]]:
    warnings: List[Dict[str, str]] = []
    quant = find_quant(model, quant_id) or {}

    # The one that costs an afternoon: GPUs present, Docker cannot use them.
    if profile.get('gpus') and not profile.get('gpu_usable_in_docker'):
        warnings.append({
            'code': 'container_toolkit_missing',
            'severity': 'blocking',
            'message': ('This host has a GPU but Docker cannot pass it through -- the '
                        'NVIDIA Container Toolkit is missing or its runtime is not '
                        'registered. The container will start and run on the CPU, '
                        '15-20x slower, with no error.'),
        })

    if quant.get('needs_fp4_hardware'):
        without_fp4 = [g for g in profile.get('gpus', []) if not g.get('supports_fp4')]
        if without_fp4:
            warnings.append({
                'code': 'no_native_fp4',
                'severity': 'info',
                'message': ('This quantization is FP4. Native FP4 needs Blackwell '
                            '(compute capability 10.0+); these GPUs will run it '
                            'without the hardware path.'),
            })

    disk_free = int(profile.get('disk_free_bytes') or 0)
    if disk_free and need['weights_bytes'] > disk_free:
        warnings.append({
            'code': 'insufficient_disk',
            'severity': 'blocking',
            'message': (f"Weights are {human_bytes(need['weights_bytes'])} but only "
                        f"{human_bytes(disk_free)} is free on the Docker data root."),
        })

    if need['kv_estimated']:
        warnings.append({
            'code': 'kv_unknown',
            'severity': 'info',
            'message': ('This model does not publish its attention shape in the '
                        'catalog, so the KV cache is not included. The real '
                        'requirement is higher than shown, especially at long context.'),
        })

    if need['context_clamped']:
        warnings.append({
            'code': 'context_clamped',
            'severity': 'info',
            'message': (f"Requested context exceeds the model maximum; sized at "
                        f"{need['context']:,} tokens."),
        })

    if verdict == FITS_OFFLOAD:
        warnings.append({
            'code': 'cpu_offload',
            'severity': 'warning',
            'message': ('Only part of the model fits in VRAM; the rest spills to '
                        'system RAM. It will run, but far below full-GPU speed.'),
        })

    return warnings


def explain(model: Dict[str, Any], quant_id: str, result: Dict[str, Any],
            profile: Dict[str, Any]) -> str:
    """One honest human sentence -- the thing the operator actually reads."""
    need = result['requirement']
    total = human_bytes(need['total_bytes'])
    gpu_count = int(profile.get('gpu_count') or 0)
    vram = human_bytes(int(profile.get('vram_total_bytes') or 0))
    ram = human_bytes(int(profile.get('ram_available_bytes') or 0))
    verdict = result['verdict']

    if verdict == FITS_VRAM:
        return (f"Fits in VRAM. Needs about {total}; this host has {vram} "
                f"across {gpu_count} GPU{'s' if gpu_count != 1 else ''}.")

    if verdict == FITS_OFFLOAD:
        return (f"Fits only with CPU offload. Needs about {total}, but this host has "
                f"{vram} of VRAM -- the remainder spills into RAM and throughput "
                f"drops sharply.")

    if verdict == FITS_RAM:
        return (f"Runs on CPU only. Needs about {total} of RAM ({ram} available). "
                f"Expect a small number of tokens per second.")

    have = (f"{vram} of VRAM across {gpu_count} GPU{'s' if gpu_count != 1 else ''} "
            f"and {ram} of available RAM") if gpu_count else f"{ram} of available RAM and no GPU"
    sentence = f"Will not fit. Needs about {total}; this host has {have}."

    # Explain the case that otherwise looks like an arithmetic mistake: the
    # totals would cover it, but the engine has no offload path.
    engines = set((find_quant(model, quant_id) or {}).get('engines', []))
    if not engines & OFFLOAD_CAPABLE_ENGINES:
        if need['total_bytes'] <= result['usable_vram_bytes'] + result['usable_ram_bytes']:
            sentence += (f" System RAM does not close the gap: "
                         f"{' and '.join(sorted(engines)) or 'this engine'} keeps the "
                         f"model resident on GPU, so there is no CPU-offload path.")

    if (model.get('architecture') or '').lower() == 'moe':
        total_b = model.get('params_total_b')
        active_b = model.get('params_active_b')
        if total_b and active_b:
            sentence += (f" Only {_params(active_b)} of {_params(total_b)} parameters are "
                         f"active per token, but every expert must be resident -- memory "
                         f"scales with the total, not the active count.")

    topology = _topology_hint(model, quant_id, need['total_bytes'])
    if topology:
        sentence += f" {topology}"
    return sentence


def _topology_hint(model: Dict[str, Any], quant_id: str, total_bytes: int) -> str:
    """Prefer a published topology; fall back to a clearly-labelled estimate."""
    quant = find_quant(model, quant_id) or {}
    published = quant.get('topologies') or []
    if published:
        return f"Documented deployments: {'; '.join(published)}."
    needed = max(1, math.ceil(total_bytes / REFERENCE_GPU_BYTES))
    if needed > 1:
        return (f"That is roughly {needed} x {REFERENCE_GPU_NAME} GPUs "
                f"(estimate -- no topology published for this quantization).")
    return ''


def _params(billions: float) -> str:
    if billions >= 1000:
        trillions = billions / 1000
        return f"{trillions:.1f}T".replace('.0T', 'T')
    return f"{billions:.0f}B"


def human_bytes(value: int) -> str:
    if value >= TIB:
        return f"{value / TIB:.2f} TB"
    if value >= GIB:
        return f"{value / GIB:.1f} GB"
    return f"{value / (1024 * 1024):.0f} MB"


# ---------------------------------------------------------------------------
# Catalog-wide scoring
# ---------------------------------------------------------------------------
def assess_catalog(models: List[Dict[str, Any]], profile: Dict[str, Any], *,
                   context: Optional[int] = None,
                   concurrency: int = 1) -> List[Dict[str, Any]]:
    """Best verdict per model, so the catalog can be scored in one pass.

    "Best" means the quantization this host handles most comfortably -- the
    operator wants to know whether the *model* is reachable, then pick the
    quant.
    """
    order = {FITS_VRAM: 0, FITS_OFFLOAD: 1, FITS_RAM: 2, INSUFFICIENT: 3}
    scored: List[Dict[str, Any]] = []

    for model in models:
        assessments = []
        for quant in model.get('quants', []):
            try:
                assessments.append(assess(model, quant['id'], profile,
                                          context=context, concurrency=concurrency))
            except (KeyError, ValueError):
                continue
        if not assessments:
            continue
        best = min(assessments, key=lambda a: (order[a['verdict']],
                                               a['requirement']['total_bytes']))
        scored.append({
            'model_id': model.get('id'),
            'name': model.get('name'),
            'architecture': model.get('architecture'),
            'best': best,
            'quants': assessments,
        })
    return scored
