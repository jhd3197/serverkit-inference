"""Turning a verdict into a deployment plan (plan 65, Phases 2-3).

:mod:`advisor` says whether a model fits. This module says what to actually
deploy: which engine, which template variant, and what must be true about the
host first. Kept separate from the blueprint so it is testable without Flask.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from . import advisor, catalog

# Engine -> (gpu template, cpu template). None means the engine has no variant
# of that kind: vLLM and SGLang are GPU-only, so there is nothing honest to
# offer a CPU host.
ENGINE_TEMPLATES = {
    'ollama': {'gpu': 'inference-ollama-gpu', 'cpu': 'inference-ollama-cpu'},
    'llamacpp': {'gpu': None, 'cpu': 'inference-ollama-cpu'},
    'vllm': {'gpu': 'inference-vllm-gpu', 'cpu': None},
    'sglang': {'gpu': 'inference-sglang-gpu', 'cpu': None},
}

# Preference order when several engines could serve a quantization. Ollama
# first because it is the only one with a real model-management API (streaming
# /api/pull, /api/tags, /api/ps), which is what lets a weight pull show honest
# progress in the Deploy Console. SGLang last because it is the heavyweight
# multi-node option and overkill for anything that fits on one GPU.
ENGINE_PREFERENCE = ['ollama', 'llamacpp', 'vllm', 'sglang']


def recommend_engine(model: Dict[str, Any], quant_id: str,
                     profile: Dict[str, Any]) -> Optional[str]:
    """Best engine for this model+quant on this host, or None."""
    quant = advisor.find_quant(model, quant_id) or {}
    engines = [e for e in ENGINE_PREFERENCE if e in quant.get('engines', [])]
    if not engines:
        return None

    has_gpu = bool(profile.get('gpus'))
    for engine in engines:
        variants = ENGINE_TEMPLATES.get(engine, {})
        if has_gpu and variants.get('gpu'):
            return engine
        if not has_gpu and variants.get('cpu'):
            return engine
    return engines[0]


def template_for(engine: str, profile: Dict[str, Any]) -> Optional[str]:
    """Template id for *engine* on this host.

    The GPU variant is chosen only when the GPUs are genuinely reachable from
    Docker. A host with a GPU but no container toolkit gets the CPU template
    rather than a GPU template that would silently fall back -- the deployment
    then matches what will actually happen, and the preflight explains why.
    """
    variants = ENGINE_TEMPLATES.get(engine)
    if not variants:
        return None
    if profile.get('gpu_usable_in_docker') and variants.get('gpu'):
        return variants['gpu']
    return variants.get('cpu') or variants.get('gpu')


def plan(model_id: str, quant_id: str, profile: Dict[str, Any], *,
         context: Optional[int] = None, concurrency: int = 1) -> Dict[str, Any]:
    """Full deployment plan: verdict, engine, template, and blocking reasons."""
    model = catalog.get(model_id)
    if model is None:
        raise ValueError(f"unknown model '{model_id}'")

    engine = recommend_engine(model, quant_id, profile)
    assessment = advisor.assess(model, quant_id, profile, context=context,
                                concurrency=concurrency, engine=engine)
    template_id = template_for(engine, profile) if engine else None

    blockers = [w for w in assessment['warnings'] if w['severity'] == 'blocking']
    if assessment['verdict'] == advisor.INSUFFICIENT:
        blockers = blockers + [{
            'code': 'insufficient_hardware',
            'severity': 'blocking',
            'message': assessment['explanation'],
        }]
    if engine is None:
        blockers = blockers + [{
            'code': 'no_engine',
            'severity': 'blocking',
            'message': f"No supported engine serves {model_id} at {quant_id}.",
        }]

    return {
        'model_id': model_id,
        'quant_id': quant_id,
        'engine': engine,
        'template_id': template_id,
        'assessment': assessment,
        'blockers': blockers,
        # Never a hard gate: an operator may deploy over any of these after
        # acknowledging them. The panel decides how loudly to ask.
        'requires_acknowledgment': bool(blockers),
        'ollama_tag': (advisor.find_quant(model, quant_id) or {}).get('ollama_tag'),
    }


def catalog_for_host(profile: Dict[str, Any], *, context: Optional[int] = None,
                     concurrency: int = 1) -> List[Dict[str, Any]]:
    """Every model scored for this host, with its recommended engine."""
    scored = advisor.assess_catalog(catalog.load(), profile,
                                    context=context, concurrency=concurrency)
    for entry in scored:
        model = catalog.get(entry['model_id']) or {}
        best_quant = entry['best']['quant_id']
        engine = recommend_engine(model, best_quant, profile)
        entry['recommended_engine'] = engine
        entry['template_id'] = template_for(engine, profile) if engine else None
        entry['tier'] = model.get('tier')
        entry['license'] = model.get('license')
        entry['params_total_b'] = model.get('params_total_b')
        entry['params_active_b'] = model.get('params_active_b')
    return scored
