"""Model catalog loader (plan 65, Phase 2).

The catalog is data, not code: ``catalog/models.json`` carries measured
constants per model and quantization, and :mod:`advisor` does arithmetic on
them. Deriving those constants at runtime from each model's ``config.json``
would be a research project with a long tail of architecture-specific special
cases; a reviewable, dated, sourced JSON file is honest and testable instead.

Bundled first, like every other ServerKit catalog: the file ships with the
extension so an offline panel still works, and a registry refresh (Phase 6)
layers on top rather than replacing it.
"""
from __future__ import annotations

import json
import os
import threading
from typing import Any, Dict, List, Optional

CATALOG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'catalog', 'models.json',
)

REQUIRED_MODEL_FIELDS = ('id', 'name', 'architecture', 'params_total_b',
                         'params_active_b', 'license', 'context_max',
                         'quants', 'verified_on')
REQUIRED_QUANT_FIELDS = ('id', 'label', 'weights_bytes', 'engines')
VALID_ARCHITECTURES = ('dense', 'moe')

_cache: Dict[str, Any] = {}
_lock = threading.Lock()


def load(force: bool = False) -> List[Dict[str, Any]]:
    """All catalog models. Parsed once; the file ships read-only with the
    extension so there is nothing to invalidate at runtime."""
    if not force:
        with _lock:
            cached = _cache.get('models')
            if cached is not None:
                return cached

    try:
        with open(CATALOG_PATH, 'r', encoding='utf-8') as handle:
            document = json.load(handle)
        models = document.get('models', [])
    except (OSError, ValueError):
        # A corrupt catalog must not take the page down with a 500 - it shows
        # an honest empty state instead.
        models = []

    with _lock:
        _cache['models'] = models
    return models


def get(model_id: str) -> Optional[Dict[str, Any]]:
    for model in load():
        if model.get('id') == model_id:
            return model
    return None


def engines_for(model_id: str) -> List[str]:
    """Every engine that can serve this model, across its quantizations."""
    model = get(model_id)
    if not model:
        return []
    seen: List[str] = []
    for quant in model.get('quants', []):
        for engine in quant.get('engines', []):
            if engine not in seen:
                seen.append(engine)
    return seen


def validate(models: Optional[List[Dict[str, Any]]] = None) -> List[str]:
    """Structural errors in the catalog, as a list of messages.

    Used by ``scripts/validate_catalog.py`` in CI so a malformed entry fails
    the build rather than producing a silently wrong verdict at runtime.
    """
    errors: List[str] = []
    entries = load() if models is None else models
    seen_ids = set()

    for index, model in enumerate(entries):
        where = model.get('id') or f"#{index}"

        for field in REQUIRED_MODEL_FIELDS:
            if field not in model:
                errors.append(f"{where}: missing required field '{field}'")

        model_id = model.get('id')
        if model_id in seen_ids:
            errors.append(f"{where}: duplicate model id")
        seen_ids.add(model_id)

        architecture = model.get('architecture')
        if architecture not in VALID_ARCHITECTURES:
            errors.append(f"{where}: architecture must be one of {VALID_ARCHITECTURES}")

        # The MoE trap, enforced as data: a MoE model whose active count
        # equals its total is almost certainly a mis-entered row, and the
        # advisor's whole explanation depends on the distinction.
        total_b = model.get('params_total_b')
        active_b = model.get('params_active_b')
        if architecture == 'moe' and total_b and active_b and total_b == active_b:
            errors.append(f"{where}: MoE model has params_active_b == params_total_b")
        if architecture == 'dense' and total_b and active_b and total_b != active_b:
            errors.append(f"{where}: dense model must have params_active_b == params_total_b")

        # Either declare the attention shape or say why it is absent. Silence
        # would let an unaccounted KV cache look like a complete answer.
        if model.get('kv') is None and not model.get('kv_note'):
            errors.append(f"{where}: kv is null but no kv_note explains why")
        if isinstance(model.get('kv'), dict):
            for field in ('layers', 'kv_heads', 'head_dim', 'dtype_bytes'):
                if field not in model['kv']:
                    errors.append(f"{where}: kv block missing '{field}'")

        quants = model.get('quants') or []
        if not quants:
            errors.append(f"{where}: no quantizations")
        quant_ids = set()
        for quant in quants:
            quant_where = f"{where}/{quant.get('id', '?')}"
            for field in REQUIRED_QUANT_FIELDS:
                if field not in quant:
                    errors.append(f"{quant_where}: missing required field '{field}'")
            if quant.get('id') in quant_ids:
                errors.append(f"{quant_where}: duplicate quant id")
            quant_ids.add(quant.get('id'))
            if not isinstance(quant.get('weights_bytes'), int) or quant.get('weights_bytes', 0) <= 0:
                errors.append(f"{quant_where}: weights_bytes must be a positive int")
            if not quant.get('engines'):
                errors.append(f"{quant_where}: no engines listed")

        if not model.get('sources'):
            errors.append(f"{where}: no sources - every constant must be traceable")

    return errors
