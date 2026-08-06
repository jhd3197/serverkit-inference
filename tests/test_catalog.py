"""Catalog integrity (plan 65, Phase 2).

The advisor is only as honest as its constants, so the catalog is validated in
CI rather than trusted. These tests are the gate that keeps a mis-entered row
from producing a confident wrong verdict at runtime.
"""
import pytest

from backend import catalog


def test_catalog_loads():
    models = catalog.load()
    assert models, "catalog is empty"


def test_catalog_is_structurally_valid():
    errors = catalog.validate()
    assert errors == [], "catalog validation failed:\n" + "\n".join(errors)


def test_every_model_cites_a_source():
    """Every constant must be traceable -- an unsourced number is a guess."""
    for model in catalog.load():
        assert model.get('sources'), f"{model['id']} has no sources"
        assert model.get('verified_on'), f"{model['id']} has no verified_on date"


def test_moe_models_declare_distinct_total_and_active_parameters():
    """The distinction the advisor's entire explanation rests on."""
    for model in catalog.load():
        if model.get('architecture') == 'moe':
            assert model['params_total_b'] > model['params_active_b'], model['id']


def test_models_without_a_kv_block_explain_why():
    """Silence would let an unaccounted KV cache look like a complete answer."""
    for model in catalog.load():
        if model.get('kv') is None:
            assert model.get('kv_note'), f"{model['id']} omits kv with no explanation"


def test_kimi_k3_is_recorded_as_a_multi_gpu_deployment():
    """Regression guard on the fact that motivated this extension."""
    k3 = catalog.get('kimi-k3')
    quant = next(q for q in k3['quants'] if q['id'] == 'mxfp4')

    assert quant['min_gpus'] >= 8
    assert quant['topologies'], "K3 must publish its documented topologies"
    assert quant['needs_fp4_hardware'] is True


def test_engines_are_known():
    known = {'ollama', 'llamacpp', 'vllm', 'sglang'}
    for model in catalog.load():
        for quant in model['quants']:
            unknown = set(quant['engines']) - known
            assert not unknown, f"{model['id']}/{quant['id']} lists unknown engines {unknown}"


def test_engines_for_returns_the_union_across_quants():
    engines = catalog.engines_for('llama-3.1-8b')
    assert 'ollama' in engines and 'vllm' in engines


def test_get_returns_none_for_an_unknown_model():
    assert catalog.get('no-such-model') is None


@pytest.mark.parametrize('model_id', ['kimi-k3', 'kimi-k2-thinking',
                                      'llama-3.1-8b', 'llama-3.3-70b',
                                      'mistral-7b', 'qwen2.5-7b'])
def test_seed_models_are_present(model_id):
    assert catalog.get(model_id) is not None


def test_validate_rejects_a_moe_row_with_equal_total_and_active():
    bad = [{
        'id': 'bad', 'name': 'Bad', 'architecture': 'moe',
        'params_total_b': 100, 'params_active_b': 100,
        'license': 'MIT', 'context_max': 4096, 'verified_on': '2026-01-01',
        'kv': None, 'kv_note': 'n/a', 'sources': ['x'],
        'quants': [{'id': 'q', 'label': 'Q', 'weights_bytes': 1, 'engines': ['ollama']}],
    }]
    errors = catalog.validate(bad)
    assert any('params_active_b' in e for e in errors)


def test_validate_rejects_a_quant_with_no_engines():
    bad = [{
        'id': 'bad', 'name': 'Bad', 'architecture': 'dense',
        'params_total_b': 7, 'params_active_b': 7,
        'license': 'MIT', 'context_max': 4096, 'verified_on': '2026-01-01',
        'kv': None, 'kv_note': 'n/a', 'sources': ['x'],
        'quants': [{'id': 'q', 'label': 'Q', 'weights_bytes': 1, 'engines': []}],
    }]
    assert any('no engines' in e for e in catalog.validate(bad))
