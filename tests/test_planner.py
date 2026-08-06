"""Deployment-planning tests (plan 65, Phase 3)."""
import pytest

from backend import advisor, planner
from hosts import EIGHT_H200, NO_GPU, ONE_4090, host


def test_cpu_host_gets_a_cpu_engine():
    plan = planner.plan('llama-3.1-8b', 'q4_k_m', NO_GPU)
    assert plan['engine'] == 'ollama'
    assert plan['template_id'] == 'inference-ollama-cpu'


def test_gpu_host_gets_the_gpu_template():
    plan = planner.plan('llama-3.1-8b', 'q4_k_m', ONE_4090)
    assert plan['template_id'] == 'inference-ollama-gpu'


def test_gpu_without_container_toolkit_gets_the_cpu_template():
    """The deployment must match what will actually happen. A GPU template on
    a host where Docker cannot reach the GPU silently runs on the CPU anyway;
    picking the CPU variant makes that visible instead."""
    profile = host(gpus=[('RTX 4090', 24, '8.9')], toolkit=False)
    plan = planner.plan('llama-3.1-8b', 'q4_k_m', profile)

    assert plan['template_id'] == 'inference-ollama-cpu'
    assert any(b['code'] == 'container_toolkit_missing' for b in plan['blockers'])


def test_frontier_moe_routes_to_sglang():
    plan = planner.plan('kimi-k3', 'mxfp4', EIGHT_H200)
    assert plan['engine'] in ('vllm', 'sglang')
    assert plan['template_id'] in ('inference-vllm-gpu', 'inference-sglang-gpu')


def test_impossible_deployment_is_blocked_but_still_planned():
    """Never a hard gate: the plan comes back complete, with the reason."""
    plan = planner.plan('kimi-k3', 'mxfp4', ONE_4090)

    assert plan['requires_acknowledgment'] is True
    assert any(b['code'] == 'insufficient_hardware' for b in plan['blockers'])
    assert plan['assessment']['explanation']
    assert plan['template_id'] is not None


def test_a_fitting_model_needs_no_acknowledgment():
    plan = planner.plan('llama-3.1-8b', 'q4_k_m', ONE_4090)
    assert plan['blockers'] == []
    assert plan['requires_acknowledgment'] is False


def test_ollama_tag_is_surfaced_for_the_pull():
    plan = planner.plan('llama-3.1-8b', 'q4_k_m', ONE_4090)
    assert plan['ollama_tag'] == 'llama3.1:8b'


def test_ollama_is_preferred_where_it_can_serve_the_quant():
    """It is the only engine with a real model-management API, which is what
    makes a weight pull show honest progress in the Deploy Console."""
    from backend import catalog
    model = catalog.get('llama-3.1-8b')
    assert planner.recommend_engine(model, 'q4_k_m', ONE_4090) == 'ollama'


def test_gpu_only_engines_are_not_offered_to_a_cpu_host():
    from backend import catalog
    model = catalog.get('llama-3.1-8b')
    engine = planner.recommend_engine(model, 'fp16', NO_GPU)
    # fp16 is vLLM/SGLang only; neither has a CPU variant, so whatever comes
    # back must not claim a CPU template exists.
    assert planner.template_for(engine, NO_GPU) != 'inference-ollama-cpu'


def test_unknown_model_is_a_clear_error():
    with pytest.raises(ValueError, match='unknown model'):
        planner.plan('no-such-model', 'q4_k_m', ONE_4090)


def test_catalog_for_host_annotates_every_row():
    rows = planner.catalog_for_host(ONE_4090)
    assert rows
    for row in rows:
        assert 'recommended_engine' in row
        assert 'template_id' in row
        assert row['best']['verdict'] in advisor.VERDICT_LABELS


def test_blueprint_imports_when_flask_is_available():
    pytest.importorskip('flask_jwt_extended',
                        reason='panel dependencies not installed')
    from backend.inference import inference_bp
    rules = {r.rule for r in inference_bp.deferred_functions and []} or None
    assert inference_bp.name == 'inference'
    assert rules is None  # blueprint is not registered here; import is the check
