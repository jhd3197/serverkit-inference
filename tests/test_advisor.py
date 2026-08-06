"""Proving tests for the sizing advisor (plan 65, Phase 1).

The advisor is the reason this extension exists, and it is pure arithmetic, so
it has no excuse to be wrong. These tests are table-driven over real catalog
entries rather than synthetic ones -- if a catalog constant changes, the test
that depends on it should be the thing that notices.
"""
import pytest

from backend import advisor, catalog

GIB = 1024 ** 3


def host(*, gpus=(), ram_available_gb=32, disk_free_gb=2000, toolkit=True):
    """Build a host profile in the shape hardware.probe() returns."""
    gpu_list = [
        {'name': name, 'vram_bytes': vram_gb * GIB,
         'compute_capability': capability,
         'supports_fp4': float(capability or 0) >= 10.0}
        for name, vram_gb, capability in gpus
    ]
    return {
        'platform': 'posix',
        'cpu_cores': 16,
        'ram_total_bytes': (ram_available_gb + 8) * GIB,
        'ram_available_bytes': ram_available_gb * GIB,
        'disk_free_bytes': disk_free_gb * GIB,
        'gpus': gpu_list,
        'gpu_count': len(gpu_list),
        'vram_total_bytes': sum(g['vram_bytes'] for g in gpu_list),
        'container_toolkit': {'available': toolkit},
        'gpu_usable_in_docker': bool(gpu_list) and toolkit,
    }


NO_GPU = host(ram_available_gb=16)
ONE_4090 = host(gpus=[('RTX 4090', 24, '8.9')], ram_available_gb=32)
TWO_4090 = host(gpus=[('RTX 4090', 24, '8.9')] * 2, ram_available_gb=64)
EIGHT_H200 = host(gpus=[('H200', 141, '9.0')] * 8, ram_available_gb=1024,
                  disk_free_gb=20000)
SIXTEEN_B200 = host(gpus=[('B200', 192, '10.0')] * 16, ram_available_gb=2048,
                    disk_free_gb=40000)


def model(model_id):
    found = catalog.get(model_id)
    assert found is not None, f"catalog is missing {model_id}"
    return found


# ---------------------------------------------------------------------------
# The MoE trap -- the misunderstanding this whole module exists to prevent
# ---------------------------------------------------------------------------
def test_moe_memory_scales_with_total_not_active_parameters():
    """Kimi K3 activates 104B of 2.8T. If memory tracked the ACTIVE count it
    would look like a single-GPU model; it needs ~1.5 TB."""
    k3 = model('kimi-k3')
    need = advisor.requirement(k3, 'mxfp4', context=8192)

    active_bytes_if_wrong = k3['params_active_b'] * (10 ** 9) * 0.5
    assert need['weights_bytes'] > 20 * active_bytes_if_wrong
    assert need['total_bytes'] > 1.3 * (1024 ** 4)


def test_kimi_k3_does_not_fit_on_a_workstation():
    result = advisor.assess(model('kimi-k3'), 'mxfp4', TWO_4090)
    assert result['verdict'] == advisor.INSUFFICIENT


def test_kimi_k3_explanation_states_the_experts_are_all_resident():
    """The sentence is the product: it must explain WHY, not just refuse."""
    result = advisor.assess(model('kimi-k3'), 'mxfp4', TWO_4090)
    explanation = result['explanation'].lower()

    assert 'active per token' in explanation
    assert 'resident' in explanation
    assert 'scales with the total' in explanation


def test_kimi_k3_quotes_its_published_topologies():
    result = advisor.assess(model('kimi-k3'), 'mxfp4', TWO_4090)
    assert 'H200 2x8' in result['explanation']


def test_kimi_k3_does_not_fit_on_eight_h200_but_does_on_sixteen_b200():
    """~1.5 TB of weights: 8x141GB (1128 GB) is not enough, 16x192GB is.
    This is the single fact that makes K3 a two-node model."""
    assert advisor.assess(model('kimi-k3'), 'mxfp4', EIGHT_H200)['verdict'] \
        == advisor.INSUFFICIENT
    assert advisor.assess(model('kimi-k3'), 'mxfp4', SIXTEEN_B200)['verdict'] \
        == advisor.FITS_VRAM


def test_gpu_resident_engines_do_not_get_a_cpu_offload_verdict():
    """8xH200 (1128 GB) plus 1 TB of RAM arithmetically covers K3's ~1.4 TB,
    but vLLM/SGLang keep the model resident across the GPUs -- there is no
    offload path, so counting RAM would describe a deployment you cannot run."""
    result = advisor.assess(model('kimi-k3'), 'mxfp4', EIGHT_H200)

    assert result['verdict'] == advisor.INSUFFICIENT
    assert 'no CPU-offload path' in result['explanation']


def test_cpu_capable_engines_still_get_the_offload_verdict():
    """The gate is per-engine, not a blanket ban: GGUF via llama.cpp offloads."""
    assert advisor.assess(model('llama-3.3-70b'), 'q4_k_m', ONE_4090)['verdict'] \
        == advisor.FITS_OFFLOAD


def test_gpu_only_quant_never_reports_ram_only_on_a_cpu_host():
    """Llama 3.1 8B at FP16 is small enough to sit in 16 GB of RAM, but vLLM
    cannot serve it without a GPU."""
    assert advisor.assess(model('llama-3.1-8b'), 'fp16', NO_GPU)['verdict'] \
        == advisor.INSUFFICIENT
    assert advisor.assess(model('llama-3.1-8b'), 'q4_k_m', NO_GPU)['verdict'] \
        == advisor.FITS_RAM


def test_kimi_k2_thinking_fits_on_eight_h200():
    """~600 GB INT4 against ~1128 GB of VRAM -- the documented deployment."""
    assert advisor.assess(model('kimi-k2-thinking'), 'int4', EIGHT_H200)['verdict'] \
        == advisor.FITS_VRAM


# ---------------------------------------------------------------------------
# Ordinary hardware
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('model_id,quant,profile,expected', [
    ('llama-3.1-8b', 'q4_k_m', ONE_4090, advisor.FITS_VRAM),
    ('llama-3.1-8b', 'q4_k_m', NO_GPU, advisor.FITS_RAM),
    ('mistral-7b', 'q4_k_m', NO_GPU, advisor.FITS_RAM),
    ('llama-3.3-70b', 'q4_k_m', ONE_4090, advisor.FITS_OFFLOAD),
    ('llama-3.3-70b', 'q4_k_m', NO_GPU, advisor.INSUFFICIENT),
    ('llama-3.3-70b', 'fp16', ONE_4090, advisor.INSUFFICIENT),
])
def test_verdicts_across_real_hardware(model_id, quant, profile, expected):
    assert advisor.assess(model(model_id), quant, profile)['verdict'] == expected


def test_kv_cache_grows_with_context():
    """Llama 3.1 8B is ~128 KB/token at FP16, so a long context is not free."""
    small = advisor.requirement(model('llama-3.1-8b'), 'q4_k_m', context=4096)
    large = advisor.requirement(model('llama-3.1-8b'), 'q4_k_m', context=131072)

    assert small['weights_bytes'] == large['weights_bytes']
    assert large['kv_bytes'] > 30 * small['kv_bytes']
    assert large['total_bytes'] > small['total_bytes'] + 15 * GIB


def test_kv_cache_grows_with_concurrency():
    one = advisor.requirement(model('llama-3.1-8b'), 'q4_k_m', context=8192, concurrency=1)
    eight = advisor.requirement(model('llama-3.1-8b'), 'q4_k_m', context=8192, concurrency=8)
    assert eight['kv_bytes'] == 8 * one['kv_bytes']


def test_long_context_can_flip_a_verdict():
    """A model that fits at 8k can stop fitting at 128k. Sizing on weights
    alone would call this comfortable."""
    short = advisor.assess(model('llama-3.1-8b'), 'q4_k_m', ONE_4090, context=4096)
    long = advisor.assess(model('llama-3.1-8b'), 'q4_k_m', ONE_4090,
                          context=131072, concurrency=4)

    assert short['verdict'] == advisor.FITS_VRAM
    assert long['verdict'] != advisor.FITS_VRAM


def test_context_is_clamped_to_the_model_maximum():
    need = advisor.requirement(model('mistral-7b'), 'q4_k_m', context=1_000_000)
    assert need['context'] == model('mistral-7b')['context_max']
    assert need['context_clamped'] is True


# ---------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------
def _codes(result):
    return {w['code'] for w in result['warnings']}


def test_gpu_present_but_toolkit_missing_is_a_blocking_warning():
    """The worst failure mode: it works, silently, 15-20x slower."""
    profile = host(gpus=[('RTX 4090', 24, '8.9')], toolkit=False)
    result = advisor.assess(model('llama-3.1-8b'), 'q4_k_m', profile)

    assert 'container_toolkit_missing' in _codes(result)
    blocking = [w for w in result['warnings'] if w['code'] == 'container_toolkit_missing']
    assert blocking[0]['severity'] == 'blocking'


def test_no_toolkit_warning_when_there_is_no_gpu_to_pass_through():
    result = advisor.assess(model('llama-3.1-8b'), 'q4_k_m', NO_GPU)
    assert 'container_toolkit_missing' not in _codes(result)


def test_fp4_quant_on_pre_blackwell_warns_but_does_not_block():
    result = advisor.assess(model('kimi-k3'), 'mxfp4', EIGHT_H200)
    assert 'no_native_fp4' in _codes(result)
    assert all(w['severity'] != 'blocking'
               for w in result['warnings'] if w['code'] == 'no_native_fp4')


def test_fp4_quant_on_blackwell_does_not_warn():
    result = advisor.assess(model('kimi-k3'), 'mxfp4', SIXTEEN_B200)
    assert 'no_native_fp4' not in _codes(result)


def test_insufficient_disk_is_flagged_before_the_pull():
    profile = host(gpus=[('H200', 141, '9.0')] * 8, ram_available_gb=1024,
                   disk_free_gb=100)
    result = advisor.assess(model('kimi-k2-thinking'), 'int4', profile)
    assert 'insufficient_disk' in _codes(result)


def test_unknown_attention_shape_is_declared_not_hidden():
    """Qwen has no kv block, so its KV cost is unaccounted. Saying so is the
    difference between an estimate and a wrong answer."""
    result = advisor.assess(model('qwen2.5-7b'), 'q4_k_m', ONE_4090)
    assert result['requirement']['kv_estimated'] is True
    assert 'kv_unknown' in _codes(result)


def test_known_attention_shape_is_not_flagged_as_estimated():
    result = advisor.assess(model('llama-3.1-8b'), 'q4_k_m', ONE_4090)
    assert result['requirement']['kv_estimated'] is False
    assert 'kv_unknown' not in _codes(result)


def test_offload_verdict_warns_about_the_speed_cliff():
    result = advisor.assess(model('llama-3.3-70b'), 'q4_k_m', ONE_4090)
    assert result['verdict'] == advisor.FITS_OFFLOAD
    assert 'cpu_offload' in _codes(result)


# ---------------------------------------------------------------------------
# Never blocks
# ---------------------------------------------------------------------------
def test_insufficient_still_returns_a_full_assessment():
    """Standing rule: advise, never hard-gate on detected hardware. An
    impossible row still renders with real numbers behind it."""
    result = advisor.assess(model('kimi-k3'), 'mxfp4', NO_GPU)

    assert result['verdict'] == advisor.INSUFFICIENT
    assert result['requirement']['total_bytes'] > 0
    assert result['explanation']
    assert result['label'] == 'Will not fit on this host'


# ---------------------------------------------------------------------------
# Catalog-wide scoring
# ---------------------------------------------------------------------------
def test_assess_catalog_scores_every_model():
    scored = advisor.assess_catalog(catalog.load(), ONE_4090)
    assert len(scored) == len(catalog.load())
    assert all(entry['best']['verdict'] in advisor.VERDICT_LABELS for entry in scored)


def test_assess_catalog_picks_the_best_quant_for_the_host():
    """Llama 3.3 70B has a 4-bit and an FP16 quant; on one 4090 the 4-bit is
    the one that gets closest to fitting."""
    scored = {e['model_id']: e for e in advisor.assess_catalog(catalog.load(), ONE_4090)}
    assert scored['llama-3.3-70b']['best']['quant_id'] == 'q4_k_m'


def test_unknown_quant_is_a_clear_error():
    with pytest.raises(ValueError, match='no quant'):
        advisor.requirement(model('llama-3.1-8b'), 'not-a-quant')


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('value,expected', [
    (512 * 1024 * 1024, '512 MB'),
    (24 * GIB, '24.0 GB'),
    (1536 * GIB, '1.50 TB'),
])
def test_human_bytes(value, expected):
    assert advisor.human_bytes(value) == expected
