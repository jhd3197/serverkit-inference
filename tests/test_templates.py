"""Engine template tests (plan 65, Phase 2).

The GPU-reservation assertions are the point. A compose file that *looks* like
a GPU deployment but omits the reservation block is the exact failure this
extension exists to prevent, and it is invisible at runtime -- the container
starts either way.

Where ServerKit's own TemplateService is importable (a sibling checkout, or
CI with the panel present) the templates are validated against the real
validator rather than a local approximation. Otherwise that check skips
honestly rather than asserting a weaker rule and calling it proof.
"""
import os

import pytest
import yaml

TEMPLATES_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'templates')

GPU_TEMPLATES = ['inference-ollama-gpu', 'inference-vllm-gpu', 'inference-sglang-gpu']
CPU_TEMPLATES = ['inference-ollama-cpu']


def _template_files():
    return sorted(f for f in os.listdir(TEMPLATES_DIR) if f.endswith('.yaml'))


def _load(filename):
    with open(os.path.join(TEMPLATES_DIR, filename), 'r', encoding='utf-8') as handle:
        return yaml.safe_load(handle)


def _gpu_devices(template):
    """The deploy.resources.reservations.devices block, or []."""
    devices = []
    for service in (template.get('compose', {}).get('services') or {}).values():
        reservations = (service.get('deploy', {})
                        .get('resources', {})
                        .get('reservations', {}))
        devices.extend(reservations.get('devices') or [])
    return devices


@pytest.mark.parametrize('filename', _template_files())
def test_template_parses_and_has_matching_id(filename):
    template = _load(filename)
    assert template['id'] == filename.rsplit('.', 1)[0]
    for field in ('name', 'version', 'description', 'compose'):
        assert field in template, f"{filename} missing {field}"


@pytest.mark.parametrize('template_id', GPU_TEMPLATES)
def test_gpu_templates_declare_a_gpu_reservation(template_id):
    """Without this block Docker never hands the GPU over -- and the container
    starts anyway, so nothing surfaces the mistake at runtime."""
    devices = _gpu_devices(_load(f'{template_id}.yaml'))

    assert devices, f"{template_id} claims GPU support but reserves no devices"
    for device in devices:
        assert device['driver'] == 'nvidia'
        assert 'gpu' in device['capabilities']


@pytest.mark.parametrize('template_id', CPU_TEMPLATES)
def test_cpu_templates_do_not_pretend_to_use_a_gpu(template_id):
    assert _gpu_devices(_load(f'{template_id}.yaml')) == []


@pytest.mark.parametrize('template_id', CPU_TEMPLATES)
def test_cpu_templates_say_so_in_the_description(template_id):
    """An operator with a GPU must not deploy the CPU variant by accident."""
    template = _load(f'{template_id}.yaml')
    text = (template['description'] + template.get('post_install', '')).lower()
    assert 'cpu' in text


@pytest.mark.parametrize('filename', _template_files())
def test_image_tag_is_a_variable_so_it_can_be_pinned(filename):
    """Reproducible deployments need a pinnable tag, not a hardcoded :latest."""
    template = _load(filename)
    names = {v['name'] for v in template.get('variables', [])}
    assert 'IMAGE_TAG' in names, f"{filename} hardcodes its image tag"


def test_sglang_template_supports_multi_node():
    """Frontier MoE models are two-node deployments; a single-node-only
    template could not serve them at all."""
    template = _load('inference-sglang-gpu.yaml')
    names = {v['name'] for v in template['variables']}

    assert {'NNODES', 'NODE_RANK', 'DIST_INIT_ADDR', 'EP_SIZE'} <= names

    service = template['compose']['services']['sglang']
    # Collective init cannot traverse the bridge network's NAT.
    assert service.get('network_mode') == 'host'


def test_weight_caches_survive_a_redeploy():
    """Re-downloading hundreds of GB because a container was recreated is not
    an acceptable failure mode."""
    for template_id in ['inference-vllm-gpu', 'inference-sglang-gpu']:
        template = _load(f'{template_id}.yaml')
        assert template['compose'].get('volumes'), f"{template_id} caches nothing"


@pytest.mark.parametrize('filename', _template_files())
def test_validates_against_serverkit_if_available(filename):
    """Validate with the panel's real validator when a checkout is present."""
    template_service = pytest.importorskip(
        'app.services.template_service',
        reason='ServerKit backend not on sys.path; run from a full checkout to '
               'validate templates against the real TemplateService',
    )
    result = template_service.TemplateService.validate_template(_load(filename))
    assert result['valid'], f"{filename}: {result.get('errors')}"
