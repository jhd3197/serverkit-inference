"""Host probe tests (plan 65, Phase 1).

These run on the developer's Windows box and on Linux CI, neither of which has
a GPU, so they assert on *shape and safety* rather than on values. The point is
that probing a host without nvidia-smi, without Docker, or on Windows returns
an honest empty answer instead of raising -- a catalog page must never 500
because the box has no GPU.
"""
from backend import hardware


def test_probe_returns_a_complete_profile_on_any_host():
    profile = hardware.probe(force=True)

    for key in ('cpu_cores', 'ram_total_bytes', 'ram_available_bytes',
                'disk_free_bytes', 'gpus', 'gpu_count', 'vram_total_bytes',
                'container_toolkit', 'gpu_usable_in_docker'):
        assert key in profile, f"probe() omitted {key}"

    assert profile['cpu_cores'] >= 1
    assert isinstance(profile['gpus'], list)
    assert profile['gpu_count'] == len(profile['gpus'])


def test_memory_reports_available_not_just_free():
    memory = hardware.memory()
    assert set(memory) == {'total', 'available'}
    if memory['total']:
        assert 0 <= memory['available'] <= memory['total']


def test_missing_binaries_are_not_an_error():
    """A host with no nvidia-smi is the normal case, not a failure."""
    assert hardware._run(['definitely-not-a-real-binary-xyz']) is None


def test_gpu_probe_returns_a_list_even_with_no_gpu():
    assert isinstance(hardware.gpus(), list)


def test_vram_total_is_zero_without_gpus():
    assert hardware.total_vram([]) == 0


def test_container_toolkit_probe_always_answers():
    toolkit = hardware.container_toolkit()
    assert set(toolkit) >= {'available', 'docker_runtimes', 'nvidia_runtime_registered'}
    assert isinstance(toolkit['available'], bool)


def test_gpu_usable_in_docker_requires_both_gpu_and_toolkit():
    """The derived fact that prevents the silent-CPU-fallback afternoon."""
    profile = hardware.probe(force=True)
    if not profile['gpus']:
        assert profile['gpu_usable_in_docker'] is False


def test_probe_is_cached_and_invalidatable():
    first = hardware.probe(force=True)
    assert hardware.probe() is first

    hardware.invalidate()
    assert hardware.probe() is not first


def test_capability_parsing_is_defensive():
    assert hardware._capability_at_least('10.0', 10.0) is True
    assert hardware._capability_at_least('9.0', 10.0) is False
    assert hardware._capability_at_least('', 10.0) is False
    assert hardware._capability_at_least(None, 10.0) is False


def test_disk_free_never_raises_on_a_bad_path():
    assert hardware.disk_free('/definitely/not/a/real/path/xyz') >= 0
