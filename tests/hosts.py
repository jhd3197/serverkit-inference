"""Host profiles shared by the advisor and planner tests.

Shaped exactly like ``hardware.probe()`` returns, so a change to that contract
breaks these fixtures rather than letting the tests drift away from reality.
"""
GIB = 1024 ** 3


def host(*, gpus=(), ram_available_gb=32, disk_free_gb=2000, toolkit=True):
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
