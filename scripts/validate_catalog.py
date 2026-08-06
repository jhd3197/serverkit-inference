#!/usr/bin/env python3
"""Validate catalog/models.json. Exits non-zero on any error.

Dependency-free on purpose, like the serverkit-templates validator: a
contributor should be able to check their PR without installing anything.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend import catalog  # noqa: E402


def main() -> int:
    models = catalog.load(force=True)
    if not models:
        print('ERROR: catalog is empty or failed to parse')
        return 1

    errors = catalog.validate(models)
    if errors:
        print(f'{len(errors)} error(s) in catalog/models.json:')
        for error in errors:
            print(f'  - {error}')
        return 1

    print(f'catalog OK: {len(models)} models, '
          f'{sum(len(m["quants"]) for m in models)} quantizations')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
