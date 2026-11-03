"""Check real installed preparation packages, especially native pyreadstat.

A module merely named pyreadstat must not pass without an installed distribution.
"""
import importlib
from importlib import metadata
import sys

PACKAGES = ('numpy', 'pandas', 'scipy', 'matplotlib', 'statsmodels', 'pyreadstat')


def main():
    failed = []
    for name in PACKAGES:
        try:
            module = importlib.import_module(name)
            if name == 'pyreadstat':
                                                                               
                actual_version = metadata.version('pyreadstat')
                if not callable(getattr(module, 'read_xport', None)):
                    raise RuntimeError('pyreadstat.read_xport is not available')
                if getattr(module, '__version__', actual_version) != actual_version:
                    raise RuntimeError('pyreadstat package/module version mismatch')
                print(f'OK {name}: {actual_version} (installed distribution)')
            else:
                print(f"OK {name}: {getattr(module, '__version__', 'installed')}")
        except Exception as exc:
            print(f'ERROR {name}: {exc}')
            failed.append(name)
    if failed:
        print('PACKAGE CHECK: FAILED')
        return 1
    print('PACKAGE CHECK: PASSED')
    return 0


if __name__ == '__main__':
    sys.exit(main())
