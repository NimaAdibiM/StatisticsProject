"""Check the five raw NHANES XPT files against the packaged SHA-256 manifest.

This is a local transfer-integrity check, not proof of CDC provenance or
scientific validity. The preparation pipeline separately verifies recorded
CDC provenance and validates decoded data against codebooks.

Standard-library only, so it also works before installing dependencies.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_FILES = frozenset({'DEMO_L.xpt', 'SLQ_L.xpt', 'DPQ_L.xpt',
                            'OCQ_L.xpt', 'BMX_L.xpt'})
XPORT_PREFIX = b'HEADER RECORD*******LIBRARY HEADER RECORD!!!!!!!'
HEX_SHA256 = re.compile(r'[0-9a-fA-F]{64}\Z')


def _read_manifest(path: Path) -> dict[str, str]:
    """Reject malformed, duplicated, or unexpected checksum entries."""
    checks: dict[str, str] = {}
    for lineno, line in enumerate(path.read_text(encoding='ascii').splitlines(), 1):
        if not line.strip():
            continue
        pieces = line.split()
        if len(pieces) != 2:
            raise ValueError(f'manifest line {lineno}: expected SHA256 and filename')
        digest, name = pieces
        if not HEX_SHA256.fullmatch(digest):
            raise ValueError(f'manifest line {lineno}: invalid SHA-256 digest')
        if name in checks:
            raise ValueError(f'manifest line {lineno}: duplicate entry for {name}')
        checks[name] = digest.lower()
    if set(checks) != EXPECTED_FILES:
        missing = sorted(EXPECTED_FILES - set(checks))
        unexpected = sorted(set(checks) - EXPECTED_FILES)
        raise ValueError(f'manifest file set mismatch: missing={missing}, unexpected={unexpected}')
    return checks


def verify_files(root: Path) -> bool:
    """Print diagnostics and return whether all local input checks passed."""
    root = Path(root)
    manifest = root / 'data' / 'SHA256SUMS.txt'
    raw_dir = root / 'data' / 'raw'
    try:
        checks = _read_manifest(manifest)
    except (OSError, UnicodeError, ValueError) as exc:
        print(f'ERROR: invalid SHA-256 manifest: {exc}')
        print('DATA CHECK: FAILED')
        return False

    try:
        found = {p.name for p in raw_dir.iterdir() if p.suffix.lower() == '.xpt'}
    except OSError as exc:
        print(f'ERROR: cannot inspect raw data directory: {exc}')
        print('DATA CHECK: FAILED')
        return False

    ok = True
    if found != EXPECTED_FILES:
        print(f'ERROR: XPT file set mismatch: '
              f'missing={sorted(EXPECTED_FILES - found)}, '
              f'unexpected={sorted(found - EXPECTED_FILES)}')
        ok = False

    for name in sorted(EXPECTED_FILES):
        path = raw_dir / name
        if not path.is_file():
            print(f'ERROR {name}: missing or not a readable file')
            ok = False
            continue
        try:
            digest = hashlib.sha256()
            size = 0
            with path.open('rb') as stream:
                header = stream.read(80)
                digest.update(header)
                size += len(header)
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
                    size += len(chunk)
        except OSError as exc:
            print(f'ERROR {name}: unable to read entire file: {exc}')
            ok = False
            continue
        header_ok = header.startswith(XPORT_PREFIX)
        frame_ok = size >= 80 and size % 80 == 0
        hash_ok = digest.hexdigest() == checks[name]
        passed = header_ok and frame_ok and hash_ok
        print(f'{"OK" if passed else "ERROR"} {name} ({size:,} bytes)')
        if not header_ok:
            print('  - SAS XPORT header mismatch')
        if not frame_ok:
            print('  - invalid XPORT 80-byte record framing')
        if not hash_ok:
            print('  - SHA-256 mismatch')
        ok = ok and passed

    print('DATA CHECK: PASSED (local transfer integrity only)' if ok else 'DATA CHECK: FAILED')
    return ok


def main() -> int:
    return 0 if verify_files(ROOT) else 1


if __name__ == '__main__':
    sys.exit(main())
