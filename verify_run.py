"""Verify recorded run provenance, report artifacts, and prepared outputs.

Default: require present code, inputs and software to match the historical run.
--archived-only: check historical report/output files without claiming current-code equivalence.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reproducibility import verify_run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--run-id', help='Default: selected latest.json run')
    p.add_argument('--archived-only', action='store_true', help='Check archived output integrity only, not current-code identity')
    args = p.parse_args()
    issues = verify_run(args.root, args.run_id, check_current=not args.archived_only)
    for issue in issues:
        print('FAIL:', issue)
    if issues:
        print(f'Run verification failed ({len(issues)} issue(s)).')
        return 1
    if args.archived_only:
        print('PASS: archived output bytes match recorded checksums; no claim about current code.')
    else:
        print('PASS: archived outputs, current code/config, inputs, and runtime versions match the recorded run.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
