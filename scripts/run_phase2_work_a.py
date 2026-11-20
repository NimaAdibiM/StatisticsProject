"""Run Work A against the locked Phase 1 tree."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phase2.work_a import run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT,
                        help="Root containing the complete StatisticsProject (default: this script's project)")
    args = parser.parse_args()
    root = args.project_root.resolve()
    if not root.is_dir():
        parser.error(f"Project root does not exist: {root}")
    code, report = run(root, [sys.executable, *sys.orig_argv[1:]])
    print(f"{'SUCCESS' if code == 0 else 'FAIL'} {report.relative_to(root).as_posix()}")
    if code:
        print(f"See {report / 'RUN_LOG.txt'}", file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
