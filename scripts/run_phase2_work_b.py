"""Analyze the locked NHANES project and publish the visually reviewed Phase 2 PDF."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))

from phase2.work_b import finalize,run


def main() -> int:
    command=argparse.ArgumentParser(description=__doc__)
    command.add_argument("--project-root",type=Path,default=ROOT)
    command.add_argument("--finalize",metavar="RUN_ID")
    command.add_argument("--review",type=Path)
    args=command.parse_args()
    root=args.project_root.resolve()
    if bool(args.finalize)!=bool(args.review):
        command.error("--finalize and --review must be supplied together")
    try:
        if args.finalize:
            print("SUCCESS",finalize(root,args.finalize,args.review.resolve()).relative_to(root).as_posix())
            return 0
        code,path=run(root,[sys.executable,*sys.orig_argv[1:]])
        print("FAIL" if code else "READY_FOR_VISUAL_REVIEW",path.relative_to(root).as_posix())
        return code
    except Exception as error:
        print(f"FAIL: {error}",file=sys.stderr)
        return 1


if __name__=="__main__":
    raise SystemExit(main())
