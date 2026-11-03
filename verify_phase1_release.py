from pathlib import Path
import sys, json, hashlib

def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

root = Path(__file__).resolve().parents[1]
manifest = json.loads((root / "PHASE1_RELEASE_MANIFEST.json").read_text(encoding="utf-8"))
issues = []
for item in manifest["files"]:
    path = root / item["path"]
    if not path.is_file() or digest(path) != item["sha256"] or path.stat().st_size != item["size"]:
        issues.append(item["path"])
print("FILES", len(manifest["files"]), "MISMATCHES", len(issues))
for issue in issues:
    print("MISMATCH", issue)
sys.exit(0 if not issues else 1)
