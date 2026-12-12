"""Freeze package sources for experiments so edits cannot change a running cohort."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--evidence", type=Path, required=True)
a = p.parse_args()
if a.out.exists():
    raise SystemExit("Refusing to overwrite a source snapshot")
a.out.mkdir(parents=True)
shutil.copytree("src", a.out / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
for f in ["pyproject.toml", "requirements-playbookvision.txt"]:
    shutil.copy2(f, a.out / f)
files = {
    str(f.relative_to(a.out)): hashlib.sha256(f.read_bytes()).hexdigest()
    for f in sorted(a.out.rglob("*"))
    if f.is_file()
}
manifest = {
    "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    "snapshot": str(a.out.resolve()),
    "files": files,
    "content_sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
}
a.evidence.mkdir(exist_ok=True, parents=True)
(a.evidence / "source-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
(a.evidence / "source.patch").write_bytes(
    subprocess.check_output(["git", "diff", "HEAD", "--", "src", "pyproject.toml"])
)
print(manifest["content_sha256"])
