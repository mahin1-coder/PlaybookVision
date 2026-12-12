"""Export exact runtime-source patches for frozen experiments; no data or weights."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import shutil
import subprocess
from pathlib import Path


def source_files(root):
    paths = list((root / "src/playbookvision").rglob("*.py"))
    paths += list((root / "src/playbookvision").rglob("LICENSE*"))
    paths += [root / "pyproject.toml", root / "requirements-playbookvision.txt"]
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(paths) if p.is_file()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--snapshot", type=Path, action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    baseline = source_files(a.baseline)
    records = []
    for snapshot in a.snapshot:
        files = source_files(snapshot)
        pieces = []
        for name in sorted(set(baseline) | set(files)):
            old, new = baseline.get(name, b""), files.get(name, b"")
            if old == new:
                continue
            pieces.extend(
                difflib.unified_diff(
                    old.decode().splitlines(True),
                    new.decode().splitlines(True),
                    fromfile="a/" + name if name in baseline else "/dev/null",
                    tofile="b/" + name if name in files else "/dev/null",
                )
            )
        label = snapshot.name.removeprefix(".candidate-")
        patch = a.out / f"{label}.patch"
        patch.write_text("".join(pieces))
        # Prove git apply reproduces the frozen bytes, rather than shipping an
        # untested diff whose new/untracked files might be absent.
        verification = Path(".experiment-verify") / label
        if verification.exists():
            raise RuntimeError(f"Refusing to overwrite {verification}")
        verification.mkdir(parents=True)
        try:
            for name, blob in baseline.items():
                target = verification / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(blob)
            subprocess.run(
                ["git", "apply", "--directory", str(verification), str(patch)], check=True
            )
            rebuilt = source_files(verification)
            assert rebuilt == files, f"Source patch mismatch: {label}"
        finally:
            shutil.rmtree(verification)
        hashes = {name: hashlib.sha256(blob).hexdigest() for name, blob in files.items()}
        record = {
            "label": label,
            "baseline_commit": "4d91f4bd51d9402b646e7a42e9beb89ffc167092",
            "patch": str(patch),
            "patch_sha256": hashlib.sha256(patch.read_bytes()).hexdigest(),
            "source_files": hashes,
            "runtime_source_sha256": hashlib.sha256(
                json.dumps(hashes, sort_keys=True).encode()
            ).hexdigest(),
            "git_apply_reproduced_frozen_bytes": True,
        }
        (a.out / f"{label}.json").write_text(json.dumps(record, indent=2) + "\n")
        records.append({k: v for k, v in record.items() if k != "source_files"})
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
