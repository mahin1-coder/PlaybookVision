"""Check publishable source/history for heavyweight data and credential-shaped content.

Never emit matched secret text. This is a bounded pattern audit, not a guarantee
that every possible credential format or copyrighted asset has been detected.
"""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
patterns = {
    "github_token": re.compile(rb"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})"),
    "aws_access_id": re.compile(rb"AKIA[0-9A-Z]{16}"),
    "google_api_key": re.compile(rb"AIza[0-9A-Za-z_-]{30,}"),
    "openai_key": re.compile(rb"sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{40,}"),
    "private_key": re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
}
heavy = {".mp4", ".mov", ".parquet", ".pt", ".pth", ".onnx", ".npy", ".npz", ".zip", ".tar", ".gz"}
findings = []
objects = subprocess.check_output(["git", "rev-list", "--objects", "HEAD"], text=True).splitlines()
blobs = 0
for entry in objects:
    oid, _, name = entry.partition(" ")
    if not name:
        continue
    kind = subprocess.check_output(["git", "cat-file", "-t", oid], text=True).strip()
    if kind != "blob":
        continue
    blobs += 1
    data = subprocess.check_output(["git", "cat-file", "blob", oid])
    for label, pattern in patterns.items():
        if pattern.search(data):
            findings.append(
                {"scope": "reachable_history", "object": oid, "file": name, "pattern": label}
            )
    if Path(name).suffix.lower() in heavy or len(data) > 5_000_000:
        findings.append(
            {
                "scope": "reachable_history",
                "object": oid,
                "file": name,
                "kind": "heavy_asset",
                "bytes": len(data),
            }
        )
files = subprocess.check_output(["git", "ls-files", "-co", "--exclude-standard", "-z"]).split(b"\0")
source_hash = {}
for name in sorted(set(f for f in files if f)):
    path = Path(name.decode())
    if not path.is_file():
        continue
    data = path.read_bytes()
    source_hash[str(path)] = hashlib.sha256(data).hexdigest()
    for label, pattern in patterns.items():
        if pattern.search(data):
            findings.append({"scope": "working_tree", "file": str(path), "pattern": label})
    if path.suffix.lower() in heavy or len(data) > 5_000_000:
        findings.append(
            {"scope": "working_tree", "file": str(path), "kind": "heavy_asset", "bytes": len(data)}
        )
report = {
    "head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    "history_blobs_inspected": blobs,
    "working_files_inspected": len(source_hash),
    "source_files_sha256": source_hash,
    "findings": findings,
    "warning": "Pattern audit only; dataset/model/video files must remain excluded independently.",
}
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k: v for k, v in report.items() if k != "source_files_sha256"}, indent=2))
raise SystemExit(bool(findings))
