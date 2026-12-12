"""Confirm the fixed visual audit twice and run the declared complete EVAL gate."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from prepare_evidence import score

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--data", type=Path, required=True)
p.add_argument("--runs", type=Path, required=True)
p.add_argument("--metrics", type=Path, required=True)
p.add_argument("--reference", type=Path, required=True)
p.add_argument("--visual", type=Path, required=True)
p.add_argument("--reference-visual", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--wait", action="store_true")
a = p.parse_args()
proof = a.metrics / "verification.json"
while not proof.exists():
    if not a.wait:
        raise SystemExit("Metrics have not been confirmed")
    time.sleep(15)
a.out.mkdir(parents=True, exist_ok=True)
paths = []
for i in [1, 2]:
    score(SimpleNamespace(data=a.data, runs=a.runs, out=a.visual, partition="EVAL"))
    source = a.visual / (a.runs.name + "-visual-score.json")
    destination = a.out / f"visual-confirm-{i}.json"
    destination.write_bytes(source.read_bytes())
    paths.append(destination)
assert paths[0].read_bytes() == paths[1].read_bytes()
(a.out / "visual-verification.json").write_text(
    json.dumps(
        {
            "identical_metric_reruns": True,
            "sha256": hashlib.sha256(paths[1].read_bytes()).hexdigest(),
        },
        indent=2,
    )
    + "\n"
)
command = [
    sys.executable,
    "scripts/compare_variants.py",
    "--baseline",
    str(a.reference),
    "--candidate",
    str(a.metrics),
    "--baseline-visual",
    str(a.reference_visual),
    "--candidate-visual",
    str(paths[1]),
    "--out",
    str(a.out / "gate.json"),
]
subprocess.run(command, check=True)
