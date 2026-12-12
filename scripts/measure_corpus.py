"""Wait for a complete GT cohort, measure twice, and require identical results."""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

from evaluate_sportsmot import evaluate

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--data", type=Path, required=True)
p.add_argument("--runs", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--partition", choices=["DEV", "EVAL"], required=True)
p.add_argument("--trackeval", type=Path, required=True)
p.add_argument("--wait", action="store_true")
a = p.parse_args()
rows = [
    r
    for r in json.loads((a.data / "game-split.json").read_text())["sequences"]
    if r["partition"] == a.partition and r["gt_expected"]
]
last = None
parse_failures = {}
while True:
    if shutil.disk_usage(Path.home()).free < 8_000_000_000:
        raise SystemExit("Host below 8 GB floor; no new measurement started")
    pending = []
    for r in rows:
        pth = a.runs / r["name"] / "corpus-status.json"
        try:
            status = json.loads(pth.read_text()) if pth.exists() else {}
            parse_failures.pop(str(pth), None)
        except (json.JSONDecodeError, FileNotFoundError):
            parse_failures[str(pth)] = parse_failures.get(str(pth), 0) + 1
            if parse_failures[str(pth)] >= 3:
                raise RuntimeError(
                    f"Status remained unreadable across three polls: {pth}"
                ) from None
            status = {}
        if status.get("status") not in ["complete", "failed"]:
            pending.append(r["name"])
    if not pending:
        break
    if not a.wait:
        raise SystemExit("Cohort incomplete: " + ",".join(pending))
    if pending != last:
        print("Waiting for", len(pending), a.partition, "sequences", flush=True)
        last = pending
    time.sleep(15)
a.out.mkdir(exist_ok=True, parents=True)
for run in [1, 2]:
    evaluate(a.data, a.runs, a.out, a.partition, a.trackeval)
    source = a.out / "metrics.json"
    shutil.copyfile(source, a.out / f"metrics-confirm-{run}.json")
one = (a.out / "metrics-confirm-1.json").read_bytes()
two = (a.out / "metrics-confirm-2.json").read_bytes()
assert one == two, "Metric reruns disagree; do not publish numbers"
report = {
    "partition": a.partition,
    "cohort_sequences": len(rows),
    "identical_metric_reruns": True,
    "metrics_sha256": hashlib.sha256(two).hexdigest(),
}
(a.out / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
print("VERIFIED", json.dumps(report), flush=True)
