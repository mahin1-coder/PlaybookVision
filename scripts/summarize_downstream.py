"""Count unvalidated possession/role/clustering artifacts without pooling games."""

import argparse
import json
from collections import Counter
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--data", type=Path, required=True)
p.add_argument("--runs", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--partition", choices=["DEV", "EVAL"], required=True)
p.add_argument("--gt-only", action="store_true")
a = p.parse_args()
split = json.loads((a.data / "game-split.json").read_text())
meta = {r["name"]: r for r in json.loads((a.data / "basketball-metadata.json").read_text())}
rows = []
all_pos = []
excluded = Counter()
for row in split["sequences"]:
    if row["partition"] != a.partition or (a.gt_only and not row["gt_expected"]):
        continue
    root = a.runs / row["name"]
    required = ["possessions.json", "roles.json", "playbook/index.json"]
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        rows.append({**row, "status": "missing artifacts", "missing": missing})
        continue
    possessions = json.loads((root / "possessions.json").read_text())
    roles = json.loads((root / "roles.json").read_text())
    plays = json.loads((root / "playbook/index.json").read_text())
    fps = float(meta[row["name"]]["seqinfo"]["framerate"])
    for pos in possessions:
        all_pos.append(
            {
                "sequence": row["name"],
                "game": row["game"],
                **pos,
                "start_seconds": pos["start_frame"] / fps,
                "end_seconds_exclusive": (pos["end_frame"] + 1) / fps,
            }
        )
    excluded.update(r["reason"] for r in roles["excluded"])
    rows.append(
        {
            **row,
            "status": "complete",
            "possession_hypotheses": len(possessions),
            "role_complete_possessions": len(roles["included"]),
            "role_excluded": len(roles["excluded"]),
            "smoke_test_clusters": len(plays["clusters"]),
            "evidence_status": f"insufficient data ({len(roles['included'])} possessions)",
            "warning": "Short independent clips, unvalidated geometry-based possessions; clusters are a smoke test, not real plays.",
        }
    )
report = {
    "partition": a.partition,
    "runs": str(a.runs),
    "gt_only": a.gt_only,
    "sequences": len(rows),
    "complete_sequences": sum(r["status"] == "complete" for r in rows),
    "possession_hypotheses": len(all_pos),
    "role_complete_possessions": sum(r.get("role_complete_possessions", 0) for r in rows),
    "role_exclusion_reasons": dict(sorted(excluded.items())),
    "smoke_test_clusters": sum(r.get("smoke_test_clusters", 0) for r in rows),
    "warning": "No cross-game/team pooling; no possession or role GT; counts are not accuracy. Insufficient data for a real offensive playbook.",
    "per_sequence": rows,
    "possessions": all_pos,
}
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(report, indent=2) + "\n")
print(
    json.dumps(
        {k: v for k, v in report.items() if k not in ["per_sequence", "possessions"]}, indent=2
    )
)
