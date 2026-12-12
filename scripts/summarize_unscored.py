"""Operational/coverage results for held-out clips without public GT; no accuracy."""

import argparse
import json
from pathlib import Path

import pandas as pd

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--data", type=Path, required=True)
p.add_argument("--runs", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
split = json.loads((a.data / "game-split.json").read_text())
meta = {r["name"]: r for r in json.loads((a.data / "basketball-metadata.json").read_text())}
rows = []
for row in split["sequences"]:
    if row["partition"] != "EVAL" or row["gt_expected"]:
        continue
    root = a.runs / row["name"]
    n = int(meta[row["name"]]["seqinfo"]["seqlength"])
    status = (
        json.loads((root / "corpus-status.json").read_text())
        if (root / "corpus-status.json").exists()
        else {"status": "missing"}
    )
    main = accepted = detected = tracked = 0
    if (root / "frames.parquet").exists():
        frames = pd.read_parquet(root / "frames.parquet")
        main = int(frames.main_view.sum())
        if (root / "homographies.parquet").exists():
            h = pd.read_parquet(root / "homographies.parquet")
            accepted = int(
                frames.set_index("frame")
                .main_view.reindex(h.frame, fill_value=False)
                .to_numpy()
                .astype(bool)[h.valid.to_numpy().astype(bool)]
                .sum()
            )
    for name, key in [("detections.parquet", "detected"), ("tracks.parquet", "tracked")]:
        if (root / name).exists():
            t = pd.read_parquet(root / name)
            count = int((t.kind == "player").sum())
            if key == "detected":
                detected = count
            else:
                tracked = count
    rows.append(
        {
            **row,
            "frames": n,
            "status": status["status"],
            "main_view_frames": main,
            "accepted_main_frames": accepted,
            "primary_player_detections": detected,
            "player_track_rows": tracked,
            "court_acceptance_percent_of_main": 100 * accepted / main if main else None,
            "tracking_accuracy": "unavailable: no public GT",
        }
    )
frames = sum(r["frames"] for r in rows)
main = sum(r["main_view_frames"] for r in rows)
accepted = sum(r["accepted_main_frames"] for r in rows)
report = {
    "partition": "EVAL_UNSCORED",
    "clips": len(rows),
    "games": len({r["game"] for r in rows}),
    "source_frames": frames,
    "completed": sum(r["status"] == "complete" for r in rows),
    "failed": sum(r["status"] == "failed" for r in rows),
    "missing": sum(r["status"] not in ["complete", "failed"] for r in rows),
    "main_view_percent": 100 * main / frames if frames else None,
    "accepted_homography_percent_of_main": 100 * accepted / main if main else None,
    "detection_precision_recall": "unavailable: no public GT",
    "HOTA_MOTA_IDF1_IDSW": "unavailable: no public GT",
    "warning": "Extra held-out-game operational checks only. Acceptance is not accuracy. These clips are not included in the GT-backed headline scores.",
    "runs": str(a.runs),
    "per_sequence": rows,
}
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k: v for k, v in report.items() if k != "per_sequence"}, indent=2))
