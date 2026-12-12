"""Export inspected failure witnesses; never invent court ground-truth points."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from playbookvision.render import CourtRenderer, annotate_broadcast, bgr, letterbox, text

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--runs", type=Path, required=True)
p.add_argument("--metrics", type=Path, required=True)
p.add_argument("--window", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--court-sequence", help="Choose a known zero-acceptance clip explicitly")
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
m = json.loads((a.metrics / "metrics.json").read_text())
failed = next(
    r
    for r in m["per_sequence"]
    if r["main_view_frames"]
    and r["accepted_main_frames"] == 0
    and (not a.court_sequence or r["name"] == a.court_sequence)
)
root = a.runs / failed["name"]
meta = json.loads((root / "run.json").read_text())
index = failed["frames"] // 2
cap = cv2.VideoCapture(meta["video"]["path"])
cap.set(cv2.CAP_PROP_POS_FRAMES, index)
ok, image = cap.read()
cap.release()
assert ok
tracking = pd.read_parquet(root / "tracking.parquet")
rows = tracking[tracking.frame == index]
assert not rows.valid_position.any()
colors = {
    name: bgr(color)
    for name, color in zip(
        meta["config"]["teams"]["names"], meta["config"]["teams"]["colors"], strict=True
    )
}
canvas = np.full((1080, 1920, 3), (26, 20, 14), np.uint8)
canvas[180:820, 44:928] = letterbox(annotate_broadcast(image, rows, colors), 884, 640)
canvas[180:820, 992:1876] = CourtRenderer(884, 640).draw(rows, colors)
text(canvas, "EVAL FAILURE: COURT CALIBRATION UNAVAILABLE", (44, 70), 1.05, (90, 185, 245), 2)
text(canvas, f"{failed['name']} | frame {index} | image tracks retained", (44, 930), 0.7)
text(canvas, "World positions remain invalid; no player dots are fabricated.", (44, 980), 0.7)
text(canvas, "NO ACCEPTED COURT PROJECTION", (1005, 300), 0.65, (90, 185, 245), 2)
no_court = a.out / "court_unavailable.png"
assert cv2.imwrite(str(no_court), canvas)
cap = cv2.VideoCapture(str(a.window / "review.mp4"))
images = []
for second in [4, 6]:
    cap.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
    ok, image = cap.read()
    assert ok
    images.append(image)
cap.release()
identity = a.out / "identity_fragmentation.png"
assert cv2.imwrite(str(identity), np.concatenate(images, axis=1))
run_root = a.runs.parent
base = run_root / "baseline-mps/v_-6Os86HzwCs_c001/diagnostics/court_overlay_000024.png"
overlay = json.loads((run_root / "round3/cohort-overlays/overlays.json").read_text())["overlays"][
    0
]["path"]
cases = [
    {
        "stage": "baseline court",
        "partition": "EVAL",
        "description": "A small internal residual coexists with a grossly misplaced template; this accepted baseline projection is not trustworthy.",
        "path": str(base),
    },
    {
        "stage": "selected court geometry",
        "partition": "EVAL",
        "description": "The accepted FIBA estimate is only coarse: the green NBA three-point arc visibly differs from the black FIBA marking. No labeled geometric accuracy is claimed.",
        "path": overlay,
    },
    {
        "stage": "selected court coverage",
        "partition": "EVAL",
        "description": "This held-out clip has no accepted court frames. Player image tracks continue while world coordinates remain invalid.",
        "path": str(no_court),
    },
    {
        "stage": "selected tracking",
        "partition": "EVAL",
        "description": "The inspected 4s/6s samples show GT3 changing from T3 to T21. This witness illustrates fragmentation; the full fixed 30-second window has 45 official switches.",
        "path": str(identity),
    },
    {
        "stage": "selected team assignment",
        "partition": "EVAL",
        "description": "Visible jersey-group mistakes and unmatched players remain in the fixed blind crop audit. Crop 37 remains unratable and was not replaced.",
        "path": str(run_root / "round3/team-audit/team_audit_2.png"),
    },
]
(a.out / "failures.json").write_text(json.dumps(cases, indent=2) + "\n")
print(
    json.dumps(
        {
            "court_failure_sequence": failed["name"],
            "court_failure_frame": index,
            "failure_manifest": str(a.out / "failures.json"),
        },
        indent=2,
    )
)
