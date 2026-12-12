"""Recheck demo bytes, format, EVAL membership, and accepted-frame provenance."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import pandas as pd
from report_values import headline_lines, unscored_line

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--video", type=Path, required=True)
p.add_argument("--report", type=Path, required=True)
p.add_argument("--metrics", type=Path, required=True)
p.add_argument("--unscored", type=Path, required=True)
p.add_argument("--split", type=Path, required=True)
p.add_argument("--runs", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
meta = json.loads(a.video.with_suffix(".json").read_text())
m = json.loads((a.metrics / "metrics.json").read_text())
u = json.loads(a.unscored.read_text())
split = {r["name"]: r for r in json.loads(a.split.read_text())["sequences"]}
assert hashlib.sha256(a.video.read_bytes()).hexdigest() == meta["sha256"]
assert hashlib.sha256(a.report.read_bytes()).hexdigest() == meta["report_sha256"]
assert meta["closing_lines"] == headline_lines(m) + [unscored_line(u)]
assert all(line in a.report.read_text() for line in meta["closing_lines"])
assert meta["opening_card"] == "Broadcast footage in → player tracking + 2D court out"
assert meta["opening_seconds"] == 3
assert meta["credit"] == "Footage: SportsMOT (Cui et al., ICCV 2023), CC BY-NC 4.0"
checked = 0
for i, row in enumerate(meta["segments"]):
    assert split[row["name"]]["partition"] == "EVAL"
    assert row["seconds"] <= 10
    indexes = range(row["start_frame"], row["end_frame_exclusive"])
    h = pd.read_parquet(a.runs / row["name"] / "homographies.parquet").set_index("frame")
    f = pd.read_parquet(a.runs / row["name"] / "frames.parquet").set_index("frame")
    assert h.loc[indexes, "valid"].all() and f.loc[indexes, "main_view"].all()
    for other in meta["segments"][:i]:
        assert row["name"] != other["name"] or max(row["start_frame"], other["start_frame"]) >= min(
            row["end_frame_exclusive"], other["end_frame_exclusive"]
        )
    checked += len(indexes)
cap = cv2.VideoCapture(str(a.video))
width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
codec = "".join(chr((fourcc >> (8 * i)) & 255) for i in range(4))
assert (width, height) == (1920, 1080) and codec in {"avc1", "h264", "H264"}
decoded = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    assert frame.shape == (height, width, 3)
    decoded += 1
cap.release()
assert decoded == meta["video"]["frames"]
assert 45 <= decoded / fps <= 75
result = {
    "path": str(a.video),
    "sha256": meta["sha256"],
    "bytes": a.video.stat().st_size,
    "width": width,
    "height": height,
    "codec": codec,
    "fps": fps,
    "fully_decoded_frames": decoded,
    "duration_seconds": decoded / fps,
    "eval_only_segments": len(meta["segments"]),
    "accepted_source_frames_checked": checked,
    "maximum_broadcast_segment_seconds": max(r["seconds"] for r in meta["segments"]),
    "no_overlapping_intervals": True,
    "report_numbers_copied_exactly": True,
    "attribution_present_in_card_manifest": True,
    "warning": "Source-manifest checks do not replace the separately saved visual video inspection.",
}
a.out.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
