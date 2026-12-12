"""Publish only small aggregate evidence and a media delivery index in the repo."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--root", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
r = a.root
a.out.mkdir(parents=True, exist_ok=True)
checks = ["final-report", "linkedin-verification", "experiment-registry"]
for stem in checks:
    assert (r / f"{stem}-confirm1.log").read_bytes() == (r / f"{stem}-confirm2.log").read_bytes()
v = json.loads((r / "linkedin-verification.json").read_text())
review = json.loads((r / "linkedin-visual-review.json").read_text())
assert review["sha256"] == v["sha256"]
assert hashlib.sha256((r / "demo_DRAFT.mp4").read_bytes()).hexdigest() == v["sha256"]
for kind in ["baseline", "round2", "round3-native", "round4"]:
    src = r / f"metrics-{kind}-eval"
    proof = json.loads((src / "verification.json").read_text())
    assert proof["identical_metric_reruns"]
    assert (
        hashlib.sha256((src / "metrics.json").read_bytes()).hexdigest() == proof["metrics_sha256"]
    )
    for name in ["metrics.json", "verification.json"]:
        shutil.copy2(src / name, a.out / f"{kind}-{name}")
for name in [
    "linkedin-verification.json",
    "linkedin-visual-review.json",
    "wheel-verification.json",
    "best-unscored-summary.json",
    "best-downstream.json",
]:
    shutil.copy2(r / name, a.out / name)
text = [
    "# Media delivery and verification",
    "",
    f"LinkedIn video: `{r / 'linkedin.mp4'}`.",
    f"Draft demo: `{r / 'demo_DRAFT.mp4'}` (byte-identical research showcase).",
    "Ready-to-paste text: LINKEDIN_POST.md. Nothing has been posted to LinkedIn.",
    "",
    f"Format: {v['width']} × {v['height']}, H.264, {v['fps']:.0f} fps, {v['duration_seconds']:.3f} seconds, no audio.",
    f"Size: {v['bytes']} bytes. SHA-256: `{v['sha256']}`.",
    f"Both verification passes fully decoded {v['fully_decoded_frames']} frames. The manifest checks {v['eval_only_segments']} disjoint EVAL intervals, each at most {v['maximum_broadcast_segment_seconds']:.0f} seconds, and {v['accepted_source_frames_checked']} accepted source frames.",
    "",
    "The requested opening, exact report headlines and SportsMOT credit are checked against the saved manifest. Native video inspection also reviewed all overview pages, a denser movement window and the readable closing card. See linkedin-visual-review.json for visible failures. The selected footage does not represent average court coverage.",
    "",
    "No SportsMOT source frames, GT files, or video are redistributed in Git. Aggregate evaluation JSON and the small verification records are included so report numbers remain inspectable. Full heavy evidence and the 200-frame unlabeled DEV annotation pool remain external.",
    "",
]
(a.out / "MEDIA.md").write_text("\n".join(text))
print(
    json.dumps(
        {
            "video_sha256": v["sha256"],
            "media_index_sha256": hashlib.sha256((a.out / "MEDIA.md").read_bytes()).hexdigest(),
        },
        indent=2,
    )
)
