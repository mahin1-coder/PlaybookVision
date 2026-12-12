"""Record the four frozen trials without fabricating or re-selecting metrics."""

import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--root", type=Path, required=True)
a = p.parse_args()
r = a.root
trials = [
    dict(
        round=1,
        name="Classical geometry rejection checks",
        decision="REJECTED on DEV",
        reason="Accepted overlays remained grossly misaligned. No EVAL trial was run.",
        change="Inverse-pole and floor checks did not resolve Hough/template ambiguity.",
        evidence=[str(r / "round1-dev/decision.json")],
    ),
    dict(
        round=2,
        name="Published planar-grid calibration plus bounded propagation",
        decision="REJECTED standalone",
        reason="ID switches rose from 1087 to 1209. Better detection and lower invalid-projection acceptance did not satisfy the declared non-regression gate.",
        change="Train-only KaliCalib weights, fixed DEV evidence checks and floor-motion RANSAC propagation replace blind classical acceptance. No default/mean homography is substituted when calibration fails.",
        metrics=str(r / "metrics-round2-eval"),
        evidence=[str(r / "round2/decision.json"), str(r / "round2/eval-gate/gate.json")],
    ),
    dict(
        round=3,
        name="DEV-trained on-court detector and native-640 coupled pipeline",
        decision="ACCEPTED",
        reason="The coupled candidate improved all declared detection/tracking metrics and fixed-population visual-audit scores versus the original baseline. This does not isolate a causal improvement from court calibration alone.",
        change="YOLO11n was fine-tuned only on DEV boxes, with one separate DEV validation game. A DEV-only resolution probe selected native 640 inference; the earlier 1280 sweep was partial and was never evaluated on EVAL. Separate COCO ball detection and calibration abstention remain integration dependencies. Conditional team accuracy fell on a larger, different matched subset; end-to-end fixed-population accuracy improved.",
        metrics=str(r / "metrics-round3-native-eval"),
        evidence=[
            str(r / "round3/decision.json"),
            str(r / "round3/eval-gate/gate.json"),
            str(r / "round3/cohort-overlays/visual_review.json"),
        ],
    ),
    dict(
        round=4,
        name="Separate low-confidence association stream",
        decision="REJECTED and reverted",
        reason="Small DEV gains failed to generalize: EVAL HOTA, MOTA, IDF1, ID switches and end-to-end team accuracy regressed against round 3.",
        change="Preserved low-confidence observations for ByteTrack before the output cap while keeping primary detection evaluation unchanged. The implementation and regression witness remain archived; production defaults were restored to round 3.",
        metrics=str(r / "metrics-round4-eval"),
        reference=str(r / "metrics-round3-native-eval"),
        evidence=[str(r / "round4/decision.json"), str(r / "round4/eval-gate/gate.json")],
    ),
]
for trial in trials:
    for path in trial["evidence"]:
        assert Path(path).is_file(), path
out = r / "experiment-registry.json"
out.write_text(json.dumps(trials, indent=2) + "\n")
print(json.dumps(trials, indent=2))
