"""Apply the declared no-regression gate to complete, twice-confirmed EVAL results."""

import argparse
import hashlib
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--baseline", type=Path, required=True)
p.add_argument("--candidate", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--baseline-visual", type=Path)
p.add_argument("--candidate-visual", type=Path)
a = p.parse_args()
if bool(a.baseline_visual) != bool(a.candidate_visual):
    p.error("Provide both visual score files together")


def read(root):
    data = json.loads((root / "metrics.json").read_text())
    verified = json.loads((root / "verification.json").read_text())
    assert data["partition"] == "EVAL" and not data.get("development_subset")
    assert verified["identical_metric_reruns"]
    assert (
        hashlib.sha256((root / "metrics.json").read_bytes()).hexdigest()
        == verified["metrics_sha256"]
    )
    assert all(r["pipeline_status"] in ["complete", "failed"] for r in data["per_sequence"])
    return data


base, new = read(a.baseline), read(a.candidate)
assert [(r["name"], r["frames"]) for r in base["per_sequence"]] == [
    (r["name"], r["frames"]) for r in new["per_sequence"]
]
checks = []
for key in ["detection_precision_iou_05", "detection_recall_iou_05"]:
    x, y = base[key], new[key]
    checks.append(
        {
            "metric": key,
            "before": x,
            "after": y,
            "direction": "higher",
            "non_regression": y is not None and (x is None or y >= x - 1e-9),
            "strict_improvement": y is not None and (x is None or y > x + 1e-9),
        }
    )
for key in ["HOTA", "MOTA", "IDF1", "ID_switches"]:
    x, y = base["tracking"][key], new["tracking"][key]
    higher = key != "ID_switches"
    checks.append(
        {
            "metric": key,
            "before": x,
            "after": y,
            "direction": "higher" if higher else "lower",
            "non_regression": y >= x - 1e-9 if higher else y <= x,
            "strict_improvement": y > x + 1e-9 if higher else y < x,
        }
    )
checks.append(
    {
        "metric": "pipeline_failures",
        "before": sum(r["pipeline_status"] == "failed" for r in base["per_sequence"]),
        "after": sum(r["pipeline_status"] == "failed" for r in new["per_sequence"]),
        "direction": "lower",
    }
)
checks[-1].update(
    non_regression=checks[-1]["after"] <= checks[-1]["before"], strict_improvement=False
)
if a.baseline_visual:
    base_visual = json.loads(a.baseline_visual.read_text())
    new_visual = json.loads(a.candidate_visual.read_text())
    assert [(r["sequence"], r["frame"], r["gt_id"]) for r in base_visual["team_checks"]] == [
        (r["sequence"], r["frame"], r["gt_id"]) for r in new_visual["team_checks"]
    ]
    assert base_visual["team_labeled"] == new_visual["team_labeled"]
    for key in ["team_accuracy_including_unmatched_as_wrong", "shot_correct"]:
        x, y = base_visual[key], new_visual[key]
        checks.append(
            {
                "metric": key,
                "before": x,
                "after": y,
                "direction": "higher",
                "non_regression": y >= x - 1e-9,
                "strict_improvement": y > x + 1e-9,
            }
        )
report = {
    "baseline": str(a.baseline),
    "candidate": str(a.candidate),
    "partition": "EVAL",
    "checks": checks,
    "numeric_gate_passed": all(r["non_regression"] for r in checks)
    and any(r["strict_improvement"] for r in checks),
    "court_coverage_before": base["accepted_homography_percent_of_main"],
    "court_coverage_after": new["accepted_homography_percent_of_main"],
    "inverse_horizon_violations_before": base["accepted_with_inverse_horizon_inside_court"],
    "inverse_horizon_violations_after": new["accepted_with_inverse_horizon_inside_court"],
    "warning": "Court acceptance is not an accuracy target. Explicitly report coverage costs of rejecting visibly invalid estimates. A numeric pass alone does not accept a fix: inspect visual evidence and the fixed team-crop audit as well.",
}
a.out.parent.mkdir(exist_ok=True, parents=True)
a.out.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
