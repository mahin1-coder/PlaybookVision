"""Render the baseline diagnosis from twice-confirmed metrics and saved visual labels."""

import argparse
import hashlib
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--data", type=Path, required=True)
p.add_argument("--runs", type=Path, required=True)
p.add_argument("--metrics", type=Path, required=True)
p.add_argument("--visual", type=Path, required=True)
p.add_argument("--lines", type=Path, required=True)
p.add_argument("--window", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()


def read(path):
    return json.loads(path.read_text())


m = read(a.metrics / "metrics.json")
v = read(a.metrics / "verification.json")
assert v["identical_metric_reruns"]
assert hashlib.sha256((a.metrics / "metrics.json").read_bytes()).hexdigest() == v["metrics_sha256"]
s = read(a.visual / (a.runs.name + "-visual-score.json"))
lines = read(a.lines)
w = read(a.window / "metrics.json")
assert (a.window / "metrics-confirm-1.json").read_bytes() == (
    a.window / "metrics.json"
).read_bytes()
meta = {r["name"]: r for r in read(a.data / "basketball-metadata.json")}
rows = []
for r in m["per_sequence"]:
    folder = a.runs / r["name"]
    fps = float(meta[r["name"]]["seqinfo"]["framerate"])
    path = folder / "possessions.json"
    if not path.exists():
        rows.append({"sequence": r["name"], "status": "missing possession artifact"})
        continue
    for pos in read(path):
        rows.append(
            {
                "sequence": r["name"],
                "id": pos["id"],
                "start_frame": pos["start_frame"],
                "end_frame_inclusive": pos["end_frame"],
                "start_seconds": pos["start_frame"] / fps,
                "end_seconds_exclusive": (pos["end_frame"] + 1) / fps,
                "offense_team": pos["offense_team"],
                "end_reason": pos["end_reason"],
            }
        )
tracked = 0
for r in m["per_sequence"]:
    tracked += r["tracked_player_boxes"]


def percent(x):
    return "unavailable" if x is None else f"{x:.2f}%"


def num(x):
    return "unavailable" if x is None else f"{x:.4f}"


metric = m["tracking"]
text = [
    "# Real-footage baseline diagnosis",
    "",
    "The baseline runs, but its court coordinates are not trustworthy. Visual inspection found severely misplaced court templates despite small internal fit residuals. Generic person detection includes referees and spectators, and identities fragment. The playbook output is a smoke test, not a recovered tactical playbook.",
    "",
    "## Scope and evidence",
    "",
    f"EVAL only: {m['sequences']} GT-backed clips, {m['games']} held-out games, {m['frames']} source frames. Games were split before experiments (seed 42). Every source frame is scored; missing predictions remain false negatives. GT-backed EVAL consists of FIBA/college broadcasts, not an NBA benchmark. Other official-test clips have no public GT and are not in these metrics.",
    "",
    f"Frozen baseline: original stage-8 source `4d91f4bd51d9402b646e7a42e9beb89ffc167092`, MPS inference. Metric reruns are byte-identical; SHA-256 `{v['metrics_sha256']}`. CPU is supported but these corpus results used MPS. No CUDA hardware was available.",
    "",
    f"Metric files: `{a.metrics}`. Detailed definitions: `docs/REAL_EVALUATION.md`. Raw data and all large evidence stay on the external drive.",
    "",
    "## Shots",
    "",
    f"Main view: {percent(m['main_view_percent'])} of all EVAL frames. Fixed blind spot check: {s['shot_correct']}/{s['shot_labeled']} correct. All visually sampled frames were main view, so this sample does not validate rejection of crowds, replays or close-ups.",
    "",
    f"Contact sheet: `{a.visual / 'shot_sheet_20.jpg'}`. Labels and predictions: `{a.visual / (a.runs.name + '-visual-score.json')}`.",
    "",
    "Misclassifications: " + ("none in this sample." if not s["shot_misclassifications"] else ""),
]
for r in s["shot_misclassifications"]:
    text.append(
        f"- `{r['sequence']}` frame {r['frame']}: predicted main={r['predicted_main_view']}, visually main={r['visual_main_view']}."
    )
text += [
    "",
    "## Court registration",
    "",
    f"Accepted homographies: {percent(m['accepted_homography_percent_of_main'])} of main-view frames. Median internal fit/propagation residual: {num(m['median_internal_fit_residual_ft'])} template feet. Accepted matrices with an inverse projective horizon inside the court rectangle: {m['accepted_with_inverse_horizon_inside_court']}. **Acceptance and small internal residuals are not court accuracy.**",
    "",
    f"Independent Hough-intersection consistency diagnostic: {lines['sampled_accepted_frames']} sampled accepted frames, {lines['detected_intersections']} detected intersections, {lines['automatic_matches']} automatic matches within the fixed 30-pixel gate (at width 640). Conditional median residual: {num(lines['median_intersection_residual_pixels_at_width_640'])} pixels / {num(lines['median_intersection_residual_template_feet'])} template feet. This unlabeled nearest-template diagnostic has uncertain correspondences and selection bias; no true court reprojection accuracy can be reported without independent court labels.",
    "",
    f"Diagnostic JSON: `{a.lines}`. The ten first-EVAL overlays below were opened and reviewed; all showed gross misalignment. Review: `{a.runs / 'v_-6Os86HzwCs_c001/diagnostics/court_overlay_review.json'}`.",
    "",
]
diag = read(a.runs / "v_-6Os86HzwCs_c001/diagnostics/summary.json")
for r in diag["overlays"]:
    text.append(f"- {r['seconds']:.2f}s, frame {r['frame']}: `{r['path']}`")
text += [
    "",
    "Manual calibration was not performed: the later instruction explicitly prohibits self-created court labels/manual clicks. A published-model plus propagation candidate is being evaluated instead. An unlabeled, DEV-only 200-frame pool and instructions have been prepared for future independent annotation; see NEEDS_HUMAN.md.",
    "",
    "## Detection and tracking",
    "",
    f"Detection at IoU 0.5: precision {percent(100 * m['detection_precision_iou_05'])}, recall {percent(100 * m['detection_recall_iou_05'])}; {m['true_positives']} matches, {m['unmatched_detections']} unmatched detections, {m['false_negatives']} missed GT boxes. Average player detections per source frame: {m['average_player_detections_per_source_frame']:.3f}. Average retained player-track rows per source frame: {tracked / m['frames']:.3f}.",
    "",
    f"Official TrackEval: HOTA {metric['HOTA']:.2f}, MOTA {metric['MOTA']:.2f}, IDF1 {metric['IDF1']:.2f}, ID switches {metric['ID_switches']}. Scores use the full GT-backed EVAL cohort. Unmatched detections are the requested referee/off-court proxy; they also include duplicates/localization errors, so they are not a pure referee count.",
    "",
    f"Fixed 30-second EVAL window (`v_-6Os86HzwCs_c001`, frames 0–749): official ID switches {w['tracking']['ID_switches']}. Saved video: `{a.window / 'review.mp4'}`. The video was visually reviewed throughout the window: T1/T8 are referees at 2.04s, T3 is sideline staff, T14 is off court. Visible fragmentation examples: GT3 T22→T31 (frames 151→201), GT5 T4→T38 (151→251), GT9 T12→T30→T61 (151→301→501). These are examples, not a manual count of every official switch. Review: `{a.window / 'visual_review.json'}`.",
    "",
    "## Team assignment",
    "",
    f"Fixed 50 random GT-player crops: {s['team_unratable']} unratable; {s['team_correct_including_unmatched_as_wrong']}/{s['team_labeled']} correct on ratable crops, counting unmatched tracks as wrong ({percent(100 * s['team_accuracy_including_unmatched_as_wrong'])}). Conditional on a matched track: {s['team_matched_tracks']} crops, accuracy {percent(100 * s['team_conditional_accuracy_on_matched'])}. Strict all-50 rate with the unratable crop counted wrong: {percent(100 * s['team_accuracy_all_samples_unratable_as_wrong'])}.",
    "",
    f"Contact sheets: `{a.visual / 'team_crops_1.jpg'}`, `{a.visual / 'team_crops_2.jpg'}`. All crops were inspected. Crop 37 was too occluded to rate and was retained. Labels mean anonymous light/dark jersey groups, not verified named home/away teams. Mapping was fixed before candidate scoring; no per-clip label permutation is optimized against EVAL.",
    "",
    "## Possession hypotheses",
    "",
    "These are unvalidated geometry-based hypotheses. Bad court alignment, team errors, and ID switches can create false boundaries. Timestamps are local to each source clip; end times are exclusive. Anonymous Home/Away identities are not shared across games.",
    "",
    "| Clip | Possession | Time (s) | Frames (inclusive) | Offense | End reason |",
    "|---|---|---:|---:|---|---|",
]
for r in rows:
    if "id" not in r:
        text.append(f"| {r['sequence']} | missing artifact | — | — | — | — |")
    else:
        text.append(
            f"| {r['sequence']} | {r['id']} | {r['start_seconds']:.2f}–{r['end_seconds_exclusive']:.2f} | {r['start_frame']}–{r['end_frame_inclusive']} | {r['offense_team']} | {r['end_reason']} |"
        )
text += [
    "",
    "## Highest-impact problems",
    "",
    "1. **Court geometry:** accepted but visibly wrong homographies invalidate metric positions, possession direction, roles and diagrams. Low fitting residuals concealed semantic misregistration.",
    "2. **Player discrimination:** generic person detection admits referees/spectators and misses on-court players. A ten-track cap cannot repair that input.",
    "3. **Identity continuity and insufficient tactical evidence:** fragmentation undermines five-player trajectories; short clips and unlabeled possessions cannot establish recurring real plays.",
    "",
    f"Detailed possession index: `{a.out.parent / 'baseline-possessions.json'}`. No thresholds were adjusted using EVAL. Candidate results belong in FINAL_REPORT.md after the fixed no-regression gate.",
    "",
]
a.out.parent.mkdir(exist_ok=True, parents=True)
(a.out.parent / "baseline-possessions.json").write_text(json.dumps(rows, indent=2) + "\n")
a.out.write_text("\n".join(text))
print(
    json.dumps(
        {
            "report": str(a.out),
            "sha256": hashlib.sha256(a.out.read_bytes()).hexdigest(),
            "possession_hypotheses": sum("id" in r for r in rows),
        }
    )
)
