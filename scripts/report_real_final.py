"""Build the final report and ready-to-paste post from confirmed artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from report_values import headline_lines, unscored_line


def read(path):
    return json.loads(Path(path).read_text())


def confirmed(folder):
    folder = Path(folder)
    metric = folder / "metrics.json"
    proof = read(folder / "verification.json")
    assert proof["identical_metric_reruns"]
    assert hashlib.sha256(metric.read_bytes()).hexdigest() == proof["metrics_sha256"]
    assert (folder / "metrics-confirm-1.json").read_bytes() == (
        folder / "metrics-confirm-2.json"
    ).read_bytes()
    return read(metric)


def comparison_rows(before, after):
    for label, key in [
        ("Detection precision", "detection_precision_iou_05"),
        ("Detection recall", "detection_recall_iou_05"),
    ]:
        yield f"| {label} @ IoU 0.5 | {100 * before[key]:.2f}% | {100 * after[key]:.2f}% |"
    for key in ["HOTA", "MOTA", "IDF1", "ID_switches"]:
        x, y = before["tracking"][key], after["tracking"][key]
        yield f"| {key.replace('_', ' ')} | {x if key == 'ID_switches' else f'{x:.2f}'} | {y if key == 'ID_switches' else f'{y:.2f}'} |"
    yield f"| Court acceptance / main-view frames (not accuracy) | {before['accepted_homography_percent_of_main']:.2f}% | {after['accepted_homography_percent_of_main']:.2f}% |"
    yield f"| Accepted matrices with inverse horizon inside court | {before['accepted_with_inverse_horizon_inside_court']} | {after['accepted_with_inverse_horizon_inside_court']} |"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--best", type=Path, required=True)
    p.add_argument("--visual", type=Path, required=True)
    p.add_argument("--downstream", type=Path, required=True)
    p.add_argument("--lines", type=Path, required=True)
    p.add_argument("--experiments", type=Path, required=True)
    p.add_argument("--generalization", type=Path, required=True)
    p.add_argument("--failures", type=Path, required=True)
    p.add_argument("--window", type=Path, required=True)
    p.add_argument("--unscored", type=Path, required=True)
    p.add_argument("--test-log", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repository", default="https://github.com/mahin1-coder/PlaybookVision")
    a = p.parse_args()
    base, best = confirmed(a.baseline), confirmed(a.best)
    visual, down, lines, experiments, general, failures = map(
        read, [a.visual, a.downstream, a.lines, a.experiments, a.generalization, a.failures]
    )
    assert best["partition"] == "EVAL" and not best["development_subset"]
    assert [(r["name"], r["frames"]) for r in base["per_sequence"]] == [
        (r["name"], r["frames"]) for r in best["per_sequence"]
    ]
    tests = a.test_log.read_text()
    match = re.search(r"(\d+) passed", tests)
    assert match and "FAILED " not in tests
    window = read(a.window / "metrics.json")
    assert (a.window / "metrics.json").read_bytes() == (
        a.window / "metrics-confirm-1.json"
    ).read_bytes()
    window_review = read(a.window / "visual_review.json")
    unscored = read(a.unscored)
    headlines = headline_lines(best)
    t = best["tracking"]
    text = [
        "# PlaybookVision — real-footage final report",
        "",
        f"PlaybookVision runs MP4/MOV broadcasts without per-video setup and retains image-space tracking when calibration is unavailable. Automatic court registration remains the main failure: {best['accepted_homography_percent_of_main']:.2f}% acceptance on scored EVAL and {unscored['accepted_homography_percent_of_main']:.2f}% on {unscored['clips']} additional held-out clips. This research release does not yet deliver reliable 2D reconstruction on arbitrary broadcasts or a real offensive playbook. The DRAFT showcase uses selected accepted intervals; its footage is not representative of average court coverage.",
        "",
        *headlines,
        unscored_line(unscored),
        "",
        f"Source repository: {a.repository}. The footage and large artifacts stay on the external drive; dataset content is not redistributed in Git. LinkedIn video: `/Volumes/Untitled/playbookvision-data/runs/real-01/linkedin.mp4`; draft demo: `/Volumes/Untitled/playbookvision-data/runs/real-01/demo_DRAFT.mp4`.",
        "",
        "## Scope and measurement discipline",
        "",
        f"The fixed seed-42 split groups entire video IDs, not adjacent clips. All {best['frames']} frames of all {best['sequences']} publicly GT-backed EVAL clips are scored, including missing predictions. These clips represent {best['games']} games, covering FIBA/college footage rather than an NBA accuracy benchmark. The broader dataset contains 80 basketball clips / 18 games; 50 official-test clips have no public GT. The download, hashes and exact split are in INPUT.md and SPLIT.md.",
        "",
        "The player detector is trained only on published DEV boxes. Internal weight selection uses a separate DEV game; input-size selection uses DEV only. No court labels were invented or clicked. Published pretrained models can have unknown training overlap with the underlying broadcasts; game holdout here is a holdout from our own training/tuning, not a proof of globally disjoint pretraining. No external-dataset generalization claim is made. EVAL is reused for the declared keep/reject gate across the reported trials; these are validation estimates, not a separate untouched final test.",
        "",
        f"Official TrackEval revision: `12c8791b303e0a0b50f753af204249e622d0281a`. HOTA is averaged over its standard 19 localization thresholds; MOTA/IDF1 use the official implementation. Detection precision/recall use one-to-one matching at IoU 0.5, not mAP. Metrics were recomputed twice from saved predictions and matched exactly. Best metric SHA-256: `{hashlib.sha256((a.best / 'metrics.json').read_bytes()).hexdigest()}`. Inference used Apple MPS; CPU compatibility is tested separately. CUDA is implemented but was not hardware-tested.",
        "",
        "## Baseline → selected version",
        "",
        "| Metric | Immutable baseline | Selected version |",
        "|---|---:|---:|",
        *comparison_rows(base, best),
        "",
        "Lower court acceptance can reflect deliberate rejection of bad estimates. The baseline accepted many visibly invalid matrices; acceptance alone is not an accuracy target. The selection gate checks detection/tracking and fixed visual-audit non-regression, then inspects court evidence. It does not reward a high count of invalid projections.",
        "",
        "## Fix rounds and rejected attempts",
        "",
    ]
    for trial in experiments:
        text += [
            f"### Round {trial['round']}: {trial['name']}",
            "",
            f"**{trial['decision']}** — {trial['reason']}",
            "",
            trial.get("change", ""),
            "",
        ]
        if trial.get("metrics"):
            m = confirmed(trial["metrics"])
            reference = confirmed(trial.get("reference", str(a.baseline)))
            text += [
                "| EVAL metric | Before | Candidate |",
                "|---|---:|---:|",
                *comparison_rows(reference, m),
                "",
            ]
        for path in trial.get("evidence", []):
            text.append(f"- Evidence: `{path}`")
        text.append("")
    text += [
        "## Stage diagnosis on EVAL",
        "",
        f"**Shots:** {best['main_view_percent']:.2f}% of source frames classified as main view. Blind sample: {visual['shot_correct']}/{visual['shot_labeled']} correct. All sampled images were main views, so this does not establish close-up/replay/crowd rejection accuracy. Misclassifications in the fixed sample: {len(visual['shot_misclassifications'])}. Contact sheet: `/Volumes/Untitled/playbookvision-data/runs/real-01/visual-eval/shot_sheet_20.jpg`.",
        "",
        f"**Court:** {best['accepted_homography_percent_of_main']:.2f}% of main-view frames accepted. Median internal fit/propagation residual: {best['median_internal_fit_residual_ft'] if best['median_internal_fit_residual_ft'] is not None else 'unavailable'} template feet. This is not independent court accuracy. Hough-intersection consistency: {lines['sampled_accepted_frames']} sampled accepted frames, {lines['automatic_matches']} automatic gated matches; conditional median {lines['median_intersection_residual_pixels_at_width_640']} pixels at width 640 / {lines['median_intersection_residual_template_feet']} template feet. The correspondences are unlabeled, may extrapolate visible Hough segments, and are conditional on a 30-pixel match gate. No true court-coordinate reprojection accuracy is available.",
        "",
        f"**Detection/tracking:** {best['average_player_detections_per_source_frame']:.3f} primary player detections per source frame; {best['unmatched_detections']} unmatched detections and {best['false_negatives']} missed GT boxes. GT-unmatched detections proxy referee/off-court false positives but also include duplicates/localization errors. Primary detection metrics use the declared 0.25 threshold. The selected version uses primary player detections for association; the separate low-confidence repair was rejected. Every emitted track, including short interpolated gaps, is scored by TrackEval. A ten-player output cap does not prove that all ten are actual players.",
        "",
        f"**Teams:** fixed 50 GT-player crops, {visual['team_unratable']} unratable. Ratable end-to-end result: {visual['team_correct_including_unmatched_as_wrong']}/{visual['team_labeled']} = {100 * visual['team_accuracy_including_unmatched_as_wrong']:.2f}% (unmatched tracks count wrong). Matched-track-only result: {100 * visual['team_conditional_accuracy_on_matched']:.2f}% on {visual['team_matched_tracks']} crops. Strict all-50 result, counting the unratable crop wrong: {100 * visual['team_accuracy_all_samples_unratable_as_wrong']:.2f}%. The baseline conditional score was 90.00% on only 30 matched crops; the selected conditional score is lower on a different, larger matched subset. The declared gate uses the fixed-population end-to-end score, which improved from 27/49 to 37/49. This does not establish a better color classifier in isolation. These are visually reviewed anonymous light/dark jersey groups, not roster/team-name accuracy. Crop 37 was occluded and retained rather than replaced. Contact sheets: `/Volumes/Untitled/playbookvision-data/runs/real-01/visual-eval/team_crops_1.jpg` and `team_crops_2.jpg`.",
        "",
        f"**Possessions/roles:** {down['possession_hypotheses']} unvalidated possession hypotheses; {down['role_complete_possessions']} usable five-role tensors; exclusions: `{json.dumps(down['role_exclusion_reasons'], sort_keys=True)}`. There are no possession/role labels, so counts are not accuracy.",
        "",
        f"**Clustering:** insufficient data ({down['role_complete_possessions']} possessions). {down['smoke_test_clusters']} per-clip clusters were produced as a smoke test only. Anonymous teams are never pooled across games. No cluster is presented as an authentic offensive play.",
        "",
        "**Ball:** candidates and floor-plane projections are available, but SportsMOT supplies no ball GT. Ball accuracy and height are unmeasured; an elevated ball cannot be accurately placed on the floor from its image center alone.",
        "",
        "## Per-game EVAL results",
        "",
        "| Game | Clips | Precision | Recall | HOTA | MOTA | IDF1 | ID switches | Court accepted |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g in best["per_game"]:
        q = g["tracking"]
        text.append(
            f"| {g['game']} | {g['sequences']} | {100 * g['detection_precision_iou_05']:.2f}% | {100 * g['detection_recall_iou_05']:.2f}% | {q['HOTA']:.2f} | {q['MOTA']:.2f} | {q['IDF1']:.2f} | {q['ID_switches']} | {g['accepted_homography_percent_of_main']:.2f}% |"
        )
    text += [
        "",
        "## Fixed 30-second tracking review",
        "",
        f"Source `{window['sequence']}`, frames 0–{window['frames'] - 1}, 0–30s: official ID switches {window['tracking']['ID_switches']}, HOTA {window['tracking']['HOTA']:.2f}, MOTA {window['tracking']['MOTA']:.2f}, IDF1 {window['tracking']['IDF1']:.2f}. These are window metrics, separate from the full-cohort headline scores. The same baseline window had 63 official switches. The prediction/GT diagnostic video is not used in the public showcase.",
        "",
        f"Review video: `{a.window / 'review.mp4'}`; visual review: `{a.window / 'visual_review.json'}`.",
        "",
        *[f"- {finding}" for finding in window_review.get("findings", [])],
        "",
        "## Extra held-out games without public GT",
        "",
        f"Operational checks on {unscored['clips']} additional EVAL clips / {unscored['games']} games / {unscored['source_frames']} frames: {unscored['completed']} complete, {unscored['failed']} failed, {unscored['missing']} missing. Court acceptance: {unscored['accepted_homography_percent_of_main']}% of main-view frames. This is coverage, not accuracy. No detection precision/recall, HOTA, MOTA, IDF1 or ID switches can be scored without GT. These clips are not added to the headline accuracy cohort.",
        "",
        f"Per-clip coverage and failures: `{a.unscored}`. This adds game diversity within SportsMOT; it is not an external-dataset validation.",
    ]
    text += [
        "",
        "## Possession timestamp index",
        "",
        "Times are local to each source clip; end times are exclusive. Team identities are anonymous and local to a video. These are hypotheses for inspection, not validated boundaries.",
        "",
        "| Clip | Possession | Start–end seconds | Offense |",
        "|---|---|---|",
    ]
    for pos in down["possessions"]:
        text.append(
            f"| {pos['sequence']} | {pos['id']} | {pos['start_seconds']:.2f}–{pos['end_seconds_exclusive']:.2f} | {pos['offense_team']} |"
        )
    if not down["possessions"]:
        text.append("| — | No possession met the evidence requirements | — | — |")
    text += [
        "",
        "## Generalization and interface checks",
        "",
        "```json",
        json.dumps(general, indent=2),
        "```",
        "",
        f"Full local regression suite: {match.group(1)} tests passed. Test log: `{a.test_log}`. Synthetic coordinate/role/DTW tests are functionality checks and do not validate real-video tactical accuracy. Model-download integrity, no-court failure behavior, cache reuse and packaging are also checked; see the saved verification artifacts.",
        "",
        "## Honest failure examples and visual review",
        "",
    ]
    for case in failures:
        text += [
            f"- **{case['stage']} ({case['partition']}):** {case['description']} Evidence: `{case['path']}`."
        ]
    text += [
        "",
        "## Remaining problems and exact next steps",
        "",
        "1. Court registration remains the main limit on an end-to-end playbook. Use the externally prepared, unlabeled 200-frame DEV pool to obtain independent court annotations; train a landmark model across NBA/FIBA/college markings, then evaluate on separately labeled unseen games. Do not manufacture labels from the current estimates. NEEDS_HUMAN.md lists the pool and instructions. No manual clicking is required to run the released tool.",
        "2. Improve identity continuity through occlusion and camera motion using a properly licensed basketball-specific appearance model and longer disjoint-game evaluation. Preserve the existing benchmark and report any detection/recall/coverage tradeoffs.",
        "3. Collect longer possessions with validated offense, ball events and team identity before claiming recurring sets, role accuracy or authentic play names. Short SportsMOT clips remain smoke tests.",
        "",
        "The original iCloud checkout is retained as a backup. Active source is `/Users/m.mahin/Developer/PlaybookVision`; full reachable Git history was recovered and checked with git fsck. The generated virtual environment was rebuilt rather than copied byte-for-byte; see MIGRATION.md. All large outputs remain under `/Volumes/Untitled/playbookvision-data/`. No footage or annotations were added to Git, and no LinkedIn post was sent.",
        "",
        "Footage: SportsMOT (Cui et al., ICCV 2023), CC BY-NC 4.0. See INPUT.md and THIRD_PARTY.md for source revisions, licenses and citations.",
        "",
    ]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "FINAL_REPORT.md").write_text("\n".join(text))
    post = f"""I built PlaybookVision to turn basketball broadcasts into player trajectories.

This open-source Python research pipeline tracks players, groups jersey colors, and estimates positions on a 2D court. It accepts MP4/MOV inputs, runs locally, and caches stages. Calibration can abstain rather than invent coordinates.

The DRAFT shows selected accepted EVAL intervals. These scores cover every frame of {best["sequences"]} GT-backed clips from {best["games"]} held-out games ({best["frames"]:,} frames), split by game:

• Detection at IoU 0.5: {100 * best["detection_precision_iou_05"]:.2f}% precision and {100 * best["detection_recall_iou_05"]:.2f}% recall.
• Official TrackEval: HOTA {t["HOTA"]:.2f}, MOTA {t["MOTA"]:.2f}, IDF1 {t["IDF1"]:.2f}.
• {t["ID_switches"]} ID switches; court calibration accepted {best["accepted_homography_percent_of_main"]:.2f}% of main-view frames.

Court registration remains the main failure: none of {unscored["clips"]} additional unscored EVAL clips received accepted calibration. Accepted estimates are approximate; independent court accuracy is unverified. These short clips are insufficient data for a real offensive playbook. The player model was trained on DEV games only. EVAL measured candidates for keep/reject decisions; it is not a separate untouched final test.

Next: independent court annotations, stronger occlusion handling, and longer multi-game possessions. The repository includes the baseline, rejected attempts, evaluation scripts, and failure evidence.

Code: {a.repository}
Footage: SportsMOT (Cui et al., ICCV 2023), CC BY-NC 4.0.

#ComputerVision #SportsAnalytics #MultiObjectTracking #OpenSource
"""
    count = len(post.split())
    assert 150 <= count <= 250, count
    (a.out / "LINKEDIN_POST.md").write_text(post)
    print(
        json.dumps(
            {
                "final_report_sha256": hashlib.sha256(
                    (a.out / "FINAL_REPORT.md").read_bytes()
                ).hexdigest(),
                "linkedin_post_sha256": hashlib.sha256(
                    (a.out / "LINKEDIN_POST.md").read_bytes()
                ).hexdigest(),
                "post_words": count,
                "headline_lines": headlines,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
