"""Render a footage-only model demonstration, without presentation cards.

Shows actual saved predictions at source-video speed, not an inference-speed
claim. Accepted court projections are selected for illustration; unavailable
calibration is shown honestly on two tracking-only held-out clips.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from playbookvision.render import CourtRenderer, bgr, letterbox

CREDIT = "Footage: SportsMOT (Cui et al., ICCV 2023), CC BY-NC 4.0"
WIDTH, HEIGHT, FPS = 1920, 1080, 30
FONT = next(
    (
        p
        for p in [
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
        if Path(p).is_file()
    ),
    None,
)
if FONT is None:
    from matplotlib.font_manager import findfont

    FONT = findfont("DejaVu Sans")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def labels(image, entries):
    canvas = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(canvas)
    for message, xy, size, fill in entries:
        draw.text(xy, message, font=ImageFont.truetype(FONT, size), fill=fill)
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def broadcast(image, rows, colors):
    result = image.copy()
    for r in rows.itertuples():
        color = (25, 145, 255) if r.kind == "ball" else colors.get(r.team, (180, 180, 180))
        x1, y1, x2, y2 = (round(v) for v in [r.x1, r.y1, r.x2, r.y2])
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        message = "ball?" if r.kind == "ball" else f"{r.track_id}" + ("~" if not r.observed else "")
        (tw, th), baseline = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        top = max(th + 6, y1)
        cv2.rectangle(
            result, (x1, top - th - 6), (x1 + tw + 8, top + baseline - 2), (22, 22, 22), -1
        )
        cv2.putText(
            result,
            message,
            (x1 + 4, top - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            1,
            cv2.LINE_AA,
        )
    return result


def footage(row, runs, data):
    root = runs / row["name"]
    table = pd.read_parquet(root / "tracking.parquet")
    hom = pd.read_parquet(root / "homographies.parquet").set_index("frame")
    meta = json.loads((root / "run.json").read_text())
    colors = {
        name: bgr(c)
        for name, c in zip(
            meta["config"]["teams"]["names"], meta["config"]["teams"]["colors"], strict=True
        )
    }
    groups = {int(f): g for f, g in table.groupby("frame")}
    renderer = CourtRenderer(480, 440)
    renderer.base[:] = (23, 23, 23)
    # Reuse the exact canonical template and projection, changing only display colors.
    original = CourtRenderer(480, 440)
    line_pixels = np.any(original.base != original.base[0, 0], axis=2)
    renderer.base[line_pixels] = (125, 125, 125)
    trails = defaultdict(deque)
    cap = cv2.VideoCapture(str(data / "mp4" / (row["name"] + ".mp4")))
    cap.set(cv2.CAP_PROP_POS_FRAMES, row["start_frame"])
    index = row["start_frame"] - 1
    previous = None
    source = None
    for k in range(round(row["seconds"] * FPS)):
        target = min(row["end_frame_exclusive"] - 1, row["start_frame"] + int(k * row["fps"] / FPS))
        while index < target:
            ok, source = cap.read()
            if not ok:
                raise RuntimeError(f"Decode failed: {row['name']} frame {index + 1}")
            index += 1
        rows = groups.get(index, table.iloc[:0])
        accepted = bool(hom.loc[index, "valid"])
        if row["require_accepted"]:
            assert accepted
        if not accepted:
            assert not rows.valid_position.any()
            trails.clear()
        elif previous != index:
            for key in list(trails):
                while trails[key] and index - trails[key][0][0] > round(1.5 * row["fps"]):
                    trails[key].popleft()
            for r in rows[rows.valid_position].itertuples():
                trails[r.track_id].append((index, r.x, r.y, r.team))
        previous = index
        frame = np.full((HEIGHT, WIDTH, 3), (16, 16, 16), np.uint8)
        frame[135:945, :1440] = letterbox(broadcast(source, rows, colors), 1440, 810)
        panel = renderer.draw(rows, colors, trails, index, round(1.5 * row["fps"]))
        frame[310:750, 1440:] = panel
        cv2.line(frame, (1440, 135), (1440, 945), (55, 55, 55), 1)
        entries = [
            ("PlaybookVision", (26, 54), 32, "#eeeeee"),
            ("Model output", (26, 99), 19, "#9c9c9c"),
            ("DRAFT", (1798, 65), 22, "#aaaaaa"),
            ("Court projection", (1475, 252), 24, "#eeeeee"),
            (
                "Estimated positions" if accepted else "Calibration unavailable",
                (1475, 291),
                18,
                "#a8a8a8",
            ),
            ("94 × 50 ft normalized template", (1475, 734), 18, "#a8a8a8"),
            ("Approximate; ball is a candidate", (1475, 767), 18, "#a8a8a8"),
            (
                "Player IDs   ·   Anonymous team colors   ·   ~ Interpolated",
                (26, 975),
                21,
                "#b5b5b5",
            ),
            (CREDIT, (26, 1032), 20, "#929292"),
        ]
        yield labels(frame, entries)
    cap.release()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--metrics", type=Path, required=True)
    p.add_argument("--unscored", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--post", type=Path, required=True)
    p.add_argument("--ffmpeg", required=True)
    p.add_argument("--verify-only", action="store_true")
    a = p.parse_args()
    metrics = a.metrics / "metrics.json"
    m = json.loads(metrics.read_text())
    proof = json.loads((a.metrics / "verification.json").read_text())
    assert proof["identical_metric_reruns"] and proof["metrics_sha256"] == sha(metrics)
    u = json.loads(a.unscored.read_text())
    split = {
        r["name"]: r for r in json.loads((a.data / "game-split.json").read_text())["sequences"]
    }
    selected = [
        dict(r, require_accepted=True) for r in json.loads(a.selection.read_text())["segments"]
    ]
    for offset, name in [(4, "v_00HRwkvvjtQ_c001"), (7, "v_00HRwkvvjtQ_c003")]:
        info = json.loads((a.runs / name / "run.json").read_text())["video_info"]
        fps = float(info["fps"])
        selected.insert(
            offset,
            dict(
                name=name,
                game=split[name]["game"],
                partition="EVAL",
                start_frame=100,
                end_frame_exclusive=100 + round(5 * fps),
                fps=fps,
                seconds=5.0,
                require_accepted=False,
                selection="tracking-only held-out clip; unavailable court coordinates are not invented",
            ),
        )
    for r in selected:
        assert split[r["name"]]["partition"] == "EVAL" and r["seconds"] <= 10
        hom = pd.read_parquet(a.runs / r["name"] / "homographies.parquet").set_index("frame")
        if r["require_accepted"]:
            assert hom.loc[range(r["start_frame"], r["end_frame_exclusive"]), "valid"].all()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if not a.verify_only:
        assert shutil.disk_usage(Path.home()).free >= 8_000_000_000
        temporary = a.out.with_name(a.out.stem + ".encoding.mp4")
        command = [
            a.ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "1920x1080",
            "-r",
            "30",
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-threads",
            "2",
            str(temporary),
        ]
        count = 0
        with a.out.with_suffix(".encoder.log").open("w") as log:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log)
            try:
                for r in selected:
                    print("Rendering", r["name"], r["start_frame"], flush=True)
                    for image in footage(r, a.runs, a.data):
                        process.stdin.write(image.tobytes())
                        count += 1
            finally:
                process.stdin.close()
            if process.wait():
                raise RuntimeError("Video encoder failed")
        temporary.replace(a.out)
        manifest = dict(
            output=str(a.out),
            sha256=sha(a.out),
            segments=selected,
            frames=count,
            credit=CREDIT,
            prediction_source=str(a.runs),
            metric_sha256=sha(metrics),
            content_type="recorded actual model predictions at source-video speed",
            no_title_or_results_slides=True,
            warning="Selected accepted-court intervals plus explicit tracking-only failures; not representative court coverage or a real-time inference claim.",
        )
        a.out.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    manifest = json.loads(a.out.with_suffix(".json").read_text())
    assert manifest["sha256"] == sha(a.out) and manifest["segments"] == selected
    cap = cv2.VideoCapture(str(a.out))
    fps = cap.get(5)
    width = int(cap.get(3))
    height = int(cap.get(4))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec = "".join(chr((fourcc >> (8 * i)) & 255) for i in range(4))
    decoded = 0
    while True:
        ok, image = cap.read()
        if not ok:
            break
        assert image.shape == (1080, 1920, 3)
        decoded += 1
    cap.release()
    assert (
        decoded == manifest["frames"]
        and (width, height) == (1920, 1080)
        and codec in {"avc1", "h264", "H264"}
    )
    assert 45 <= decoded / fps <= 75
    t = m["tracking"]
    post = f"""I’m looking for computer vision and ML engineering opportunities. Here’s a project I’ve been building: PlaybookVision.

It takes basketball broadcasts and produces player tracks, anonymous jersey groups and estimated court coordinates. The video shows the actual model output: player boxes and IDs on the broadcast, with a 2D court panel where calibration is available.

I trained the player detector on DEV games and evaluated on {m["sequences"]} clips from {m["games"]} held-out games ({m["frames"]:,} frames):

• Detection: {100 * m["detection_precision_iou_05"]:.2f}% precision, {100 * m["detection_recall_iou_05"]:.2f}% recall at IoU 0.5.
• Tracking: HOTA {t["HOTA"]:.2f}, MOTA {t["MOTA"]:.2f}, IDF1 {t["IDF1"]:.2f}.
• {t["ID_switches"]} ID switches; court calibration accepted {m["accepted_homography_percent_of_main"]:.2f}% of main-view frames.

Court registration still needs work: no frames were accepted on {u["clips"]} additional unscored EVAL clips. Selected working intervals in the demo don’t represent average coverage. Independent court accuracy and real-playbook recognition remain unverified. EVAL supported keep/reject decisions, rather than an untouched final test.

The repo includes a cached Python CLI, CPU support, tests, reproducible evaluation and rejected experiments. Next: stronger court calibration and identity continuity.

If your team is hiring for computer vision or ML engineering, I’d be glad to connect.

GitHub: https://github.com/mahin1-coder/PlaybookVision
Footage: SportsMOT (Cui et al., ICCV 2023), CC BY-NC 4.0.

#ComputerVision #MachineLearning #SportsAnalytics #OpenToWork
"""
    assert 150 <= len(post.split()) <= 250, len(post.split())
    a.post.write_text(post)
    a.post.chmod(0o644)
    result = dict(
        path=str(a.out),
        sha256=sha(a.out),
        bytes=a.out.stat().st_size,
        width=width,
        height=height,
        fps=fps,
        codec=codec,
        fully_decoded_frames=decoded,
        duration_seconds=decoded / fps,
        segments=len(selected),
        eval_games=len({r["game"] for r in selected}),
        actual_prediction_source=str(a.runs),
        no_title_or_results_slides=True,
        post_words=len(post.split()),
        post_sha256=sha(a.post),
    )
    a.out.with_suffix(".verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
