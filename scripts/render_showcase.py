"""Render an honest, H.264 EVAL-only showcase from accepted court segments.

The full-cohort numbers must already appear verbatim in FINAL_REPORT.md. Segment
selection is qualitative: longest contiguous accepted intervals, diverse games,
maximum eight seconds per segment. Rejected frames are never projected or shown.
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
from matplotlib.font_manager import findfont
from PIL import Image, ImageDraw, ImageFont
from report_values import headline_lines, unscored_line

from playbookvision.render import CourtRenderer, annotate_broadcast, bgr, letterbox

WIDTH, HEIGHT, FPS = 1920, 1080, 30
CREDIT = "Footage: SportsMOT (Cui et al., ICCV 2023), CC BY-NC 4.0"
FONT = findfont("DejaVu Sans")


def labels(image, entries):
    canvas = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(canvas)
    for message, point, size, color in entries:
        draw.text(point, str(message), font=ImageFont.truetype(FONT, size), fill=color)
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def card(title, lines, kicker="PLAYBOOKVISION • RESEARCH PROTOTYPE"):
    frame = np.full((HEIGHT, WIDTH, 3), (26, 20, 14), np.uint8)
    cv2.line(frame, (110, 190), (1810, 190), (218, 194, 63), 3)
    entries = [(kicker, (110, 110), 28, "#60d9e8"), (title, (110, 240), 54, "#f2f6fc")]
    for i, line in enumerate(lines):
        entries.append((line, (110, 370 + i * 75), 29, "#c0ccdc"))
    entries.append(
        (
            "DRAFT • Model estimates; selected footage does not represent average coverage",
            (110, 985),
            25,
            "#e9b86b",
        )
    )
    return labels(frame, entries)


def segments(data, runs, all_eval):
    split = json.loads((data / "game-split.json").read_text())
    candidates = []
    for row in split["sequences"]:
        if row["partition"] != "EVAL" or (not all_eval and not row["gt_expected"]):
            continue
        root = runs / row["name"]
        required = ["homographies.parquet", "tracking.parquet", "frames.parquet", "run.json"]
        if not all((root / f).is_file() for f in required):
            continue
        hom = pd.read_parquet(root / "homographies.parquet").set_index("frame")
        frames = pd.read_parquet(root / "frames.parquet").set_index("frame")
        tracking = pd.read_parquet(root / "tracking.parquet")
        player_count = (
            tracking[(tracking.kind == "player") & tracking.valid_position].groupby("frame").size()
        )
        valid = frames.index[
            frames.main_view
            & hom.valid.reindex(frames.index).fillna(False)
            & (player_count.reindex(frames.index, fill_value=0) >= 3)
        ]
        info = json.loads((root / "run.json").read_text())["video_info"]
        fps = float(info["fps"])
        chunks = np.split(valid.to_numpy(), np.flatnonzero(np.diff(valid.to_numpy()) != 1) + 1)
        for chunk in chunks:
            if len(chunk) < round(1.5 * fps):
                continue
            n = min(len(chunk), round(8 * fps))
            start = int(chunk[(len(chunk) - n) // 2])
            candidates.append(
                {
                    **row,
                    "start_frame": start,
                    "end_frame_exclusive": start + n,
                    "fps": fps,
                    "seconds": n / fps,
                    "selection": "long contiguous accepted calibration, at least three valid player positions",
                }
            )
    candidates.sort(key=lambda r: (-r["seconds"], r["name"], r["start_frame"]))
    chosen = []
    seen_games = set()
    # Diversify games, then clips, then use other disjoint accepted intervals.
    # Sparse calibration is shown through short honest cuts, never frozen/invalid H.
    for mode in ["game", "clip", "interval"]:
        for row in candidates:
            if len(chosen) >= 10 or sum(r["seconds"] for r in chosen) >= 35:
                break
            if mode == "game" and row["game"] in seen_games:
                continue
            if mode in ["game", "clip"] and any(r["name"] == row["name"] for r in chosen):
                continue
            if any(
                r["name"] == row["name"]
                and max(r["start_frame"], row["start_frame"])
                < min(r["end_frame_exclusive"], row["end_frame_exclusive"])
                for r in chosen
            ):
                continue
            chosen.append(row)
            seen_games.add(row["game"])
    if not chosen:
        raise RuntimeError(
            "No accepted EVAL interval long enough for an honest live-court showcase; do not fabricate one."
        )
    return chosen


def footage(row, data, runs):
    root = runs / row["name"]
    meta = json.loads((root / "run.json").read_text())
    table = pd.read_parquet(root / "tracking.parquet")
    groups = {int(f): g for f, g in table.groupby("frame")}
    original_names = meta["config"]["teams"]["names"]
    display_names = ["Team A", "Team B"] if original_names == ["Home", "Away"] else original_names
    aliases = dict(zip(original_names, display_names, strict=True))
    table["team"] = table.team.map(aliases).fillna(table.team)
    groups = {int(f): g for f, g in table.groupby("frame")}
    colors = {
        name: bgr(color)
        for name, color in zip(display_names, meta["config"]["teams"]["colors"], strict=True)
    }
    renderer = CourtRenderer(884, 640)
    trails = defaultdict(deque)
    cap = cv2.VideoCapture(str(data / "mp4" / (row["name"] + ".mp4")))
    cap.set(cv2.CAP_PROP_POS_FRAMES, row["start_frame"])
    source = None
    last = row["start_frame"] - 1
    previous = None
    for out_frame in range(round(row["seconds"] * FPS)):
        index = min(
            row["end_frame_exclusive"] - 1, row["start_frame"] + int(out_frame * row["fps"] / FPS)
        )
        while last < index:
            ok, source = cap.read()
            if not ok:
                raise RuntimeError(f"Cannot decode {row['name']} frame {last + 1}")
            last += 1
        rows = groups.get(index, table.iloc[:0])
        if previous != index:
            for key in list(trails):
                while trails[key] and index - trails[key][0][0] > round(1.5 * row["fps"]):
                    trails[key].popleft()
            for r in rows[rows.valid_position].itertuples():
                trails[r.track_id].append((index, r.x, r.y, r.team))
            previous = index
        frame = np.full((HEIGHT, WIDTH, 3), (26, 20, 14), np.uint8)
        broadcast = letterbox(annotate_broadcast(source, rows, colors), 884, 640)
        court = renderer.draw(rows, colors, trails, index, round(1.5 * row["fps"]))
        frame[220:860, 44:928] = broadcast
        frame[220:860, 992:1876] = court
        entries = [
            ("PLAYBOOKVISION", (44, 40), 48, "#f2f6fc"),
            ("DRAFT", (1680, 45), 32, "#e9b86b"),
            ("PLAYER TRACKING", (44, 155), 26, "#60d9e8"),
            ("ESTIMATED 2D COURT", (992, 155), 26, "#60d9e8"),
            (f"EVAL • {row['name']} • {index / row['fps']:.2f}s", (44, 900), 24, "#c0ccdc"),
            ("Anonymous team colors • numbers are track IDs", (44, 950), 23, "#c0ccdc"),
            (
                "94 × 50 normalized template; FIBA geometry is approximate",
                (992, 900),
                22,
                "#c0ccdc",
            ),
            (
                "Accepted estimates • trails 1.5s • orange: ball candidate",
                (992, 950),
                23,
                "#c0ccdc",
            ),
        ]
        yield labels(frame, entries)
    cap.release()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--metrics", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--unscored", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ffmpeg", required=True)
    p.add_argument("--all-eval", action="store_true")
    a = p.parse_args()
    if shutil.disk_usage(Path.home()).free < 8_000_000_000:
        raise SystemExit("Mac below the 8 GB floor; no render started")
    m = json.loads((a.metrics / "metrics.json").read_text())
    verified = json.loads((a.metrics / "verification.json").read_text())
    assert verified["identical_metric_reruns"] and m["partition"] == "EVAL"
    assert (
        hashlib.sha256((a.metrics / "metrics.json").read_bytes()).hexdigest()
        == verified["metrics_sha256"]
    )
    extra = json.loads(a.unscored.read_text())
    closing = headline_lines(m) + [unscored_line(extra)]
    report = a.report.read_text()
    assert all(line in report for line in closing), (
        "Closing numbers must be copied verbatim from FINAL_REPORT.md"
    )
    selected = segments(a.data, a.runs, a.all_eval)
    seconds = sum(r["seconds"] for r in selected)
    # Keep at least 45 seconds even when calibration coverage is sparse. Additional
    # time is explicit explanation, never repeated/invalid broadcast footage.
    intro = card(
        "Broadcast footage in → player tracking + 2D court out",
        [
            "A local, open-source computer-vision research pipeline",
            "Real basketball broadcasts • EVAL games only • no manual court clicks",
        ],
    )
    context = card(
        "From pixels to trajectories",
        [
            "Detect players → maintain identities → estimate court coordinates",
            "The court model can abstain; unavailable positions stay unavailable.",
            "The following intervals are selected for accepted calibration.",
            "All final scores use every frame of the full GT-backed EVAL cohort.",
        ],
    )
    limitation = card(
        "The honest limit",
        [
            "Court alignment is still approximate and sometimes unavailable.",
            f"No accepted court calibration on {extra['clips']} additional held-out clips.",
            "Short clips are insufficient data for a verified offensive playbook.",
            "Next: independent court annotations and longer multi-game evaluation.",
            "No claim of accurate reconstruction on every broadcast.",
        ],
    )
    end = card("Measured on held-out games", closing + [CREDIT])
    card_seconds = max(6.0, 45 - (3 + seconds + 8 + 10))
    duration = 3 + card_seconds + seconds + 8 + 10
    assert 45 <= duration <= 75
    a.out.parent.mkdir(parents=True, exist_ok=True)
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
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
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
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log)
        try:

            def write(image):
                nonlocal count
                proc.stdin.write(image.tobytes())
                count += 1

            for image, length in [(intro, 3), (context, card_seconds)]:
                for _ in range(round(length * FPS)):
                    write(image)
            for row in selected:
                print(
                    "Rendering",
                    row["name"],
                    row["start_frame"],
                    row["end_frame_exclusive"],
                    flush=True,
                )
                for image in footage(row, a.data, a.runs):
                    write(image)
            for image, length in [(limitation, 8), (end, 10)]:
                for _ in range(round(length * FPS)):
                    write(image)
        finally:
            proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"Encoder failed: {a.out.with_suffix('.encoder.log')}")
    temporary.replace(a.out)
    cap = cv2.VideoCapture(str(a.out))
    info = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "codec_fourcc": int(cap.get(cv2.CAP_PROP_FOURCC)),
    }
    ok, _ = cap.read()
    cap.release()
    assert ok and info["width"] == WIDTH and info["height"] == HEIGHT and info["frames"] == count
    assert 45 <= info["frames"] / info["fps"] <= 75
    digest = hashlib.sha256()
    with a.out.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    provenance = {
        "output": str(a.out),
        "sha256": digest.hexdigest(),
        "video": info,
        "duration_seconds": count / FPS,
        "selected_broadcast_seconds": seconds,
        "segments": selected,
        "opening_card": "Broadcast footage in → player tracking + 2D court out",
        "opening_seconds": 3,
        "closing_lines": closing,
        "credit": CREDIT,
        "report_sha256": hashlib.sha256(a.report.read_bytes()).hexdigest(),
        "selection_warning": "Selected accepted intervals, not average performance; all quantitative metrics use the complete GT-backed EVAL cohort.",
    }
    a.out.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({k: v for k, v in provenance.items() if k != "segments"}, indent=2))


if __name__ == "__main__":
    main()
