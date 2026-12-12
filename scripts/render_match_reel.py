"""Render real EVAL match footage, with results in the post instead of video slides.

Presentation-only edit: no model inference, new metrics, synthetic footage or
prediction overlays. Source intervals are explicit and saved in the manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

CREDIT = "Footage: SportsMOT (Cui et al., ICCV 2023), CC BY-NC 4.0"
CUTS = [
    ("v_5ekaksddqrc_c001", 300),
    ("v_5ekaksddqrc_c002", 137),
    ("v_00HRwkvvjtQ_c001", 100),
    ("v_00HRwkvvjtQ_c003", 100),
    ("v_-6Os86HzwCs_c001", 100),
    ("v_-6Os86HzwCs_c003", 75),
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--metrics", type=Path, required=True)
    p.add_argument("--unscored", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--post", type=Path, required=True)
    p.add_argument("--ffmpeg", required=True)
    p.add_argument("--verify-only", action="store_true")
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    metric = a.metrics / "metrics.json"
    proof = json.loads((a.metrics / "verification.json").read_text())
    assert proof["identical_metric_reruns"] and sha(metric) == proof["metrics_sha256"]
    m = json.loads(metric.read_text())
    u = json.loads(a.unscored.read_text())
    assert m["partition"] == "EVAL"
    split = {
        r["name"]: r for r in json.loads((a.data / "game-split.json").read_text())["sequences"]
    }
    segments = []
    for name, start in CUTS:
        assert split[name]["partition"] == "EVAL" and split[name]["gt_expected"]
        source = a.data / "mp4" / f"{name}.mp4"
        cap = cv2.VideoCapture(str(source))
        fps, frames = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        end = start + round(8 * fps)
        assert fps > 0 and end <= frames
        segments.append(
            dict(
                name=name,
                game=split[name]["game"],
                partition="EVAL",
                source=str(source),
                source_sha256=sha(source),
                fps=fps,
                start_frame=start,
                end_frame_exclusive=end,
                seconds=(end - start) / fps,
            )
        )
    if not a.verify_only:
        assert shutil.disk_usage(Path.home()).free >= 8_000_000_000
        fonts = [
            Path("/System/Library/Fonts/Helvetica.ttc"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ]
        fontpath = next((f for f in fonts if f.is_file()), None)
        if not fontpath:
            from matplotlib.font_manager import findfont

            fontpath = Path(findfont("DejaVu Sans"))
        # Attribution only; no product branding, metrics, title cards or captions.
        credit = Image.new("RGBA", (1920, 1080), (0, 0, 0, 0))
        draw = ImageDraw.Draw(credit)
        draw.text(
            (24, 1044),
            CREDIT,
            font=ImageFont.truetype(str(fontpath), 23),
            fill="white",
            stroke_width=2,
            stroke_fill=(0, 0, 0, 210),
        )
        creditpath = a.out.with_suffix(".credit.png")
        credit.save(creditpath)
        command = [a.ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
        for row in segments:
            command += [
                "-ss",
                str(row["start_frame"] / row["fps"]),
                "-t",
                str(row["seconds"]),
                "-i",
                row["source"],
            ]
        command += ["-loop", "1", "-i", str(creditpath)]
        filters = []
        for i in range(len(segments)):
            filters.append(
                f"[{i}:v]setpts=PTS-STARTPTS,scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=30,format=yuv420p[v{i}]"
            )
        filters.append(
            "".join(f"[v{i}]" for i in range(len(segments)))
            + f"concat=n={len(segments)}:v=1:a=0[cut]"
        )
        filters.append(f"[cut][{len(segments)}:v]overlay=0:0:shortest=1[out]")
        temporary = a.out.with_name(a.out.stem + ".encoding.mp4")
        command += [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[out]",
            "-an",
            "-t",
            str(sum(s["seconds"] for s in segments)),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "2",
            "-filter_complex_threads",
            "2",
            "-movflags",
            "+faststart",
            str(temporary),
        ]
        with a.out.with_suffix(".encoder.log").open("w") as log:
            subprocess.run(command, check=True, stderr=log)
        temporary.replace(a.out)
        manifest = dict(
            output=str(a.out),
            sha256=sha(a.out),
            content_type="unannotated real match footage",
            segments=segments,
            credit=CREDIT,
            no_ai_generated_scenes=True,
            no_prediction_overlays=True,
            no_title_or_results_slides=True,
            no_audio=True,
            metric_sha256=sha(metric),
            report_sha256=sha(a.report),
        )
        a.out.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    manifest = json.loads(a.out.with_suffix(".json").read_text())
    assert manifest["segments"] == segments and manifest["sha256"] == sha(a.out)
    cap = cv2.VideoCapture(str(a.out))
    width, height, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5)
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec = "".join(chr((fourcc >> (8 * i)) & 255) for i in range(4))
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        assert frame.shape == (1080, 1920, 3)
        count += 1
    cap.release()
    assert (width, height) == (1920, 1080) and codec in {"h264", "avc1", "H264"}
    assert count == round(sum(r["seconds"] for r in segments) * 30) and fps == 30
    t = m["tracking"]
    post = f"""I built PlaybookVision and tested it on real basketball broadcast footage.

The idea is to turn broadcasts into useful tracking data: detect players, keep their identities across frames, group jerseys, and estimate positions on a 2D court. It runs locally on MP4/MOV files and caches each stage.

I split SportsMOT by game, then trained the player detector on DEV games only. On {m["sequences"]} scored EVAL clips from {m["games"]} held-out games ({m["frames"]:,} frames):

• Detection: {100 * m["detection_precision_iou_05"]:.2f}% precision and {100 * m["detection_recall_iou_05"]:.2f}% recall at IoU 0.5.
• Tracking: HOTA {t["HOTA"]:.2f}, MOTA {t["MOTA"]:.2f}, IDF1 {t["IDF1"]:.2f}.
• {t["ID_switches"]} ID switches; court calibration accepted {m["accepted_homography_percent_of_main"]:.2f}% of main-view frames.

Court registration is still the biggest problem. It accepted no frames on {u["clips"]} additional unscored EVAL clips, and independent court accuracy is unverified. The short clips did not produce a verified playbook. EVAL was used for keep/reject decisions, so these are validation results, not a separate untouched final test.

Next: independent court labels, better identity continuity, and longer possessions.

The video is real, unannotated evaluation footage. The code, benchmark results and failure report are here:
https://github.com/mahin1-coder/PlaybookVision

Footage: SportsMOT (Cui et al., ICCV 2023), CC BY-NC 4.0.

#ComputerVision #SportsAnalytics #MultiObjectTracking #OpenSource
"""
    assert 150 <= len(post.split()) <= 250
    a.post.parent.mkdir(parents=True, exist_ok=True)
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
        fully_decoded_frames=count,
        duration_seconds=count / fps,
        eval_segments=len(segments),
        games=len({s["game"] for s in segments}),
        maximum_segment_seconds=max(s["seconds"] for s in segments),
        attribution=CREDIT,
        content_type=manifest["content_type"],
        post_words=len(post.split()),
        post_sha256=sha(a.post),
    )
    a.out.with_suffix(".verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
