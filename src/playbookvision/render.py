"""Broadcast overlays, live court trails, coaching diagrams, and 1080p composition."""

from __future__ import annotations

import os
from collections import defaultdict, deque
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from .common import Context, iter_frames, read_json
from .court import court_line_mask


def bgr(color):
    return tuple(int(color[i : i + 2], 16) for i in (5, 3, 1))


def text(image, message, point, size=0.65, color=(225, 231, 239), thickness=1):
    import cv2

    # OpenCV's default font is ASCII; preserve a readable fallback for team names.
    message = str(message).encode("ascii", "replace").decode()
    cv2.putText(
        image,
        message,
        tuple(map(int, point)),
        cv2.FONT_HERSHEY_SIMPLEX,
        size,
        color,
        thickness,
        cv2.LINE_AA,
    )


@contextmanager
def video_writer(path: Path, fps: float, size, codec="mp4v"):
    import cv2

    if fps <= 0 or len(codec) != 4:
        raise ValueError("Video FPS must be positive and codec must have four characters")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.mp4")
    writer = cv2.VideoWriter(
        str(temporary), cv2.VideoWriter_fourcc(*codec), fps, tuple(map(int, size))
    )
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Cannot initialize {codec} video encoder for {path}")
    try:
        yield writer
    except BaseException:
        writer.release()
        temporary.unlink(missing_ok=True)
        raise
    else:
        writer.release()
        if not temporary.exists() or temporary.stat().st_size < 100:
            raise RuntimeError(f"Video encoder produced no output: {path}")
        os.replace(temporary, path)


def letterbox(image, width, height, background=(17, 22, 31)):
    import cv2

    canvas = np.full((height, width, 3), background, np.uint8)
    scale = min(width / image.shape[1], height / image.shape[0])
    nw, nh = max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))
    resized = cv2.resize(image, (nw, nh))
    x, y = (width - nw) // 2, (height - nh) // 2
    canvas[y : y + nh, x : x + nw] = resized
    return canvas


class CourtRenderer:
    def __init__(self, width, height, length=94.0, court_width=50.0, whiteboard=False):
        import cv2

        self.width, self.height, self.length, self.court_width = width, height, length, court_width
        self.whiteboard = whiteboard
        self.scale = min((width - 64) / length, (height - 120) / court_width)
        self.offset = ((width - length * self.scale) / 2, (height - court_width * self.scale) / 2)
        self.base = np.full(
            (height, width, 3), (244, 247, 249) if whiteboard else (22, 29, 41), np.uint8
        )
        mask = court_line_mask(length, court_width)
        nw, nh = round(length * self.scale), round(court_width * self.scale)
        mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_AREA)
        x, y = map(round, self.offset)
        self.base[y : y + nh, x : x + nw][mask > 80] = (
            (120, 131, 142) if whiteboard else (102, 122, 144)
        )
        for rim in (5.25 * length / 94, length - 5.25 * length / 94):
            cv2.circle(
                self.base,
                self.point((rim, court_width / 2)),
                max(3, round(self.scale * 0.75)),
                (20, 125, 235),
                2,
                cv2.LINE_AA,
            )

    def point(self, xy):
        # Near sideline (y=0) is displayed at the bottom of the court.
        return (
            round(self.offset[0] + xy[0] * self.scale),
            round(self.offset[1] + (self.court_width - xy[1]) * self.scale),
        )

    def draw(self, rows, colors, trails=None, frame_id=0, trail_frames=45):
        import cv2

        canvas = self.base.copy()
        if trails:
            for _track_id, history in trails.items():
                points = list(history)
                for a, b in zip(points[:-1], points[1:], strict=False):
                    age = frame_id - b[0]
                    if age > trail_frames or b[0] - a[0] > 2:
                        continue
                    color = colors.get(b[3], (135, 145, 155))
                    opacity = 0.15 + 0.6 * max(0.0, 1 - age / max(1, trail_frames))
                    faded = tuple(int(c * opacity + 25 * (1 - opacity)) for c in color)
                    cv2.line(canvas, self.point(a[1:3]), self.point(b[1:3]), faded, 2, cv2.LINE_AA)
        for row in rows.itertuples():
            if not row.valid_position or not np.isfinite([row.x, row.y]).all():
                continue
            point = self.point((row.x, row.y))
            color = (25, 145, 255) if row.kind == "ball" else colors.get(row.team, (150, 150, 150))
            radius = 5 if row.kind == "ball" else 9
            cv2.circle(canvas, point, radius + 2, (235, 239, 245), -1, cv2.LINE_AA)
            cv2.circle(canvas, point, radius, color, -1, cv2.LINE_AA)
            if row.kind == "player":
                text(canvas, str(row.track_id), (point[0] + 12, point[1] - 7), 0.4)
        return canvas


def annotate_broadcast(frame, rows, colors):
    import cv2

    image = frame.copy()
    for row in rows.itertuples():
        color = (25, 145, 255) if row.kind == "ball" else colors.get(row.team, (150, 150, 150))
        a, b = (round(row.x1), round(row.y1)), (round(row.x2), round(row.y2))
        cv2.rectangle(image, a, b, color, 2, cv2.LINE_AA)
        label = "BALL" if row.kind == "ball" else f"{row.team} #{row.track_id}"
        if not row.observed:
            label += " ~"
        text(image, label, (a[0], max(18, a[1] - 6)), max(0.4, image.shape[1] / 2200), color, 2)
    return image


def _dashed_line(image, start, end, color, step=13):
    import cv2

    a, b = np.array(start, float), np.array(end, float)
    distance = np.linalg.norm(b - a)
    if distance < 1:
        return
    for d in np.arange(0, distance, step * 2):
        p, q = a + (b - a) * d / distance, a + (b - a) * min(distance, d + step) / distance
        cv2.line(image, tuple(p.astype(int)), tuple(q.astype(int)), color, 2, cv2.LINE_AA)


def diagram_frame(renderer, tensor, ball, actions, sample, title):
    import cv2

    image = renderer.base.copy()
    palette = [(193, 100, 35), (73, 147, 40), (38, 101, 211), (174, 75, 147), (50, 157, 183)]
    text(image, title, (50, 48), 1.0, (50, 64, 79), 2)
    for role, trajectory in enumerate(tensor):
        color = palette[role]
        end = min(sample + 1, trajectory.shape[-1])
        points = np.array([renderer.point(p) for p in trajectory[:, :end].T], np.int32)
        if len(points) > 1:
            cv2.polylines(image, [points], False, color, 2, cv2.LINE_AA)
            if len(points) > 4:
                cv2.arrowedLine(
                    image,
                    tuple(points[-5]),
                    tuple(points[-1]),
                    color,
                    2,
                    cv2.LINE_AA,
                    tipLength=0.35,
                )
        if ball is not None:
            for k in range(1, end):
                if (
                    np.isfinite(ball[:, k]).all()
                    and np.linalg.norm(trajectory[:, k] - ball[:, k]) < 5
                    and np.linalg.norm(trajectory[:, k] - trajectory[:, k - 1]) > 0.15
                ):
                    a, b = (
                        np.array(renderer.point(trajectory[:, k - 1])),
                        np.array(renderer.point(trajectory[:, k])),
                    )
                    v = b - a
                    normal = np.array([-v[1], v[0]]) / max(1, np.linalg.norm(v)) * 5
                    mid = (a + b) / 2 + normal * (1 if k % 2 else -1)
                    cv2.polylines(
                        image, [np.array([a, mid, b], np.int32)], False, color, 2, cv2.LINE_AA
                    )
        point = renderer.point(trajectory[:, min(sample, trajectory.shape[-1] - 1)])
        cv2.circle(image, point, 15, color, -1, cv2.LINE_AA)
        text(image, role + 1, (point[0] - 5, point[1] + 5), 0.5, (255, 255, 255), 2)
    for event in actions:
        if "screen" in event["action"] and event["start_sample"] <= sample:
            point = np.array(renderer.point(tensor[event["role"], :, event["start_sample"]]))
            cv2.line(
                image,
                tuple(point + [-12, -10]),
                tuple(point + [12, -10]),
                (55, 61, 68),
                4,
                cv2.LINE_AA,
            )
            cv2.line(image, tuple(point), tuple(point + [0, -10]), (55, 61, 68), 3, cv2.LINE_AA)
    if ball is not None:
        handler = np.full(tensor.shape[-1], -1)
        for k in range(min(sample + 1, tensor.shape[-1])):
            if np.isfinite(ball[:, k]).all():
                d = np.linalg.norm(tensor[:, :, k] - ball[:, k], axis=1)
                handler[k] = np.argmin(d) if d.min() < 7 else -1
                cv2.circle(image, renderer.point(ball[:, k]), 4, (25, 145, 255), -1, cv2.LINE_AA)
            if k > 0 and handler[k] >= 0 and handler[k - 1] >= 0 and handler[k] != handler[k - 1]:
                a, b = tensor[handler[k - 1], :, k - 1], tensor[handler[k], :, k]
                if np.linalg.norm(a - b) >= 4:
                    _dashed_line(image, renderer.point(a), renderer.point(b), (75, 90, 105))
    text(
        image,
        "Arrow: cut   Zig-zag: dribble   T: screen   Dashed: pass | Heuristic actions",
        (45, renderer.height - 28),
        0.55,
        (90, 103, 116),
    )
    return image


def render_diagram(ctx, tensor, ball, actions, path, title):
    cfg = ctx.config["render"]
    renderer = CourtRenderer(
        cfg["width"],
        cfg["height"],
        ctx.config["court"]["length"],
        ctx.config["court"]["width"],
        whiteboard=True,
    )
    fps = float(cfg["fps"] or ctx.fps)
    count = max(2, round(cfg["diagram_seconds"] * fps))
    with video_writer(path, fps, (cfg["width"], cfg["height"]), cfg["codec"]) as writer:
        for sample in np.linspace(0, tensor.shape[-1] - 1, count).astype(int):
            writer.write(diagram_frame(renderer, tensor, ball, actions, sample, title))


def title_card(width, height, title, subtitle=""):
    import cv2

    card = np.full((height, width, 3), (15, 21, 31), np.uint8)
    cv2.rectangle(
        card,
        (width // 2 - 55, height // 2 - 110),
        (width // 2 + 55, height // 2 - 104),
        (25, 145, 255),
        -1,
    )
    for message, y, size, color in [
        (title, height // 2 - 20, 1.8, (237, 243, 250)),
        (subtitle, height // 2 + 42, 0.7, (145, 163, 183)),
    ]:
        ascii_message = message.encode("ascii", "replace").decode()
        size = min(
            size,
            (width - 100)
            / max(1, cv2.getTextSize(ascii_message, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0][0]),
        )
        tw = cv2.getTextSize(ascii_message, cv2.FONT_HERSHEY_SIMPLEX, size, 2)[0][0]
        text(card, message, ((width - tw) // 2, y), size, color, 2)
    return card


def run(ctx: Context):
    import cv2

    cfg = ctx.config["render"]
    width, height, fps = cfg["width"], cfg["height"], float(cfg["fps"] or ctx.fps)
    tracking = pd.read_parquet(ctx.path("tracking.parquet"))
    frames = pd.read_parquet(ctx.path("frames.parquet")).set_index("frame")
    possessions = read_json(ctx.path("possessions.json"))
    playbook = read_json(ctx.path("playbook/index.json"))
    groups = {int(i): g for i, g in tracking.groupby("frame")}
    colors = dict(
        zip(ctx.config["teams"]["names"], map(bgr, ctx.config["teams"]["colors"]), strict=False)
    )
    margin = 24
    half = width // 2
    panel_width, panel_height = half - margin * 2, height - 190
    court = CourtRenderer(
        panel_width, panel_height, ctx.config["court"]["length"], ctx.config["court"]["width"]
    )
    trails, last_shot = defaultdict(deque), None
    trail_frames = max(1, round(cfg["trail_seconds"] * ctx.fps))
    title_count = max(1, round(cfg["title_seconds"] * fps))
    pos_by_frame = {}
    for pos in possessions:
        for f in range(pos["start_frame"], pos["end_frame"] + 1):
            pos_by_frame[f] = pos
    with video_writer(ctx.path("demo.mp4"), fps, (width, height), cfg["codec"]) as writer:
        card = title_card(width, height, "PlaybookVision", "Broadcast in -> Playbook out")
        for _ in range(title_count):
            writer.write(card)
        output_frame = 0
        for frame_id, original in iter_frames(ctx):
            rows = groups.get(frame_id, tracking.iloc[:0])
            meta = frames.loc[frame_id]
            if meta.shot_id != last_shot or not meta.main_view:
                trails.clear()
            last_shot = meta.shot_id
            for track_id in list(trails):
                while trails[track_id] and frame_id - trails[track_id][0][0] > trail_frames:
                    trails[track_id].popleft()
                if not trails[track_id]:
                    del trails[track_id]
            for row in rows[rows.valid_position].itertuples():
                trails[row.track_id].append((frame_id, row.x, row.y, row.team))
            canvas = np.full((height, width, 3), (15, 21, 31), np.uint8)
            text(canvas, "PLAYBOOKVISION", (margin, 49), 0.95, thickness=2)
            text(canvas, "BROADCAST / TRACKING", (margin, 88), 0.5, (143, 160, 181))
            text(canvas, "LIVE COURT / FEET", (half + margin, 88), 0.5, (143, 160, 181))
            broadcast = letterbox(
                annotate_broadcast(original, rows, colors), panel_width, panel_height
            )
            live = court.draw(rows, colors, trails, frame_id, trail_frames)
            canvas[110 : 110 + panel_height, margin : margin + panel_width] = broadcast
            canvas[110 : 110 + panel_height, half + margin : half + margin + panel_width] = live
            pos = pos_by_frame.get(frame_id)
            status = f"{frame_id / ctx.fps:06.1f}s | frame {frame_id} | "
            status += (
                f"{pos['offense_team']} offense | {pos['id']}" if pos else "No confirmed possession"
            )
            text(canvas, status, (margin, height - 42), 0.57)
            for i, (name, color) in enumerate(colors.items()):
                x = half + margin + i * panel_width // 2
                cv2.circle(canvas, (x + 8, height - 48), 7, color, -1, cv2.LINE_AA)
                text(canvas, name, (x + 24, height - 42), 0.55)
            if rows.empty or not rows.valid_position.any():
                text(
                    canvas,
                    "Court registration / main view unavailable",
                    (half + margin + 20, 150),
                    0.55,
                    (80, 170, 230),
                )
            # Duplicate/drop source frames to preserve wall-clock duration at custom FPS.
            target_count = round((frame_id + 1) * fps / ctx.fps)
            while output_frame < target_count:
                writer.write(canvas)
                output_frame += 1
        insufficient = playbook.get("insufficient_data", False)
        clusters = [] if insufficient else playbook["clusters"][: cfg["montage_top"]]
        card = title_card(
            width,
            height,
            "Playbook",
            playbook.get("evidence_status", "Exploratory prototypes; tactical validity unverified"),
        )
        for _ in range(title_count):
            writer.write(card)
        for cluster in clusters:
            card = title_card(
                width,
                height,
                cluster["name"],
                f"{cluster['offense_team']} | {cluster['count']} possessions | medoid prototype",
            )
            for _ in range(title_count):
                writer.write(card)
            capture = cv2.VideoCapture(str(ctx.path(cluster["diagram"])))
            try:
                if not capture.isOpened():
                    raise RuntimeError(f"Cannot read diagram: {cluster['diagram']}")
                while True:
                    ok, image = capture.read()
                    if not ok:
                        break
                    writer.write(letterbox(image, width, height))
            finally:
                capture.release()
        if not clusters:
            card = title_card(
                width,
                height,
                "More possessions needed",
                playbook.get(
                    "evidence_status",
                    "No repeated set met the configured cluster size and coverage thresholds",
                ),
            )
            for _ in range(title_count * 2):
                writer.write(card)
