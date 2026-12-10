"""OpenCV landmark annotation and Ultralytics court pose dataset export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from .common import read_json, write_json
from .court import court_keypoints


def export_pose_dataset(video: Path, annotations: dict, dataset: Path):
    import cv2

    names = list(court_keypoints())
    capture = cv2.VideoCapture(str(video))
    try:
        for i, row in enumerate(annotations["frames"]):
            split = "val" if i % 5 == 4 else "train"
            images, labels = dataset / "images" / split, dataset / "labels" / split
            images.mkdir(parents=True, exist_ok=True)
            labels.mkdir(parents=True, exist_ok=True)
            capture.set(cv2.CAP_PROP_POS_FRAMES, row["frame"])
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Cannot read annotation frame {row['frame']}")
            height, width = frame.shape[:2]
            stem = f"{video.stem}_{row['frame']:07d}"
            if not cv2.imwrite(str(images / f"{stem}.jpg"), frame):
                raise RuntimeError("Cannot save training frame")
            fields = ["0", ".5", ".5", "1", "1"]
            for name in names:
                if name in row["points"]:
                    x, y = row["points"][name]
                    fields.extend([f"{x / width:.7f}", f"{y / height:.7f}", "2"])
                else:
                    fields.extend(["0", "0", "0"])
            (labels / f"{stem}.txt").write_text(" ".join(fields) + "\n")
    finally:
        capture.release()
    (dataset / "court.yaml").write_text(
        yaml.safe_dump(
            dict(
                path=str(dataset.resolve()),
                train="images/train",
                val="images/val",
                kpt_shape=[len(names), 3],
                flip_idx=list(range(len(names))),
                names={0: "court"},
                kpt_names={0: names},
            ),
            sort_keys=False,
        )
    )


def label_video(video, out, frames, dataset=None):
    import cv2

    from .render import CourtRenderer, text

    if not frames or any(i < 0 for i in frames):
        raise ValueError("Provide nonnegative frame numbers")
    video, out = Path(video).resolve(), Path(out)
    annotations = read_json(out) if out.exists() else dict(video=str(video), frames=[])
    if annotations.get("video") and Path(annotations["video"]).resolve() != video:
        raise ValueError("Annotation file belongs to a different video")
    previous = {r["frame"]: r for r in annotations["frames"]}
    names, canonical = list(court_keypoints()), court_keypoints()
    renderer = CourtRenderer(500, 400)
    capture = cv2.VideoCapture(str(video))
    window = "PlaybookVision court labeling"
    try:
        for frame_id in frames:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Cannot read frame {frame_id}")
            scale = min(1.0, 1200 / frame.shape[1])
            shown = cv2.resize(frame, None, fx=scale, fy=scale)
            points = dict(previous.get(frame_id, {}).get("points", {}))
            current = [0]

            def click(
                event, x, y, flags, param, shown=shown, current=current, points=points, scale=scale
            ):
                if (
                    event == cv2.EVENT_LBUTTONDOWN
                    and x < shown.shape[1]
                    and y < shown.shape[0]
                    and current[0] < len(names)
                ):
                    points[names[current[0]]] = [x / scale, y / scale]
                    current[0] += 1

            cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(window, click)
            while True:
                canvas = np.full((max(shown.shape[0], 500), shown.shape[1] + 500, 3), 22, np.uint8)
                canvas[: shown.shape[0], : shown.shape[1]] = shown
                inset = renderer.base.copy()
                name = names[current[0]] if current[0] < len(names) else "DONE"
                if name in canonical:
                    cv2.circle(inset, renderer.point(canonical[name]), 9, (20, 145, 255), -1)
                canvas[:400, shown.shape[1] :] = inset
                for k, xy in points.items():
                    p = tuple((np.array(xy) * scale).astype(int))
                    cv2.circle(canvas, p, 5, (60, 230, 100), -1)
                    text(canvas, k, (p[0] + 6, p[1]), 0.33)
                x = shown.shape[1] + 15
                text(canvas, f"Frame {frame_id}: {name}", (x, 425), 0.5)
                text(canvas, "Click matching orange landmark", (x, 450), 0.5)
                text(canvas, "N skip point | F skip frame | S save | Q quit", (x, 478), 0.40)
                cv2.imshow(window, canvas)
                key = cv2.waitKey(30) & 0xFF
                if key == ord("n"):
                    current[0] = min(len(names), current[0] + 1)
                elif key in (8, 127):
                    current[0] = max(0, current[0] - 1)
                    points.pop(names[current[0]], None)
                elif key == ord("f"):
                    break
                elif key == ord("s") and len(points) >= 4:
                    previous[frame_id] = dict(frame=frame_id, points=points)
                    annotations["frames"] = [previous[k] for k in sorted(previous)]
                    write_json(out, annotations)
                    break
                elif key in (ord("q"), 27):
                    if dataset:
                        export_pose_dataset(video, annotations, Path(dataset))
                    return
                elif cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    return
        if dataset:
            export_pose_dataset(video, annotations, Path(dataset))
    finally:
        capture.release()
        cv2.destroyAllWindows()
