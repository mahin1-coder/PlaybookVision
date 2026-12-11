"""Convert only fully acquired basketball sequences at their declared frame rates."""

import concurrent.futures
import hashlib
import json
import pathlib
import shutil
import subprocess
import time

import cv2
import imageio_ffmpeg

ROOT = pathlib.Path("/Volumes/Untitled/playbookvision-data/sportsmot")
out = ROOT / "mp4"
out.mkdir(exist_ok=True)
ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
rows = json.loads((ROOT / "basketball-metadata.json").read_text())
pending = {r["name"]: r for r in rows}
results = []


def one(r):
    d = r["seqinfo"]
    name = r["name"]
    length = int(d["seqlength"])
    dest = out / (name + ".mp4")
    temp = out / (name + ".partial.mp4")
    log = out / (name + ".ffmpeg.log")
    if not dest.exists():
        cmd = [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-y",
            "-framerate",
            d["framerate"],
            "-start_number",
            "1",
            "-i",
            str(ROOT / r["path"] / d["imdir"] / ("%06d" + d["imext"])),
            "-frames:v",
            str(length),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(temp),
        ]
        with log.open("w") as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
        temp.replace(dest)
    cap = cv2.VideoCapture(str(dest))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok, first = cap.read()
    cap.release()
    if not ok or count != length or abs(fps - float(d["framerate"])) > 1e-3:
        raise ValueError(f"{name}: conversion mismatch {count} {fps}")
    h = hashlib.sha256()
    with dest.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return {
        "name": name,
        "path": str(dest),
        "bytes": dest.stat().st_size,
        "sha256": h.hexdigest(),
        "frames": count,
        "fps": fps,
        "width": width,
        "height": height,
        "duration_seconds": count / fps,
        "source_sequence": r["path"],
    }


with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
    running = {}
    while pending or running:
        if shutil.disk_usage("/Users/m.mahin").free < 8_000_000_000:
            raise RuntimeError("Mac below 8GB floor; stop new work")
        for name, r in list(pending.items()):
            if len(running) >= 2:
                break
            d = r["seqinfo"]
            folder = ROOT / r["path"] / d["imdir"]
            length = int(d["seqlength"])
            if (
                folder.exists()
                and sum(
                    p.name.endswith(d["imext"]) and not p.name.startswith("._")
                    for p in folder.iterdir()
                )
                == length
            ):
                running[ex.submit(one, r)] = name
                del pending[name]
        for future, name in list(running.items()):
            if future.done():
                result = future.result()
                results.append(result)
                del running[future]
                (ROOT / "mp4-manifest.json").write_text(json.dumps(results, indent=2) + "\n")
                print("converted", len(results), "of", len(rows), name, flush=True)
        if pending or running:
            time.sleep(10)
print("all conversions verified", len(results), flush=True)
