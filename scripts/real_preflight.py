"""Record real-footage preflight without running analysis or creating heavy outputs."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

SYNTHETIC_SHA256 = "375d2317ec8257428fea4c1aec5c5de5ca57018bb6fa139fa62fc88505a4fdd5"
MIN_FREE_BYTES = 8_000_000_000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    mount = Path("/Volumes/Untitled")
    data = mount / "playbookvision-data"
    clip = data / "real_game_01.mp4"
    rows: list[tuple[str, bool, str]] = []
    mounted = mount.is_mount()
    rows.append(("External volume mounted", mounted, str(mount)))
    writable = False
    probe_note = "Not attempted: mounted project-data directory unavailable"
    if mounted and data.is_dir():
        probe = None
        try:
            # Touch only an owned, temporary probe inside the authorized data tree.
            with tempfile.NamedTemporaryFile(
                prefix=".pbv-preflight-", dir=data, delete=False
            ) as stream:
                probe = Path(stream.name)
                stream.write(b"PlaybookVision writability probe\n")
                stream.flush()
                os.fsync(stream.fileno())
            writable = True
            probe_note = "Create/write/fsync succeeded; owned temporary probe removed"
        except OSError as error:
            probe_note = f"{type(error).__name__}: {error}"
        finally:
            if probe is not None:
                probe.unlink(missing_ok=True)
    rows.append(("External project directory writable", writable, probe_note))
    free = shutil.disk_usage(repo).free
    rows.append(
        (
            "Mac free space >= 8 GB",
            free >= MIN_FREE_BYTES,
            f"{free} bytes ({free / 1e9:.3f} GB); minimum {MIN_FREE_BYTES} bytes",
        )
    )
    exists = clip.is_file()
    rows.append(("Requested real clip exists", exists, str(clip)))
    clip_sha = sha256(clip) if exists else None
    rows.append(
        (
            "Clip checksum differs from synthetic",
            bool(clip_sha and clip_sha != SYNTHETIC_SHA256),
            clip_sha or "UNAVAILABLE: requested clip does not exist",
        )
    )
    fixture = repo / "data/sample.mp4"
    fixture_sha = sha256(fixture) if fixture.is_file() else None
    rows.append(
        (
            "Original synthetic fixture preserved",
            fixture_sha == SYNTHETIC_SHA256,
            fixture_sha or "UNAVAILABLE",
        )
    )
    passed = all(ok for _, ok, _ in rows)
    output = [
        "# Real-footage preflight",
        "",
        f"Recorded: {datetime.now(ZoneInfo('America/Chicago')).isoformat()}",
        "",
        f"Result: **{'PASS' if passed else 'FAIL — stop before analysis'}**",
        "",
        "| Check | Result | Evidence |",
        "| --- | --- | --- |",
    ]
    output += [
        f"| {name} | {'PASS' if ok else 'FAIL'} | {note.replace('|', '/')} |"
        for name, ok, note in rows
    ]
    output += ["", "## Video metadata", "", f"Requested input: `{clip}`", ""]
    if exists:
        try:
            import cv2

            cap = cv2.VideoCapture(str(clip))
            try:
                fps, frames = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if not cap.isOpened() or fps <= 0 or frames <= 0:
                    raise ValueError("Cannot decode valid video metadata")
                output += [
                    f"SHA-256: `{clip_sha}`",
                    f"Duration: {frames / fps:.6f} seconds",
                    f"FPS: {fps:.9f}",
                    f"Frames: {frames}",
                    f"Resolution: {int(cap.get(3))} x {int(cap.get(4))}",
                    f"DEV frame interval: [0, {int(frames * 0.6)})",
                    f"EVAL frame interval: [{int(frames * 0.6)}, {frames})",
                ]
            finally:
                cap.release()
        except (ImportError, ValueError) as error:
            passed = False
            output[4] = "Result: **FAIL — stop before analysis**"
            output.append(f"Metadata unavailable: {error}")
    else:
        output.append(
            "SHA-256, duration, FPS, resolution and DEV/EVAL split are unmeasurable: input absent."
        )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(output) + "\n")
    print("\n".join(output))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
