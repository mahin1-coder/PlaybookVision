"""Basketball-only resumable SportsMOT acquisition; LFS integrity + SHA256 records."""

import concurrent.futures
import configparser
import hashlib
import json
import pathlib
import re
import shutil
import ssl
import threading
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path("/Volumes/Untitled/playbookvision-data/sportsmot")
SRC = ROOT / "source-discovery"
MIRROR = "Lekim89/sportsmot"
REV = "2993b47d4369fa70ea70afc8bc63b5964e556a81"
CTX = ssl.create_default_context(cafile="/etc/ssl/cert.pem")
LOCK = threading.Lock()
LOG = ROOT / "download-manifest.jsonl"
rows = [
    r for r in json.loads((SRC / "classification.json").read_text()) if r["sport"] == "basketball"
]
known = {}
if LOG.exists():
    for line in LOG.read_text().splitlines():
        try:
            r = json.loads(line)
            known[r["relative_path"]] = r
        except Exception:
            pass
STOP = threading.Event()
RATE_LOCK = threading.Lock()
NEXT_REQUEST = 0.0
COOLDOWN_UNTIL = 0.0


def wait_for_request_slot():
    global NEXT_REQUEST
    while True:
        if STOP.is_set():
            raise RuntimeError("acquisition stopped")
        with RATE_LOCK:
            now = time.monotonic()
            allowed = max(NEXT_REQUEST, COOLDOWN_UNTIL)
            if now >= allowed:
                NEXT_REQUEST = (
                    now + 0.125
                )  # 8 resolver requests/s, below anonymous 3000/300s allowance.
                return
            delay = min(1.0, allowed - now)
        time.sleep(delay)


def respect_rate_limit(headers, path):
    global COOLDOWN_UNTIL
    reset = re.search(r"(?:^|;)t=(\d+)", headers.get("RateLimit", ""))
    value = headers.get("Retry-After", "")
    seconds = float(value) if value.isdigit() else float(reset.group(1)) if reset else 60.0
    seconds = max(1.0, seconds) + 1.0
    with RATE_LOCK:
        COOLDOWN_UNTIL = max(COOLDOWN_UNTIL, time.monotonic() + seconds)
    with LOCK:
        with (ROOT / "rate-limit-events.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    {
                        "path": path,
                        "wait_seconds": seconds,
                        "ratelimit": headers.get("RateLimit"),
                        "retry_after": value,
                    }
                )
                + "\n"
            )
    print("server cooldown", seconds, "seconds", flush=True)


def fetch(path, kind, expected=None, optional=False):
    if shutil.disk_usage("/Users/m.mahin").free < 8_000_000_000:
        STOP.set()
        raise RuntimeError("Mac below 8GB floor; stop new work")
    if STOP.is_set():
        raise RuntimeError("acquisition stopped")
    p = ROOT / path
    url = f"https://huggingface.co/datasets/{MIRROR}/resolve/{REV}/{path}"
    prior = known.get(path)
    if p.exists() and prior and p.stat().st_size == prior["bytes"]:
        # Hash on resume as well; no reliance on file size alone.
        if hashlib.sha256(p.read_bytes()).hexdigest() == prior["sha256"]:
            return prior
    error = ""
    for attempt in range(3):
        try:
            wait_for_request_slot()
            with urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "PlaybookVision-research/1.0"}),
                context=CTX,
                timeout=40,
            ) as r:
                b = r.read()
            if kind == "frame" and not b.startswith(b"\xff\xd8"):
                raise ValueError("expected JPEG")
            digest = hashlib.sha256(b).hexdigest()
            if expected and digest != expected:
                raise ValueError("LFS SHA256 mismatch")
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(p.name + ".partial")
            tmp.write_bytes(b)
            tmp.replace(p)
            record = {
                "relative_path": path,
                "bytes": len(b),
                "sha256": digest,
                "source": MIRROR,
                "revision": REV,
                "url": url,
                "kind": kind,
            }
            with LOCK:
                with LOG.open("a") as f:
                    f.write(json.dumps(record) + "\n")
            return record
        except urllib.error.HTTPError as e:
            error = f"HTTP {e.code}"
            if optional and e.code == 404:
                return {"relative_path": path, "missing": True, "error": error}
            if e.code == 429:
                respect_rate_limit(e.headers, path)
        except Exception as e:
            error = str(e)
        if attempt < 2:
            time.sleep(2**attempt)
    raise RuntimeError(f"{path}: {error}")


def meta(row):
    path = row["path"]
    fetch(path + "/seqinfo.ini", "seqinfo")
    p = configparser.ConfigParser()
    p.read(ROOT / path / "seqinfo.ini")
    d = dict(p["Sequence"])
    gt = fetch(path + "/gt/gt.txt", "gt", optional=row["mirror_split"] == "test")
    return {**row, "seqinfo": d, "gt_missing": bool(gt.get("missing"))}


metadata = []
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    for r in ex.map(meta, rows):
        metadata.append(r)
        print("metadata", len(metadata), r["name"], r["seqinfo"].get("seqlength"), flush=True)
(ROOT / "basketball-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
jobs = []
for r in metadata:
    d = r["seqinfo"]
    jobs.extend(
        (r["path"] + "/" + d["imdir"] + "/" + f"{i:06d}" + d["imext"])
        for i in range(1, int(d["seqlength"]) + 1)
    )
print("total_frame_jobs", len(jobs), flush=True)
errors = []
completed = 0
started = time.monotonic()


def one(path):
    try:
        fetch(path, "frame")
        return path, None
    except Exception as e:
        return path, str(e)


with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
    for path, error in ex.map(one, jobs):
        completed += 1
        if error:
            errors.append({"path": path, "error": error})
        if completed % 200 == 0:
            status = {
                "completed": completed,
                "total": len(jobs),
                "errors": len(errors),
                "elapsed_seconds": round(time.monotonic() - started),
                "mac_free_bytes": shutil.disk_usage("/Users/m.mahin").free,
            }
            print(json.dumps(status), flush=True)
            (ROOT / "download-status.json").write_text(json.dumps(status, indent=2) + "\n")
            (ROOT / "download-errors.json").write_text(json.dumps(errors, indent=2) + "\n")
(ROOT / "download-errors.json").write_text(json.dumps(errors, indent=2) + "\n")
print("finished", completed, "errors", len(errors), flush=True)
