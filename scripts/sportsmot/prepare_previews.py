"""Fetch public mirror metadata and one authorized classification preview per sequence."""

import concurrent.futures
import hashlib
import json
import pathlib
import ssl
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path("/Volumes/Untitled/playbookvision-data/sportsmot")
OUT = ROOT / "source-discovery"
MIRROR = "Hellfire98/sportsmot"
REV = "46518d42596065c0f9843f6711d9be6f351d11f2"
CONTEXT = ssl.create_default_context(cafile="/etc/ssl/cert.pem")


def get(url):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "PlaybookVision-research/1.0"}),
                timeout=45,
                context=CONTEXT,
            ) as r:
                return r.read()
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def save(url, p):
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists() and p.stat().st_size:
        return p.read_bytes()
    data = get(url)
    tmp = p.with_suffix(p.suffix + ".partial")
    tmp.write_bytes(data)
    tmp.replace(p)
    return data


inventory = []
for split in ["train", "val", "test"]:
    url = f"https://huggingface.co/api/datasets/{MIRROR}/tree/{REV}/{split}?limit=1000"
    data = save(url, OUT / (split + "-tree.json"))
    for item in json.loads(data):
        if item["type"] == "directory":
            inventory.append(
                {"mirror_split": split, "name": item["path"].split("/")[-1], "path": item["path"]}
            )
(OUT / "sequence-inventory.json").write_text(
    json.dumps({"mirror": MIRROR, "revision": REV, "sequences": inventory}, indent=2) + "\n"
)
print("inventory", len(inventory), flush=True)


def one(seq):
    url = f"https://huggingface.co/datasets/{MIRROR}/resolve/{REV}/{seq['path']}/img1/000001.jpg"
    p = OUT / "previews" / seq["mirror_split"] / (seq["name"] + ".jpg")
    try:
        b = save(url, p)
        return {
            **seq,
            "preview_path": str(p),
            "url": url,
            "bytes": len(b),
            "sha256": hashlib.sha256(b).hexdigest(),
        }
    except Exception as e:
        return {**seq, "url": url, "error": str(e)}


results = []
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    for r in ex.map(one, inventory):
        results.append(r)
        if len(results) % 10 == 0:
            print(
                "previews", len(results), "errors", sum("error" in x for x in results), flush=True
            )
(OUT / "previews.json").write_text(json.dumps(results, indent=2) + "\n")
print("done", len(results), "errors", sum("error" in x for x in results), flush=True)
