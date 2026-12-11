import concurrent.futures
import hashlib
import json
import pathlib
import ssl
import time
import urllib.error
import urllib.request

OUT = pathlib.Path("/Volumes/Untitled/playbookvision-data/sportsmot/source-discovery")
rows = json.loads((OUT / "previews.json").read_text())
mirror = "Lekim89/sportsmot"
revision = "2993b47d4369fa70ea70afc8bc63b5964e556a81"
ctx = ssl.create_default_context(cafile="/etc/ssl/cert.pem")


def one(row):
    if "error" not in row:
        return row
    old = row.copy()
    url = (
        f"https://huggingface.co/datasets/{mirror}/resolve/{revision}/{row['path']}/img1/000001.jpg"
    )
    p = OUT / "previews" / row["mirror_split"] / (row["name"] + ".jpg")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30, context=ctx) as r:
                b = r.read()
            if not b.startswith(b"\xff\xd8"):
                raise ValueError("not a JPEG")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b)
            return {
                k: v
                for k, v in {
                    **row,
                    "preview_path": str(p),
                    "url": url,
                    "bytes": len(b),
                    "sha256": hashlib.sha256(b).hexdigest(),
                    "first_mirror_error": old["error"],
                }.items()
                if k != "error"
            }
        except Exception as e:
            if attempt == 2:
                return {**row, "fallback_error": str(e)}
            time.sleep(2**attempt)


result = []
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    for row in ex.map(one, rows):
        result.append(row)
        (OUT / "previews-complete.json").write_text(json.dumps(result, indent=2) + "\n")
        if len(result) % 20 == 0:
            print("previews", len(result), "errors", sum("error" in x for x in result), flush=True)
print("done", len(result), "errors", sum("error" in x for x in result), flush=True)
