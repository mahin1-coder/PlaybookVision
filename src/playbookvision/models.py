"""Verified public model downloads, shared caches, and platform certificate stores."""

from __future__ import annotations

import hashlib
import os
import ssl
import tempfile
import urllib.request
from pathlib import Path

COCO_SHA256 = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
COCO_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
PLAYER_SHA256 = "7dab6c646ddd7776e7ecd5c2eb226e08cf5ec70b398ae9b504341a84c21f1bf0"
PLAYER_URL = (
    "https://github.com/mahin1-coder/PlaybookVision/releases/download/models-v1/pbv-player-v1.pt"
)


def cache_root(ctx):
    path = Path(os.environ.get("PBV_MODEL_DIR", ctx.out.parent / ".pbv-models"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_verified(url, path, sha256):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and _sha(path) == sha256:
        return path
    configured = os.environ.get("SSL_CERT_FILE")
    system = Path(configured) if configured else Path("/etc/ssl/cert.pem")
    context = ssl.create_default_context(cafile=str(system) if system.is_file() else None)
    descriptor, name = tempfile.mkstemp(prefix=".pbv-model-", suffix=".download", dir=path.parent)
    temporary = Path(name)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "PlaybookVision/0.2 research"})
        digest = hashlib.sha256()
        with (
            os.fdopen(descriptor, "wb") as target,
            urllib.request.urlopen(request, timeout=30, context=context) as source,
        ):
            for chunk in iter(lambda: source.read(1 << 20), b""):
                digest.update(chunk)
                target.write(chunk)
            target.flush()
            os.fsync(target.fileno())
        if digest.hexdigest() != sha256:
            raise RuntimeError(f"Published model checksum mismatch: {path.name}")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def player_model_path(ctx, model):
    # Pin distributed research/COCO models; custom paths remain caller-controlled.
    known = {
        "pbv-player-v1.pt": (PLAYER_URL, PLAYER_SHA256),
        "yolo11n.pt": (COCO_URL, COCO_SHA256),
    }
    if str(model) in known:
        url, expected = known[str(model)]
        return str(download_verified(url, cache_root(ctx) / str(model), expected))
    return model
