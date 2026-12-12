import hashlib
import io
from concurrent.futures import ThreadPoolExecutor

import pytest

from playbookvision.models import download_verified


def test_failed_integrity_check_preserves_existing_model(tmp_path, monkeypatch):
    target = tmp_path / "model.pt"
    target.write_bytes(b"prior content")
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: io.BytesIO(b"bad download"))
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        download_verified(
            "https://example.test/model", target, hashlib.sha256(b"expected").hexdigest()
        )
    assert target.read_bytes() == b"prior content"
    assert not list(tmp_path.glob("*.download"))


def test_concurrent_model_downloads_are_atomic(tmp_path, monkeypatch):
    content = b"valid model payload"
    expected = hashlib.sha256(content).hexdigest()
    target = tmp_path / "model.pt"
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: io.BytesIO(content))
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda _: download_verified("https://example.test/model", target, expected),
                range(2),
            )
        )
    assert results == [target, target]
    assert target.read_bytes() == content
    assert not list(tmp_path.glob("*.download"))
