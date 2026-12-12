"""Verify source equivalence, licenses, absence of data, and wheel CLI import."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--wheel", type=Path, required=True)
p.add_argument("--extract", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
with zipfile.ZipFile(a.wheel) as z:
    names = z.namelist()
    assert "playbookvision/vendor/kalicalib/LICENSE.txt" in names
    assert any(name.endswith(".dist-info/licenses/LICENSE") for name in names)
    forbidden = [
        n
        for n in names
        if Path(n).suffix.lower() in [".pt", ".pth", ".mp4", ".mov", ".parquet", ".npy", ".npz"]
    ]
    assert not forbidden
    count = 0
    for name in names:
        if name.startswith("playbookvision/") and name.endswith(".py"):
            assert z.read(name) == (Path("src") / name).read_bytes(), name
            count += 1
    a.extract.mkdir(parents=True, exist_ok=True)
    for name in names:
        target = a.extract / name
        assert target.resolve().is_relative_to(a.extract.resolve())
        if not name.endswith("/"):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(name))
env = os.environ.copy()
env["PYTHONPATH"] = str(a.extract.resolve())
code = 'import playbookvision; from typer.testing import CliRunner; from playbookvision.cli import app; assert playbookvision.__version__ == "0.2.0"; r=CliRunner().invoke(app,["--help"]); assert r.exit_code == 0; print(playbookvision.__file__)'
result = subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip()
assert str(a.extract.resolve()) in result
report = {
    "wheel": str(a.wheel),
    "sha256": hashlib.sha256(a.wheel.read_bytes()).hexdigest(),
    "version": "0.2.0",
    "runtime_source_files_byte_matched": count,
    "core_and_vendor_licenses_present": True,
    "forbidden_assets": forbidden,
    "wheel_cli_imported_from": result,
}
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
