"""Download/extract Ubuntu 24.04 ARM build dependencies locally; no apt install."""

import json
import platform
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if platform.machine() != "aarch64":
    raise SystemExit("This build-dependency profile targets Ubuntu 24.04 aarch64")
directory = ROOT / "vendor/build-deps"
directory.mkdir(parents=True, exist_ok=True)
packages = [
    "libboost1.83-dev",
    "libboost-graph1.83-dev",
    "libboost-regex1.83-dev",
    "libboost-graph1.83.0",
    "libboost-regex1.83.0",
    "libfl-dev",
]
subprocess.run(["apt-get", "download", *packages], cwd=directory, check=True)
for deb in directory.glob("*.deb"):
    subprocess.run(["dpkg-deb", "-x", str(deb), str(directory / "root")], check=True)
(directory / "packages.json").write_text(json.dumps(packages, indent=2) + "\n")
