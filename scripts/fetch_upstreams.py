"""Fetch exact source revisions; never installs into the system Python."""

import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOS = {
    "chipdiffusion": (
        "https://github.com/vint-1/chipdiffusion.git",
        "6973e90ee1afc345b56da486bbf7dc9772ada1a4",
    ),
    "circuit_training": (
        "https://github.com/google-research/circuit_training.git",
        "c417a3a13f40867b649c719c03daaf1b39a909bc",
    ),
}
parser = argparse.ArgumentParser()
parser.add_argument("--ct-tools", action="store_true")
args = parser.parse_args()
if args.ct_tools:
    REPOS.update(
        {
            "macroplacement": (
                "https://github.com/TILOS-AI-Institute/MacroPlacement.git",
                "20eddb6b35232e86e6008b9deec8da77633a2f07",
            ),
            "dreamplace-source": (
                "https://github.com/esonghori/DREAMPlace.git",
                "2835324ee0c23460cf0d5db3aa8927edd2a00887",
            ),
        }
    )
for name, (url, sha) in REPOS.items():
    target = ROOT / "vendor" / name
    if not target.exists():
        subprocess.run(
            ["git", "clone", "--no-checkout", "--filter=blob:none", url, str(target)], check=True
        )
        subprocess.run(["git", "-C", str(target), "checkout", sha], check=True)
        if name == "dreamplace-source":
            subprocess.run(
                ["git", "-C", str(target), "submodule", "update", "--init", "--recursive"],
                check=True,
            )
        if name == "macroplacement":
            subprocess.run(
                ["git", "-C", str(target), "sparse-checkout", "init", "--cone"], check=True
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(target),
                    "sparse-checkout",
                    "set",
                    "CodeElements/Plc_client",
                    "CodeElements/Clustering/src/utils",
                ],
                check=True,
            )
    actual = subprocess.check_output(
        ["git", "-C", str(target), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != sha:
        raise SystemExit(f"{name}: expected {sha}, found {actual}; refusing to overwrite checkout")
    print(name, actual, flush=True)
