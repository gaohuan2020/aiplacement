"""Build the pinned CT DREAMPlace fork for ARM/CPU and record compatibility patches.

System packages are never installed. Boost headers are extracted locally from a
downloaded distro package. Python packages are managed by runtimes/ct/uv.lock.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def write_changed(path, text):
    if path.read_text() != text:
        path.write_text(text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--configure-only", action="store_true")
    args = p.parse_args()
    source = ROOT / "vendor/dreamplace-source"
    build = ROOT / "vendor/dreamplace-build"
    install = ROOT / "vendor/dreamplace-install"
    python = ROOT / "runtimes/ct/.venv/bin/python"
    if not (source / "CMakeLists.txt").exists():
        raise FileNotFoundError("Run scripts/fetch_upstreams.py --ct-tools first")
    # PyTorch >=2 requires C++17, Python 3.12 requires a recent pybind11.
    cmake = source / "CMakeLists.txt"
    text = cmake.read_text().replace("set(CMAKE_CXX_STANDARD 14)", "set(CMAKE_CXX_STANDARD 17)")
    write_changed(cmake, text)
    extension = source / "cmake/TorchExtension.cmake"
    text = extension.read_text().replace(
        "add_subdirectory(thirdparty/pybind11)", "find_package(pybind11 CONFIG REQUIRED)"
    )
    write_changed(extension, text)
    header = source / "dreamplace/ops/utility/src/torch.h"
    text = header.read_text()
    if "#undef assert_msg" not in text:
        text = text.replace(
            "#include <torch/extension.h>",
            "#ifdef assert_msg\n#undef assert_msg\n#endif\n#include <torch/extension.h>",
        )
    write_changed(header, text)
    nonlinear = source / "dreamplace/NonLinearPlace.py"
    write_changed(
        nonlinear,
        nonlinear.read_text().replace(
            "optimizer.zero_grad()", "optimizer.zero_grad(set_to_none=False)"
        ),
    )
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PATH"] = str(python.parent) + os.pathsep + env["PATH"]
    pybind = subprocess.check_output(
        [str(python), "-m", "pybind11", "--cmakedir"], text=True
    ).strip()
    abi = subprocess.check_output(
        [str(python), "-c", "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))"], text=True
    ).strip()
    command = [
        "cmake",
        "-S",
        str(source),
        "-B",
        str(build),
        "-G",
        "Ninja",
        f"-DCMAKE_INSTALL_PREFIX={install}",
        f"-DPYTHON_EXECUTABLE={python}",
        f"-Dpybind11_DIR={pybind}",
        f"-DCMAKE_CXX_ABI={abi}",
        f"-DBOOST_ROOT={ROOT / 'vendor/build-deps/root/usr'}",
        f"-DBOOST_LIBRARYDIR={ROOT / 'vendor/build-deps/root/usr/lib/aarch64-linux-gnu'}",
        f"-DFLEX_INCLUDE_DIR={ROOT / 'vendor/build-deps/root/usr/include'}",
        "-DCMAKE_BUILD_TYPE=Release",
    ]
    subprocess.run(command, check=True, env=env)
    if not args.configure_only:
        subprocess.run(
            ["cmake", "--build", str(build), "--parallel", str(args.jobs)], check=True, env=env
        )
        subprocess.run(["cmake", "--install", str(build)], check=True, env=env)
    diff = subprocess.check_output(["git", "-C", str(source), "diff"], text=True)
    (ROOT / "runtimes/ct/dreamplace-compat.patch").write_text(diff)
    (ROOT / "runtimes/ct/dreamplace-build.json").write_text(
        json.dumps(
            {
                "sha": subprocess.check_output(
                    ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
                ).strip(),
                "command": command,
                "cpu_only": True,
                "installed": not args.configure_only,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
