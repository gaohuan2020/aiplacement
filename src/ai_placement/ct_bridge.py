"""Optional external PLC evaluator, isolated from the PyTorch environment.

The public PLC binary is a separately distributed executable. Probe its ELF
architecture before launching, and bound the entire worker lifetime by timeout.
"""

import os
import platform
import signal
import struct
import subprocess
import sys
from pathlib import Path


def binary_architecture(path):
    with Path(path).open("rb") as f:
        header = f.read(20)
    if len(header) < 20 or header[:4] != b"\x7fELF":
        raise ValueError("PLC executable must be an ELF binary")
    machine = struct.unpack("<H" if header[5] == 1 else ">H", header[18:20])[0]
    return {62: "x86_64", 183: "aarch64"}.get(machine, f"elf-{machine}")


def evaluate_plc(netlist, placement, binary, timeout=60):
    binary = Path(binary).resolve()
    architecture = binary_architecture(binary)
    if architecture != platform.machine():
        raise RuntimeError(f"PLC binary is {architecture}, host is {platform.machine()}")
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        str(Path(netlist).resolve()),
        str(Path(placement).resolve()),
        str(binary),
    ]
    process = subprocess.Popen(
        command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command, stdout, stderr)
    finally:
        # Includes the binary child, which inherits this dedicated process group.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    import json

    return json.loads(stdout.strip().splitlines()[-1])


def _worker():
    import importlib
    import json
    import re
    import signal

    # Bound socket.accept even if PLC fails during initialization.
    signal.alarm(55)
    root = Path(__file__).resolve().parents[2] / "vendor/circuit_training"
    sys.path.insert(0, str(root))
    plc_client = importlib.import_module("circuit_training.environment.plc_client")
    plc_client.FLAGS(["ai-placement", f"--plc_wrapper_main={sys.argv[3]}"])
    plc = plc_client.PlacementCost(sys.argv[1])
    success = False
    try:
        text = Path(sys.argv[2]).read_text()

        def numbers(pattern):
            match = re.search(pattern, text)
            if not match:
                raise ValueError(f"Missing PLC metadata: {pattern}")
            return [float(v) for v in match.groups()]

        plc.set_canvas_size(*numbers(r"# Width\s*:\s*([\d.eE+-]+)\s+Height\s*:\s*([\d.eE+-]+)"))
        cols, rows = numbers(r"# Columns\s*:\s*(\d+)\s+Rows\s*:\s*(\d+)")
        plc.set_placement_grid(int(cols), int(rows))
        for pattern, method in [
            (
                r"# Routes per micron, hor\s*:\s*([\d.eE+-]+)\s+ver\s*:\s*([\d.eE+-]+)",
                plc.set_routes_per_micron,
            ),
            (
                r"# Routes used by macros, hor\s*:\s*([\d.eE+-]+)\s+ver\s*:\s*([\d.eE+-]+)",
                plc.set_macro_routing_allocation,
            ),
        ]:
            method(*numbers(pattern))
        plc.restore_placement(sys.argv[2])
        print(
            json.dumps(
                {
                    "wirelength": plc.get_wirelength(),
                    "wirelength_cost": plc.get_cost(),
                    "congestion_cost": plc.get_congestion_cost(),
                    "density_cost": plc.get_density_cost(),
                }
            )
        )
        success = True
    except Exception:
        import traceback

        traceback.print_exc()
    finally:
        plc.__del__()
        # plc_client defines a non-idempotent __del__, so terminate after explicit cleanup.
        import os

        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0 if success else 1)


if __name__ == "__main__":
    _worker()
