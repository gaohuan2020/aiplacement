import struct

import pytest

from ai_placement.ct_bridge import binary_architecture


def test_elf_architecture_probe(tmp_path):
    for code, name in [(62, "x86_64"), (183, "aarch64")]:
        header = bytearray(20)
        header[:4] = b"\x7fELF"
        header[5] = 1
        header[18:20] = struct.pack("<H", code)
        path = tmp_path / name
        path.write_bytes(header)
        assert binary_architecture(path) == name
    (tmp_path / "bad").write_text("not executable")
    with pytest.raises(ValueError):
        binary_architecture(tmp_path / "bad")
