"""Near-duplicate chains must end up in one image group (no leakage across dev partitions)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_slake_dev_pool import image_groups  # noqa: E402


def test_near_duplicate_chain_forms_one_group():
    hashes = {"a.jpg": "0000000000000000", "b.jpg": "0000000000000001",   # a~b: 1 bit
              "c.jpg": "0000000000000003", "d.jpg": "ffffffffffffffff"}   # b~c: 1 bit; d far from all
    g = image_groups(hashes, bits=1)
    assert g["a.jpg"] == g["b.jpg"] == g["c.jpg"] != g["d.jpg"]
