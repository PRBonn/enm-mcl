"""Download the authors' test sequences and released map model (checked by SHA-256).

Usage: fetch_data.py <data dir> <results dir>
"""
import hashlib
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import requests

BASE = "https://www.ipb.uni-bonn.de/html/projects/kuang2025icra/"
SHA256 = {
    "enm_map.pth": "d34c1127c62fa7c46b7e2f1999d85959ac76e68f56c0379fd510d1a23a3109ef",
    "ipblab.zip": "7e198f21a97213101dd224713080555ddf7a2925ce692a02387d07bd674f0f8f",
}


def download(name, target):
    """Fetch one file and stop if its checksum is not the expected one."""
    print(f"[fetch] {BASE}{name}", flush=True)
    digest = hashlib.sha256()
    with requests.get(BASE + name, stream=True, timeout=60) as reply:
        reply.raise_for_status()
        with open(target, "wb") as out:
            for block in reply.iter_content(1 << 20):
                digest.update(block)
                out.write(block)
    if digest.hexdigest() != SHA256[name]:
        sys.exit(f"[fetch] checksum of {name} differs")


def main():
    """Fetch only what is missing; the 1.5 GB of mapping scans are not unpacked."""
    data, results = Path(sys.argv[1]), Path(sys.argv[2])
    with tempfile.TemporaryDirectory(dir=data) as tmp:
        if not (results / "enm_map.pth").exists():
            download("enm_map.pth", Path(tmp) / "map")
            shutil.move(Path(tmp) / "map", results / "enm_map.pth")
        if not (data / "ipblab/loc_test/test5/seq_5.json").exists():
            download("ipblab.zip", Path(tmp) / "zip")
            with zipfile.ZipFile(Path(tmp) / "zip") as archive:
                wanted = [n for n in archive.namelist() if "/mapping/" not in n]
                archive.extractall(data, wanted)


if __name__ == "__main__":
    main()
