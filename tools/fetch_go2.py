"""Materialize only the pinned public Go2 XML and meshes. No vendor/model files in Git."""

import argparse
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = "https://github.com/kkmjj0721/quadruped_supermimic.git"
REV = "d99806156e22874ad5c5244399368cc302e8ffc5"
TREE = "3e4b46acaf89ce7e575419f936db56095270de61"
SUB = "src/assets/robots/go2/xmls"


def fetch(source):
    with tempfile.TemporaryDirectory() as tmp:

        def git(*args):
            return subprocess.check_output(["git", "-C", tmp, *args])

        git("init", "-q")
        git("fetch", "--depth", "1", source, REV)
        if git("rev-parse", "FETCH_HEAD:" + SUB).decode().strip() != TREE:
            raise RuntimeError("Unexpected asset tree")
        for name in (
            git("ls-tree", "-r", "--name-only", "FETCH_HEAD", SUB).decode().splitlines()
        ):
            p = ROOT / "supermimic" / name
            data = git("show", "FETCH_HEAD:" + name)
            if p.exists() and p.read_bytes() != data:
                raise FileExistsError(p)
            p.parent.mkdir(exist_ok=True, parents=True)
            p.write_bytes(data)
        print("Go2 asset tree verified", TREE)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--source",
        default=ORIGIN,
        help="Git checkout or URL containing the pinned revision",
    )
    fetch(ap.parse_args().source)
