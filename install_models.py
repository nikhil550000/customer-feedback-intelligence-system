"""Install a published, checksum-pinned checkpoint without running training."""

import argparse
import hashlib
import shutil
import tempfile
import zipfile
from pathlib import Path
from urllib.request import urlopen

from feedback.inference import CHECKPOINTS, COMMON, TOKENIZERS

BASE = "https://github.com/nikhil550000/customer-feedback-intelligence-system/releases/download/retail-v1"
ARCHIVES = {
    "distilroberta": (
        "retail-fast.zip",
        "6db3dc4f096a4b2a7346ddcb882578c6c9d1ef967d8a9b08633dec7ca6922621",
    ),
    "deberta": (
        "retail-balanced.zip",
        "e83b0d5f93093df0c02d6efe0f944ef8aeb64d2e0c7ce338feb735adc66b4764",
    ),
}


def install(key, local_dir=None):
    target = CHECKPOINTS[key]
    name, sha = ARCHIVES[key]
    if target.exists():
        raise FileExistsError(
            f"{target} already exists. Move it aside to install a fresh copy."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        path = Path(tmp) / name
        if local_dir is None:
            print(f"Downloading {name}…", flush=True)
            with (
                urlopen(f"{BASE}/{name}", timeout=90) as source,
                path.open("wb") as output,
            ):
                shutil.copyfileobj(source, output)
        else:
            path = Path(local_dir) / name
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                raise ValueError(f"Checksum mismatch for {name}. No files installed.")
            stream.seek(0)
            unpacked = Path(tmp) / "checkpoint"
            with zipfile.ZipFile(stream) as archive:
                if not {*COMMON, TOKENIZERS[key]}.issubset(archive.namelist()):
                    raise ValueError("Incomplete checkpoint")
                archive.extractall(unpacked)
        unpacked.rename(target)
    print(f"Verified and installed {key} at {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=ARCHIVES, nargs="?", default="distilroberta")
    parser.add_argument(
        "--from-dir",
        type=Path,
        help="Use a previously downloaded release ZIP in this folder",
    )
    args = parser.parse_args()
    try:
        install(args.model, args.from_dir)
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        parser.exit(1, f"{error}\n")
