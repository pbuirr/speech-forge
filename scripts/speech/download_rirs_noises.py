"""Download room impulse responses and background noises for training augmentation.

Fetches OpenSLR 28 ("Room Impulse Response and Noise Database", Apache 2.0,
about 1.3 GB), unpacks it, and writes two lists for ``train_real_speech.py``:

- rirs.txt:   simulated small, medium and large room impulse responses
- noises.txt: point-source background noises

Paths in the lists are relative to the output folder. Training only: none of
this audio is used for evaluation.
"""

import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
URL = "https://www.openslr.org/resources/28/rirs_noises.zip"


def write_lists(root: Path, output: Path) -> dict:
    """Write rirs.txt and noises.txt for the unpacked RIRS_NOISES folder; return counts."""
    rirs = sorted((root / "simulated_rirs").rglob("*.wav"))
    noises = sorted((root / "pointsource_noises").rglob("*.wav"))
    if not rirs or not noises:
        raise SystemExit("Expected simulated_rirs and pointsource_noises in " + str(root))
    for name, files in (("rirs.txt", rirs), ("noises.txt", noises)):
        lines = [f.resolve().relative_to(output.resolve()).as_posix() for f in files]
        (output / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"rirs": len(rirs), "noises": len(noises)}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--output", type=Path, default=ROOT / "data/augment")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    archive = a.output / "rirs_noises.zip"
    if not archive.exists():
        partial = archive.with_suffix(".zip.part")
        with urllib.request.urlopen(URL, timeout=120) as source, partial.open("wb") as target:
            shutil.copyfileobj(source, target, 8 * 1024**2)
        partial.rename(archive)
    digest = hashlib.sha256()
    with archive.open("rb") as handle:
        while chunk := handle.read(8 * 1024**2):
            digest.update(chunk)
    root = a.output / "RIRS_NOISES"
    if not root.exists():
        with zipfile.ZipFile(archive) as bundle:
            bad = bundle.testzip()
            if bad:
                raise SystemExit("Corrupt archive member: " + bad)
            bundle.extractall(a.output)
    info = {
        "source": URL,
        "license": "Apache 2.0",
        "archive_sha256": digest.hexdigest(),
        **write_lists(root, a.output),
    }
    (a.output / "augment_sources.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
