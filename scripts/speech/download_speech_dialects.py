"""Download the SLR83 UK and Ireland English dialect corpus, with attribution.

By default only the three archives the current dev/test sets come from are
fetched. --all also fetches the other eight (Midlands, Southern and Welsh
English, and the remaining male/female halves), which only add training data.
The archive list matches the speaker prefixes in line_index_all.csv.
"""

import argparse

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import stat
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data/speech_dialects"
BASE = "https://www.openslr.org/resources/83/"
ARCHIVES = ("irish_english_male.zip", "northern_english_female.zip", "scottish_english_female.zip")
# File-name prefix in line_index_all.csv -> archive. There is no Irish female archive.
ALL_ARCHIVES = {
    "irm": "irish_english_male.zip",
    "mif": "midlands_english_female.zip",
    "mim": "midlands_english_male.zip",
    "nof": "northern_english_female.zip",
    "nom": "northern_english_male.zip",
    "scf": "scottish_english_female.zip",
    "scm": "scottish_english_male.zip",
    "sof": "southern_english_female.zip",
    "som": "southern_english_male.zip",
    "wef": "welsh_english_female.zip",
    "wem": "welsh_english_male.zip",
}


def check_archive_list(index_path):
    """Every speaker prefix in the published line index must have an archive here."""
    prefixes = set()
    for line in Path(index_path).read_text(encoding="utf-8").splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 2 and parts[1]:
            prefixes.add(parts[1].split("_")[0])
    unknown = prefixes - set(ALL_ARCHIVES)
    if unknown:
        raise ValueError(
            "Line index has speaker groups with no known archive: " + ", ".join(sorted(unknown))
        )
    return sorted(ALL_ARCHIVES[p] for p in prefixes)


def download(name):
    path = OUTPUT / name
    if not path.exists():
        print("Downloading " + name, flush=True)
        temporary = OUTPUT / (name + ".part")
        with (
            urllib.request.urlopen(BASE + name, timeout=60) as response,
            temporary.open("wb") as target,
        ):
            total = 0
            while chunk := response.read(1024 * 1024):
                target.write(chunk)
                total += len(chunk)
                if total % (32 * 1024 * 1024) == 0:
                    print(f"{name}: {total // (1024 * 1024)} MiB", flush=True)
        temporary.replace(path)
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    if name.endswith(".zip"):
        destination = OUTPUT / path.stem
        destination.mkdir(exist_ok=True)
        marker = destination / "archive.sha256"
        # The marker is kept in the repo, so also check the audio is really there.
        extracted = any(destination.rglob("*.wav"))
        if not extracted or not marker.exists() or marker.read_text() != checksum:
            with zipfile.ZipFile(path) as package:
                if sum(m.file_size for m in package.infolist()) > 6 * 1024**3:
                    raise ValueError("Archive exceeds bounded extraction size")
                for member in package.infolist():
                    final = (destination / member.filename).resolve()
                    if not final.is_relative_to(destination.resolve()) or stat.S_ISLNK(
                        member.external_attr >> 16
                    ):
                        raise ValueError("Unsafe archive member")
                    if member.is_dir():
                        final.mkdir(parents=True, exist_ok=True)
                    else:
                        final.parent.mkdir(parents=True, exist_ok=True)
                        with package.open(member) as source, final.open("wb") as target:
                            shutil.copyfileobj(source, target)
            marker.write_text(checksum)
    print("Acquired " + name, flush=True)
    return name, checksum


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--all", action="store_true", help="Fetch all eleven archives (about 17,900 recordings)"
    )
    a = p.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    extras = ("LICENSE", "about.html", "dialect_info.txt", "line_index_all.csv")
    with ThreadPoolExecutor(max_workers=2) as workers:
        hashes = dict(workers.map(download, extras))
    archives = tuple(check_archive_list(OUTPUT / "line_index_all.csv")) if a.all else ARCHIVES
    with ThreadPoolExecutor(max_workers=2) as workers:
        hashes.update(workers.map(download, archives))
    # Keep the hashes of archives fetched earlier.
    previous = OUTPUT / "provenance.json"
    if previous.exists():
        hashes = {**json.loads(previous.read_text(encoding="utf-8")).get("sha256", {}), **hashes}
    archives = sorted(name for name in hashes if name.endswith(".zip"))
    provenance = {
        "source": "https://openslr.org/83",
        "license": "CC BY-SA 4.0",
        "attribution": "Demirsahin, Kjartansson, Gutkin and Rivera (2020); Google Inc. (2018, 2019)",
        "sha256": hashes,
        "archives": archives,
        "integrity": "HTTPS origin and ZIP CRC; locally recorded SHA256, no publisher checksum available at the inspected resource",
        "limits": (
            "Elicited read English from six UK and Ireland regions"
            if len(archives) == len(ALL_ARCHIVES)
            else "Bounded subset of elicited English; not all regions"
        )
        + "; not spontaneous or conversational speech. Licenses and raw references retained.",
    }
    (OUTPUT / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps(provenance), flush=True)


if __name__ == "__main__":
    main()
