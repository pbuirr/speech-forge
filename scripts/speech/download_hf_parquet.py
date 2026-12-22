"""Download the Parquet files of one folder of a public Hugging Face dataset.

Lists <dataset>/<folder> through the Hub API and fetches every .parquet file
into --output/<folder>/, skipping files already there with the right size, so
an interrupted download can simply be run again. A listing with each file's
size and checksum (when the Hub gives one) is saved beside them.

Examples:
    python scripts/speech/download_hf_parquet.py --dataset facebook/voxpopuli \\
        --folder es --output data/voxpopuli/raw
    python scripts/speech/download_hf_parquet.py --dataset facebook/multilingual_librispeech \\
        --folder spanish --output data/mls/raw
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

API = "https://huggingface.co/api/datasets/{dataset}/tree/main/{folder}?recursive=1"
FILE = "https://huggingface.co/datasets/{dataset}/resolve/main/{path}"


def listing(dataset: str, folder: str) -> list[dict]:
    with urllib.request.urlopen(API.format(dataset=dataset, folder=folder), timeout=120) as r:
        items = json.load(r)
    return [
        {"path": i["path"], "size": i.get("size"), "sha256": (i.get("lfs") or {}).get("oid")}
        for i in items
        if i.get("type") == "file" and i["path"].endswith(".parquet")
    ]


def fetch(url: str, target: Path, size: int | None, tries: int = 4) -> None:
    if target.exists() and size is not None and target.stat().st_size == size:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=300) as response, open(part, "wb") as out:
                while chunk := response.read(1 << 22):
                    out.write(chunk)
            if size is not None and part.stat().st_size != size:
                raise OSError(f"{target.name}: got {part.stat().st_size} bytes, expected {size}")
            part.replace(target)
            return
        except OSError as error:
            if attempt == tries - 1:
                raise
            print(f"retrying {target.name}: {error}", file=sys.stderr, flush=True)
            time.sleep(10 * (attempt + 1))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dataset", required=True)
    p.add_argument("--folder", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--only", nargs="+", help="Keep only files whose name contains one of these")
    a = p.parse_args()
    files = listing(a.dataset, a.folder)
    if a.only:
        files = [f for f in files if any(key in Path(f["path"]).name for key in a.only)]
    if not files:
        raise SystemExit(f"No Parquet files in {a.dataset}/{a.folder}")
    total = sum(f["size"] or 0 for f in files)
    print(json.dumps({"files": len(files), "gigabytes": round(total / 1e9, 1)}), flush=True)
    for f in files:
        target = a.output / f["path"]
        fetch(FILE.format(dataset=a.dataset, path=f["path"]), target, f["size"])
        print(json.dumps({"done": f["path"]}), flush=True)
    (a.output / f"{a.folder}_listing.json").write_text(json.dumps(files, indent=1) + "\n")


if __name__ == "__main__":
    main()
