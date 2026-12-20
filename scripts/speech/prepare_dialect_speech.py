"""Build train/dev/test manifests mixing LibriSpeech and SLR83, split by speaker and prompt.

Dev and test are fixed: SLR83 speaker code 04310 is dev and 03397 is test, both
taken only from the three original archives, with the prompt buckets below.
Their prompts form the held-out prompt set.

Options for more training data (dev and test stay exactly the same):
  --archives all          use every SLR83 archive that has been downloaded
  --train-prompts heldout every prompt outside the held-out set may go to
                          train, not only the original 60% prompt bucket
  --corpus-labels dialect label SLR83 clips "SLR83-<region>", so
                          train_real_speech.py --balance-corpora gives each
                          region its own share instead of one shared SLR83 share
Write those to a new folder with --output. Paths are stored relative to the
output folder.

--librispeech-from-mixed DIR takes the LibriSpeech rows (everything that is not
SLR83) from an existing mixed folder, for machines that only have that folder.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import soundfile as sf
from linguaforge.speech.corpus import lexical_normalization_loss, load_metadata, validate_partitions
from linguaforge.speech.dataset import load_manifest
from linguaforge.speech.tokenizer import CharTokenizer, normalize_text

ORIGINAL_ARCHIVES = ("irish_english_male", "northern_english_female", "scottish_english_female")
DIALECTS = {
    "ir": "Irish English",
    "mi": "Midlands English",
    "no": "Northern English",
    "sc": "Scottish English",
    "so": "Southern English",
    "we": "Welsh English",
}
DEV_CODE, TEST_CODE = "04310", "03397"


def prompt_bucket(prompt):
    return int(hashlib.sha256(prompt.encode()).hexdigest()[:8], 16) % 10


def candidate_split(code, prompt):
    """The original rule: speaker code picks the split, prompt bucket must agree."""
    split = "dev" if code == DEV_CODE else "test" if code == TEST_CODE else "train"
    bucket = prompt_bucket(prompt)
    eligible = (
        bucket < 6 if split == "train" else 6 <= bucket < 8 if split == "dev" else bucket >= 8
    )
    return split, eligible


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--source", type=Path, default=ROOT / "data/speech_dialects")
    p.add_argument("--output", type=Path, help="Default: <source>/mixed")
    p.add_argument("--librispeech", type=Path, default=ROOT / "data/training/asr_masked_norm")
    p.add_argument(
        "--librispeech-from-mixed",
        type=Path,
        help="Take the LibriSpeech rows from this existing mixed folder instead of --librispeech",
    )
    p.add_argument(
        "--tokenizer", type=Path, default=ROOT / "data/models/asr_en_quality.tokenizer.json"
    )
    p.add_argument("--archives", choices=("original", "all"), default="original")
    p.add_argument("--train-prompts", choices=("bucket", "heldout"), default="bucket")
    p.add_argument("--corpus-labels", choices=("slr83", "dialect"), default="slr83")
    a = p.parse_args()
    source = a.source
    output = a.output or source / "mixed"
    output.mkdir(parents=True, exist_ok=True)
    relative = lambda path: Path(os.path.relpath(Path(path).resolve(), output.resolve())).as_posix()
    tok = CharTokenizer.load(a.tokenizer)
    references = {}
    with (source / "line_index_all.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.reader(f, skipinitialspace=True):
            if len(row) != 3:
                raise ValueError("Unexpected SLR83 index columns")
            prompt, file, text = row
            references[file.strip()] = (prompt.strip(), text.strip())
    rows = {split: [] for split in ("train", "dev", "test")}
    records = []
    exclusions = Counter()
    # Keep existing accepted evaluation/audio unchanged for matched comparisons.
    base = a.librispeech_from_mixed or a.librispeech
    base_metadata = load_metadata(base / "metadata.jsonl") if a.librispeech_from_mixed else None
    for split in rows:
        for path, text in load_manifest(base / (split + ".tsv")):
            if base_metadata is not None and base_metadata[str(Path(path).resolve())][
                "corpus"
            ].startswith("SLR83"):
                continue
            rows[split].append((path, text))
            records.append(
                {
                    "file": relative(path),
                    "text": text,
                    "raw_text": text,
                    "language": "en",
                    "speaker": "librispeech:" + Path(path).stem.split("-")[0],
                    "prompt_id": "librispeech:" + Path(path).stem,
                    "corpus": "MiniLibriSpeech",
                    "license": "CC BY 4.0",
                    "source": "https://openslr.org/31",
                    "dialect": None,
                }
            )
    archives = list(ORIGINAL_ARCHIVES)
    if a.archives == "all":
        archives += sorted(
            folder.name
            for folder in source.iterdir()
            if folder.is_dir() and "_english_" in folder.name and folder.name not in archives
        )
    usable = []
    for archive in archives:
        for path in sorted((source / archive).rglob("*.wav")):
            prompt, raw = references[path.stem]
            group, code, _ = path.stem.split("_")
            if group[:2] not in DIALECTS:
                raise ValueError("Unexpected dialect group")
            if lexical_normalization_loss(raw, tok):
                exclusions["lexical_normalization_or_vocabulary_loss"] += 1
                continue
            if not 1 <= sf.info(path).duration <= 18:
                exclusions["duration"] += 1
                continue
            usable.append((archive, path, prompt, raw, group, code))
    # Dev and test: the original rule on the original archives only.
    split_of = {}
    for archive, path, prompt, raw, group, code in usable:
        split, eligible = candidate_split(code, prompt)
        if split == "train":
            continue
        if archive not in ORIGINAL_ARCHIVES:
            exclusions["held_out_speaker_in_added_archive"] += 1
        elif eligible:
            split_of[path] = split
        else:
            exclusions["speaker_prompt_partition_intersection"] += 1
    heldout_prompts = {prompt for _, path, prompt, *_ in usable if path in split_of}
    for archive, path, prompt, raw, group, code in usable:
        if code in (DEV_CODE, TEST_CODE):
            continue
        if a.train_prompts == "heldout":
            eligible = prompt not in heldout_prompts
        else:
            eligible = candidate_split(code, prompt)[1]
        if eligible:
            split_of[path] = "train"
        else:
            exclusions["speaker_prompt_partition_intersection"] += 1
    added = {split: [] for split in rows}
    for archive, path, prompt, raw, group, code in usable:
        if path not in split_of:
            continue
        text = normalize_text(raw, tok.normalization)
        dialect = DIALECTS[group[:2]]
        added[split_of[path]].append((str(path.resolve()), text))
        records.append(
            {
                "file": relative(path),
                "text": text,
                "raw_text": raw,
                "language": "en",
                # Reused anonymous numeric codes are conservatively joined across
                # regional/gender prefixes. Do not assume every prefix is a new human.
                "speaker": "slr83:conservative:" + code,
                "speaker_group": group + "_" + code,
                "speaker_policy": "Anonymous numeric code conservatively shared across prefixes; not independently verified human identity",
                "prompt_id": "slr83:" + prompt,
                "corpus": "SLR83-" + dialect.replace(" ", "-")
                if a.corpus_labels == "dialect"
                else "SLR83",
                "dialect": dialect,
                "license": "CC BY-SA 4.0",
                "source": "https://openslr.org/83",
            }
        )
    for split in rows:
        rows[split] += added[split]
    if any(not added[s] for s in added):
        raise ValueError("Empty dialect partition")
    # Dev and test must not move when more archives or training prompts are added.
    for split in ("dev", "test"):
        frozen = output / f"dialect_{split}.tsv"
        if frozen.exists():
            before = sorted(str(Path(path).resolve()) for path, _ in load_manifest(frozen))
            if before != sorted(path for path, _ in added[split]):
                raise ValueError(f"Dialect {split} membership would change")
    meta = output / "metadata.jsonl"
    meta.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
    )
    metadata = load_metadata(meta)
    validate_partitions(rows, metadata)
    for split in rows:
        (output / (split + ".tsv")).write_bytes(
            "".join(f"{relative(p)}\t{t}\n" for p, t in rows[split]).encode("utf-8")
        )
        (output / ("dialect_" + split + ".tsv")).write_bytes(
            "".join(f"{relative(p)}\t{t}\n" for p, t in added[split]).encode("utf-8")
        )
    report = {
        "source": "https://openslr.org/83",
        "license": "CC BY-SA 4.0",
        "archives": archives,
        "train_prompts": a.train_prompts,
        "corpus_labels": a.corpus_labels,
        "heldout_prompts": len(heldout_prompts),
        "counts": {s: len(r) for s, r in rows.items()},
        "dialect_counts": {s: len(r) for s, r in added.items()},
        "dialect_hours": {
            s: sum(sf.info(p).duration for p, _ in r) / 3600 for s, r in added.items()
        },
        "dialect_groups": {
            s: dict(Counter(metadata[str(Path(p).resolve())]["dialect"] for p, _ in r))
            for s, r in added.items()
        },
        "exclusions": dict(exclusions),
        "metadata_sha256": hashlib.sha256(meta.read_bytes()).hexdigest(),
        "limits": "Elicited read speech; conservative anonymous code disjointness and SLR83 prompt-disjointness, not independently verified human identity. Dev/test come from one speaker code each in three regions. Legacy LibriSpeech uses utterance prompt IDs; no unseen-text claim for legacy evaluation.",
    }
    (output / "selection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
