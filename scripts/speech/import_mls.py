"""Import Multilingual LibriSpeech (MLS, OpenSLR 94, CC BY 4.0) for one language.

MLS is read audiobooks from LibriVox, the same kind of speech as LibriSpeech,
in eight languages; Spanish has about 900 hours. --raw is either

- the Parquet release on Hugging Face (facebook/multilingual_librispeech,
  folder spanish: train-*.parquet, dev-*, test-*; download_hf_parquet.py),
  whose 16 kHz Opus audio is written out as FLAC under --output/audio/, or
- an extracted OpenSLR release with train/, dev/ and test/ folders holding
  transcripts.txt ("id<TAB>text"), segments.txt ("id url start end") and
  audio/<speaker>/<book>/<id>.flac, which is used where it is.

Speakers do not overlap between the MLS splits.

Writes to --output, with paths relative to it:
train.tsv, dev.tsv, test.tsv, metadata.jsonl, metadata_test.jsonl and
selection.json. Training clips outside --min-duration..--max-duration seconds
are dropped, as is any transcript the tokenizer's alphabet can't spell. dev
is for choosing settings, test for reporting; the test selection is frozen.

Example:
    python scripts/speech/import_mls.py --raw data/mls/raw/mls_spanish --language es \\
        --tokenizer data/tokenizer_es.json --output data/mls_es
"""

from __future__ import annotations

import argparse
import io
import json
import multiprocessing
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from linguaforge.speech.corpus import lexical_normalization_loss  # noqa: E402
from linguaforge.speech.overlap import content_fingerprint  # noqa: E402
from linguaforge.speech.tokenizer import CharTokenizer, normalize_text  # noqa: E402

SOURCE = "https://www.openslr.org/94/"
NORMALISATION = {"en": "english", "es": "spanish"}


def read_split(folder: Path):
    """{id: text} and {id: seconds} for one MLS split folder."""
    texts, seconds = {}, {}
    for line in (folder / "transcripts.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            clip, text = line.split("\t", 1)
            texts[clip] = text
    segments = folder / "segments.txt"
    if segments.exists():
        for line in segments.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) >= 4:
                seconds[fields[0]] = float(fields[-1]) - float(fields[-2])
    return texts, seconds


def audio_path(folder: Path, clip: str) -> Path:
    speaker, book, _ = clip.split("_", 2)
    return folder / "audio" / speaker / book / f"{clip}.flac"


def parquet_split(job):
    """Write one Parquet file's audio as FLAC; return {id: (text, seconds, relative path)}."""
    import pyarrow.parquet as pq
    import soundfile as sf

    path, split, output, min_s, max_s = job
    found, lost = {}, Counter()
    parquet = pq.ParquetFile(path)
    columns = ["id", "speaker_id", "transcript", "audio_duration", "audio"]
    for group in range(parquet.num_row_groups):
        for row in parquet.read_row_group(group, columns=columns).to_pylist():
            seconds = row["audio_duration"]
            if split == "train" and not min_s <= seconds <= max_s:
                lost["duration"] += 1
                continue
            relative = f"audio/{split}/{row['speaker_id']}/{row['id']}.flac"
            target = output / relative
            if not target.exists():
                data, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
                if rate != 16_000:
                    raise ValueError(f"{row['id']}: expected 16 kHz, got {rate}")
                target.parent.mkdir(parents=True, exist_ok=True)
                partial = target.with_suffix(".part.flac")
                sf.write(partial, data, rate, format="FLAC")
                partial.replace(target)
            found[row["id"]] = (row["transcript"], seconds, relative)
    return split, found, dict(lost)


def parquet_clips(a) -> dict:
    """{split: ({id: text}, {id: seconds}, {id: path}, prefiltered drops)} from Parquet."""
    jobs = [
        (path, split, a.output, a.min_duration, a.max_duration)
        for split in ("train", "dev", "test")
        for path in sorted(a.raw.glob(f"{split}-*.parquet"))
    ]
    if not any(job[1] == "test" for job in jobs) or not any(job[1] == "train" for job in jobs):
        raise SystemExit(f"No MLS train/test Parquet files under {a.raw}")
    out = {s: ({}, {}, {}, Counter()) for s in ("train", "dev", "test")}
    # spawn, not fork: forking a process that has loaded native audio libraries can hang.
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for split, found, lost in pool.map(parquet_split, jobs):
            texts, seconds, paths, dropped = out[split]
            for clip, (text, length, relative) in found.items():
                texts[clip], seconds[clip], paths[clip] = text, length, a.output / relative
            dropped.update(lost)
            print(json.dumps({"split": split, "converted": len(found)}), flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--raw", type=Path, required=True, help="Folder holding train/ dev/ test/")
    p.add_argument("--language", required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--min-duration", type=float, default=1.0)
    p.add_argument("--max-duration", type=float, default=20.0)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    tokenizer = CharTokenizer.load(a.tokenizer)
    expected = NORMALISATION.get(a.language, "unicode")
    if tokenizer.normalization != expected:
        p.error(f"--language {a.language} needs a tokenizer with {expected!r} normalisation")
    a.output.mkdir(parents=True, exist_ok=True)
    corpus = f"MLS-{a.language}"
    parquet = (a.raw / "train").is_dir() is False
    converted = parquet_clips(a) if parquet else None
    records, dropped, hours = {}, {}, {}
    for split in ("train", "dev", "test"):
        folder = a.raw / split
        if parquet:
            texts, seconds, paths, lost = converted[split]
        else:
            texts, seconds = read_split(folder)
            paths, lost = {}, Counter()
        kept = []
        for clip in sorted(texts):
            raw_text = texts[clip]
            if lexical_normalization_loss(raw_text, tokenizer):
                lost["unspellable_text"] += 1
                continue
            text = normalize_text(raw_text, tokenizer.normalization)
            if not text:
                lost["empty_text"] += 1
                continue
            length = seconds.get(clip)
            if split == "train" and (
                length is None or not a.min_duration <= length <= a.max_duration
            ):
                lost["duration"] += 1
                continue
            path = paths.get(clip) or audio_path(folder, clip)
            if not path.exists():
                lost["missing_audio"] += 1
                continue
            kept.append(
                {
                    "file": Path(os.path.relpath(path.resolve(), a.output.resolve())).as_posix(),
                    "text": text,
                    "speaker": f"mls-{a.language}:{clip.split('_')[0]}",
                    "language": a.language,
                    "corpus": f"{corpus}-{split}",
                    "license": "CC BY 4.0",
                    "source": SOURCE,
                    "prompt_id": f"mls-{a.language}:{clip}",
                    "seconds": length,
                }
            )
        records[split], dropped[split] = kept, dict(lost)
        hours[split] = round(sum(r["seconds"] or 0 for r in kept) / 3600, 2)
        print(json.dumps({"split": split, "kept": len(kept), "dropped": dict(lost)}), flush=True)

    speakers = {s: {r["speaker"] for r in rows} for s, rows in records.items()}
    if speakers["train"] & (speakers["dev"] | speakers["test"]):
        raise SystemExit("A dev or test speaker is in training")
    test_content = content_fingerprint([(a.output / r["file"], r["text"]) for r in records["test"]])
    previous_path = a.output / "selection.json"
    if previous_path.exists():
        previous = json.loads(previous_path.read_text())
        if previous.get("test_content_sha256") != test_content:
            raise SystemExit("The test set would change; it is frozen.")
    for split, rows in records.items():
        (a.output / f"{split}.tsv").write_text(
            "".join(f"{r['file']}\t{r['text']}\n" for r in rows), encoding="utf-8"
        )
    for name, splits in (
        ("metadata.jsonl", ("train", "dev", "test")),
        ("metadata_test.jsonl", ("dev", "test")),
    ):
        with (a.output / name).open("w", encoding="utf-8") as target:
            for split in splits:
                for r in records[split]:
                    clean = {k: v for k, v in r.items() if k != "seconds"}
                    target.write(json.dumps(clean, ensure_ascii=False) + "\n")
    selection = {
        "language": a.language,
        "source": SOURCE,
        "license": "CC BY 4.0",
        "clips": {s: len(r) for s, r in records.items()},
        "hours": hours,
        "speakers": {s: len(v) for s, v in speakers.items()},
        "dropped": dropped,
        "test_content_sha256": test_content,
        "policy": "dev chooses settings; test is report-only; MLS splits are speaker-disjoint.",
    }
    previous_path.write_text(json.dumps(selection, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(selection))


if __name__ == "__main__":
    main()
