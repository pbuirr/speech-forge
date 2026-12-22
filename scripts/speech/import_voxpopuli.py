"""Import VoxPopuli (European Parliament speeches, CC0) for training and reporting.

Reads the Parquet files of facebook/voxpopuli on Hugging Face, downloaded into
--raw as <lang>/train-*.parquet, <lang>/test-*.parquet, optionally
<lang>/validation-*.parquet and (English only) en_accented/test-*.parquet,
and writes 16 kHz FLAC plus manifests to --output:

- train.tsv:     every usable training clip. Speakers who appear in the English
                 test split or the accented test set are left out, so both stay
                 unseen.
- accented.tsv:  report-only non-native English test, a fixed sample of
                 --per-accent clips for each of its 15 accents (the full set is
                 in accented_full.tsv).
- metadata_test.jsonl: test and accented records only, for scoring models
                 trained on VoxPopuli.
- test.tsv:      report-only sample of --test-sample clips of the test split
                 (test_full.tsv has all of it).
- dev.tsv:       the validation split, when present, for choosing settings.
                 Its speakers are kept out of training too.

--language picks the language (en, es, ...); the tokenizer must use the
matching alphabet. For Spanish, digits are spelled out where the reading is
certain (linguaforge.speech.numbers_es) and the clip is dropped otherwise.
--hold-out-speakers takes metadata files of other test sets (for example the
English VoxPopuli test metadata) whose speakers must also stay out of
training, so one bilingual model can be scored on both languages.

Clips whose normalized transcript has characters the model can't spell
(digits, symbols) are dropped, as are training clips outside
--min-duration..--max-duration seconds. Samples are fixed by a hash of the clip
id, so a rebuild picks the same clips. With --combine-with, also writes a
training folder whose train.tsv is that folder's plus VoxPopuli train, with
its dev and test unchanged.

Needs pyarrow (pip install pyarrow, or the "import" extra).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import multiprocessing
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import soundfile as sf  # noqa: E402

from linguaforge.speech.corpus import lexical_normalization_loss, load_metadata  # noqa: E402
from linguaforge.speech.numbers_es import spell_numbers  # noqa: E402
from linguaforge.speech.dataset import load_manifest  # noqa: E402
from linguaforge.speech.tokenizer import CharTokenizer, normalize_text  # noqa: E402

SOURCE = "https://huggingface.co/datasets/facebook/voxpopuli"
COLUMNS = ["audio_id", "audio", "normalized_text", "speaker_id", "accent"]


def split_files(raw: Path, language: str = "en") -> dict[str, list[Path]]:
    files = {
        "train": sorted((raw / language).glob("train-*.parquet")),
        "test": sorted((raw / language).glob("test-*.parquet")),
        "dev": sorted((raw / language).glob("validation-*.parquet")),
        "accented": sorted((raw / f"{language}_accented").glob("test-*.parquet")),
    }
    for name in ("train", "test") + (("accented",) if language == "en" else ()):
        if not files[name]:
            raise SystemExit(f"No {name} Parquet files under {raw}")
    return {name: paths for name, paths in files.items() if paths}


def speakers_in(paths) -> set[str]:
    import pyarrow.parquet as pq

    found = set()
    for path in paths:
        table = pq.read_table(path, columns=["speaker_id"])
        found.update(s for s in table.column("speaker_id").to_pylist() if s)
    return found


def clip_name(audio_id: str) -> str:
    return audio_id.replace(":", "-").replace("/", "_")


def convert(job) -> dict:
    """Convert one Parquet file; returns kept rows and why others were dropped."""
    import pyarrow.parquet as pq

    path, split, output, tokenizer, held_out, min_s, max_s, language = job
    kept, dropped = [], Counter()
    parquet = pq.ParquetFile(path)
    for group in range(parquet.num_row_groups):
        for row in parquet.read_row_group(group, columns=COLUMNS).to_pylist():
            raw_text = row["normalized_text"] or ""
            if language == "es":
                spelled = spell_numbers(raw_text)
                if spelled is None:
                    dropped["numbers_unclear"] += 1
                    continue
                raw_text = spelled
            text = normalize_text(raw_text, tokenizer.normalization)
            speaker = (row["speaker_id"] or "").strip()
            if not text:
                dropped["empty_text"] += 1
                continue
            # Digits, symbols or letters outside the alphabet would be silently lost.
            if lexical_normalization_loss(raw_text, tokenizer):
                dropped["unspellable_text"] += 1
                continue
            if split == "train" and (not speaker or speaker == "None"):
                dropped["unknown_speaker"] += 1
                continue
            if split == "train" and speaker in held_out:
                dropped["speaker_in_test_sets"] += 1
                continue
            audio = row["audio"]["bytes"]
            info = sf.info(io.BytesIO(audio))
            seconds = info.frames / info.samplerate
            if split == "train" and not min_s <= seconds <= max_s:
                dropped["duration"] += 1
                continue
            relative = f"audio/{split}/{clip_name(row['audio_id'])}.flac"
            target = output / relative
            if not target.exists():
                data, rate = sf.read(io.BytesIO(audio), dtype="float32")
                if rate != 16_000:
                    raise ValueError(f"{row['audio_id']}: expected 16 kHz, got {rate}")
                target.parent.mkdir(parents=True, exist_ok=True)
                partial = target.with_suffix(".part.flac")
                sf.write(partial, data, rate, format="FLAC")
                partial.replace(target)
            kept.append(
                {
                    "file": relative,
                    "text": text,
                    "speaker": "voxpopuli:" + (speaker or "unknown"),
                    "language": language,
                    "corpus": {
                        "train": f"VoxPopuli-{language}-train",
                        "test": f"VoxPopuli-{language}-test",
                        "dev": f"VoxPopuli-{language}-dev",
                        "accented": f"VoxPopuli-{language}-accented-test",
                    }[split],
                    "license": "CC0 1.0",
                    "source": SOURCE,
                    "prompt_id": "voxpopuli:" + row["audio_id"],
                    "accent": row.get("accent") or None,
                    "seconds": round(seconds, 3),
                }
            )
    return {"split": split, "rows": kept, "dropped": dict(dropped)}


def fixed_order(record) -> str:
    return hashlib.sha256(record["prompt_id"].encode()).hexdigest()


def write_manifest(path: Path, records) -> None:
    path.write_text("".join(f"{r['file']}\t{r['text']}\n" for r in records), encoding="utf-8")


def combine(previous: Path, output: Path, voxpopuli: Path, train_records) -> dict:
    """A training folder: previous train + VoxPopuli train, previous dev/test unchanged."""
    metadata = load_metadata(previous / "metadata.jsonl")
    parts = {k: load_manifest(previous / f"{k}.tsv") for k in ("train", "dev", "test")}
    output.mkdir(parents=True, exist_ok=True)
    records = {}
    for rows in parts.values():
        for path, _ in rows:
            key = str(Path(path).resolve())
            records[key] = metadata[key]
    added = [(str((voxpopuli / r["file"]).resolve()), r["text"]) for r in train_records]
    parts["train"] = list(parts["train"]) + added
    for record in train_records:
        key = str((voxpopuli / record["file"]).resolve())
        records[key] = {k: v for k, v in record.items() if k != "seconds"}
    with (output / "metadata.jsonl").open("w", encoding="utf-8") as target:
        for key in sorted(records):
            target.write(json.dumps({**records[key], "file": key}, ensure_ascii=False) + "\n")
    for name, rows in parts.items():
        (output / f"{name}.tsv").write_text(
            "".join(f"{p}\t{t}\n" for p, t in rows), encoding="utf-8"
        )
    return {
        "previous": str(previous),
        "counts": {k: len(v) for k, v in parts.items()},
        "voxpopuli_train_clips": len(added),
        "voxpopuli_train_hours": round(sum(r["seconds"] for r in train_records) / 3600, 2),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--language", default="en", help="VoxPopuli language code")
    p.add_argument(
        "--hold-out-speakers",
        type=Path,
        nargs="+",
        default=[],
        help="Metadata (.jsonl) of other test sets whose speakers must not be trained on",
    )
    p.add_argument("--raw", type=Path, default=ROOT / "data/voxpopuli/raw")
    p.add_argument("--output", type=Path, default=ROOT / "data/voxpopuli")
    p.add_argument("--tokenizer", type=Path, required=True, help="Defines the spellable characters")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--min-duration", type=float, default=1.0)
    p.add_argument("--max-duration", type=float, default=18.0)
    p.add_argument("--per-accent", type=int, default=40)
    p.add_argument("--test-sample", type=int, default=500)
    p.add_argument("--combine-with", type=Path, help="Training folder to extend with VoxPopuli")
    p.add_argument("--combined-output", type=Path)
    a = p.parse_args()
    if bool(a.combine_with) != bool(a.combined_output):
        p.error("--combine-with and --combined-output go together")

    tokenizer = CharTokenizer.load(a.tokenizer)
    expected = {"en": "english", "es": "spanish"}.get(a.language, "unicode")
    if tokenizer.normalization != expected:
        p.error(f"--language {a.language} needs a tokenizer with {expected!r} normalisation")
    files = split_files(a.raw, a.language)
    held_out = {
        s.removeprefix("voxpopuli:")
        for s in speakers_in(sum((files.get(n, []) for n in ("test", "dev", "accented")), []))
    }
    for path in a.hold_out_speakers:
        held_out |= {
            record["speaker"].removeprefix("voxpopuli:")
            for record in load_metadata(path).values()
            if record["speaker"].startswith("voxpopuli:")
        }
    a.output.mkdir(parents=True, exist_ok=True)
    jobs = [
        (
            path,
            split,
            a.output,
            tokenizer,
            held_out,
            a.min_duration,
            a.max_duration,
            a.language,
        )
        for split, paths in files.items()
        for path in paths
    ]
    records, dropped = defaultdict(list), defaultdict(Counter)
    # spawn, not fork: forking a process that has loaded native audio libraries can hang.
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for result in pool.map(convert, jobs):
            records[result["split"]].extend(result["rows"])
            dropped[result["split"]].update(result["dropped"])
            print(json.dumps({"split": result["split"], "kept": len(result["rows"])}), flush=True)

    for split in records:
        records[split].sort(key=lambda r: r["prompt_id"])
        names = [r["file"] for r in records[split]]
        if len(set(names)) != len(names):
            raise SystemExit(f"Repeated clip ids in {split}")
    train_speakers = {r["speaker"] for r in records["train"]}
    test_speakers = {r["speaker"] for s in ("test", "dev", "accented") for r in records.get(s, [])}
    if train_speakers & test_speakers:
        raise SystemExit("A test speaker reached training")

    by_accent = defaultdict(list)
    for record in sorted(records.get("accented", []), key=fixed_order):
        by_accent[record["accent"]].append(record)
    accented = sorted(
        (r for group in by_accent.values() for r in group[: a.per_accent]),
        key=lambda r: r["prompt_id"],
    )
    test = sorted(
        sorted(records["test"], key=fixed_order)[: a.test_sample], key=lambda r: r["prompt_id"]
    )
    write_manifest(a.output / "train.tsv", records["train"])
    write_manifest(a.output / "test_full.tsv", records["test"])
    write_manifest(a.output / "test.tsv", test)
    if records.get("accented"):
        write_manifest(a.output / "accented_full.tsv", records["accented"])
        write_manifest(a.output / "accented.tsv", accented)
    if records.get("dev"):
        write_manifest(a.output / "dev.tsv", records["dev"])
    for name, splits in (
        ("metadata.jsonl", ("train", "dev", "test", "accented")),
        ("metadata_test.jsonl", ("dev", "test", "accented")),
    ):
        # metadata_test.jsonl is for scoring a model trained on VoxPopuli: its own
        # training metadata already lists the train clips, under absolute paths.
        with (a.output / name).open("w", encoding="utf-8") as target:
            for split in splits:
                for record in records.get(split, []):
                    clean = {k: v for k, v in record.items() if k != "seconds"}
                    target.write(json.dumps(clean) + "\n")

    def hours(rows):
        return round(sum(r["seconds"] for r in rows) / 3600, 2)

    selection = {
        "language": a.language,
        "held_out_speaker_files": [str(path) for path in a.hold_out_speakers],
        "source": SOURCE,
        "license": "CC0 1.0",
        "clips": {s: len(r) for s, r in records.items()},
        "hours": {s: hours(r) for s, r in records.items()},
        "speakers": {s: len({x["speaker"] for x in r}) for s, r in records.items()},
        "dropped": {s: dict(c) for s, c in dropped.items()},
        "report_samples": {
            "accented": {
                "clips": len(accented),
                "hours": hours(accented),
                "per_accent": dict(Counter(r["accent"] for r in accented)),
            },
            "test": {"clips": len(test), "hours": hours(test)},
        },
        "policy": "Report-only test samples; their speakers and the full test split's are kept out of training.",
    }
    if a.combine_with:
        selection["combined"] = combine(
            a.combine_with, a.combined_output, a.output, records["train"]
        )
        (a.combined_output / "selection.json").write_text(
            json.dumps(selection["combined"], indent=1) + "\n"
        )
    (a.output / "selection.json").write_text(json.dumps(selection, indent=1) + "\n")
    print(json.dumps(selection))


if __name__ == "__main__":
    main()
