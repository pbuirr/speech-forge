"""Build frozen report-only test sets from public corpora the models never train on.

Each set tests something the existing sets don't:

  edacc       English video-call conversations between friends, 40+ accents
              (Edinburgh International Accents of English, CC BY-SA 4.0)
  ami         English meetings through one distant microphone (AMI SDM, CC BY 4.0)
  earnings22  English earnings calls, many countries; cased, punctuated
              transcripts with digits (Earnings-22, CC BY-SA 4.0)
  ciempiess   Mexican Spanish radio conversations (CIEMPIESS test, CC BY-SA 4.0)
  latam       Read Spanish from Argentina, Chile, Colombia, Peru, Puerto Rico and
              Venezuela; cased, punctuated (Google crowdsourced, OpenSLR 61, 71-75,
              CC BY-SA 4.0)

Run download first (data/testsets_raw/<name>, see docs/speech-recognition.md).
This writes data/testsets/<name>/ with 16 kHz audio, <split>.tsv, metadata.jsonl,
selection.json, and raw/<split>.tsv holding the original transcript (case,
punctuation and digits as written) for scoring the formatting step.

Clips are 1-20 s. Each split takes at most --max-clips, spread over speakers
(at most --per-speaker each), chosen by a fixed hash so a rerun picks the same
clips. Transcripts are lowercased and stripped of punctuation; digits are read
out as words where the reading is certain, otherwise the clip is dropped. Like
the other test sets the selection is frozen: a rerun that would change a set stops.

Example:
    python scripts/speech/prepare_extra_tests.py --corpus edacc
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import glob
import hashlib
import io
import json
import re
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from linguaforge.speech.audio import resample, to_mono  # noqa: E402
from linguaforge.speech.corpus import lexical_normalization_loss  # noqa: E402
from linguaforge.speech.itn import to_spoken  # noqa: E402
from linguaforge.speech.numbers_es import spell_numbers  # noqa: E402
from linguaforge.speech.overlap import content_fingerprint  # noqa: E402
from linguaforge.speech.tokenizer import CharTokenizer, normalize_text  # noqa: E402

RAW = ROOT / "data/testsets_raw"
OUT = ROOT / "data/testsets"

INFO = {
    "edacc": ("en", "CC BY-SA 4.0", "https://huggingface.co/datasets/edinburghcstr/edacc"),
    "ami": ("en", "CC BY 4.0", "https://huggingface.co/datasets/edinburghcstr/ami (sdm)"),
    "earnings22": (
        "en",
        "CC BY-SA 4.0",
        "https://huggingface.co/datasets/distil-whisper/earnings22",
    ),
    "ciempiess": ("es", "CC BY-SA 4.0", "https://huggingface.co/datasets/ciempiess/ciempiess_test"),
    "latam": ("es", "CC BY-SA 4.0", "https://openslr.org/71 (and 61, 72-75)"),
}
# EdAcc marks: noises are removed; a segment with any other mark is dropped.
EDACC_NOISES = {"<LAUGH>", "<BREATH>", "<COUGH>", "<LIPSMACK>", "<CLICK>", "<RING>"}
LATAM = {
    "es_ar": "Argentina",
    "es_cl": "Chile",
    "es_co": "Colombia",
    "es_pe": "Peru",
    "es_pr": "Puerto Rico",
    "es_ve": "Venezuela",
}


def rank(value: str) -> str:
    return hashlib.sha256(("LinguaForge-extra-tests:" + value).encode()).hexdigest()


def decode(data: bytes) -> np.ndarray:
    audio, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return resample(to_mono(audio.T if audio.shape[1] > 1 else audio[:, 0]), rate)


def parquet_rows(pattern: str, columns: list[str]):
    import pyarrow.parquet as pq

    for path in sorted(glob.glob(pattern)):
        parquet = pq.ParquetFile(path)
        for group in range(parquet.num_row_groups):
            yield from parquet.read_row_group(group, columns=columns).to_pylist()


# Each reader yields dicts: split, clip, speaker, text (as written), extra metadata,
# seconds when the source gives it, and the encoded audio when want_audio is set.
def read_edacc(want_audio: bool):
    raw = RAW / "edacc/data"
    cols = ["speaker", "text", "accent", "l1", "gender"] + (["audio"] if want_audio else [])
    for split, prefix in (("dev", "validation"), ("test", "test")):
        for i, row in enumerate(parquet_rows(f"{raw}/{prefix}-*.parquet", cols)):
            words = [w for w in row["text"].split() if w not in EDACC_NOISES]
            if any(w.startswith("<") or "_" in w for w in words):
                continue  # overlap, foreign words, tones, unscored segments
            yield {
                "split": split,
                "clip": f"{row['speaker']}-{prefix}-{i:05d}",
                "speaker": row["speaker"],
                "text": " ".join(words),
                "extra": {"accent": row["accent"], "l1": row["l1"], "gender": row["gender"]},
                "audio": row["audio"]["bytes"] if want_audio else None,
            }


def read_ami(want_audio: bool):
    cols = ["audio_id", "speaker_id", "meeting_id", "text", "begin_time", "end_time"]
    for split, prefix in (("dev", "validation"), ("test", "test")):
        for row in parquet_rows(
            f"{RAW}/ami/sdm/{prefix}-*.parquet", cols + (["audio"] if want_audio else [])
        ):
            yield {
                "split": split,
                "clip": row["audio_id"],
                "speaker": row["speaker_id"],
                "text": row["text"],
                "extra": {"meeting": row["meeting_id"]},
                "seconds": float(row["end_time"]) - float(row["begin_time"]),
                "audio": row["audio"]["bytes"] if want_audio else None,
            }


def read_earnings22(want_audio: bool):
    # One test split in the source: a quarter of the calls (by hash) become dev.
    cols = ["file_id", "segment_id", "transcription", "start_ts", "end_ts"]
    for row in parquet_rows(
        f"{RAW}/earnings22/chunked/test-*.parquet", cols + (["audio"] if want_audio else [])
    ):
        call = row["file_id"]
        if "<" in row["transcription"]:
            continue  # <inaudible>, <crosstalk> and other marks
        yield {
            "split": "dev" if int(rank(call)[:8], 16) % 4 == 0 else "test",
            "clip": f"{call}-{row['segment_id']}",
            "speaker": call,  # no speaker labels; one call is the unit
            "text": row["transcription"],
            "extra": {"call": call},
            "seconds": float(row["end_ts"]) - float(row["start_ts"]),
            "audio": row["audio"]["bytes"] if want_audio else None,
        }


def read_ciempiess(want_audio: bool):
    folder = RAW / "ciempiess_test"
    with open(folder / "metadata_test.tsv", encoding="utf-8", newline="") as f:
        meta = {r["audio_id"]: r for r in csv.DictReader(f, delimiter="\t")}
    if not want_audio:
        for clip, row in meta.items():
            yield {
                "split": "test",
                "clip": clip,
                "speaker": row["speaker_id"],
                "text": row["normalized_text"],
                "extra": {"gender": row.get("gender")},
                "seconds": float(row["duration"]) if row.get("duration") else None,
            }
        return
    with tarfile.open(folder / "test.tar.gz") as archive:
        for member in archive:
            clip = Path(member.name).stem
            if member.isfile() and clip in meta:
                yield {"split": "test", "clip": clip, "audio": archive.extractfile(member).read()}


def read_latam(want_audio: bool):
    for code, country in LATAM.items():
        for gender in ("female", "male"):
            folder = RAW / "latam" / code
            index, archive = folder / f"line_index_{gender}.tsv", folder / f"{code}_{gender}.zip"
            if not index.exists() or not archive.exists():
                continue
            texts = {}
            for line in index.read_text(encoding="utf-8").splitlines():
                if "\t" in line:
                    clip, text = line.split("\t", 1)
                    texts[clip.strip()] = text.strip()
            if not want_audio:
                for clip, text in texts.items():
                    yield {
                        "split": "test",
                        "clip": clip,
                        "speaker": f"{code}:{clip.rsplit('_', 1)[0]}",
                        "text": text,
                        "extra": {"country": country, "gender": gender},
                    }
                continue
            with zipfile.ZipFile(archive) as z:
                for name in z.namelist():
                    if Path(name).stem in texts:
                        yield {"split": "test", "clip": Path(name).stem, "audio": z.read(name)}


READERS = {
    "edacc": read_edacc,
    "ami": read_ami,
    "earnings22": read_earnings22,
    "ciempiess": read_ciempiess,
    "latam": read_latam,
}


def spoken_text(text: str, language: str) -> str | None:
    if language == "es":
        return spell_numbers(text)
    return to_spoken(text, "en")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--corpus", choices=sorted(READERS), required=True)
    p.add_argument("--max-clips", type=int, default=600)
    p.add_argument(
        "--per-speaker",
        type=int,
        help="Most clips from one speaker (one call for earnings22); default depends on the corpus",
    )
    p.add_argument("--min-seconds", type=float, default=1.0)
    p.add_argument("--max-seconds", type=float, default=20.0)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    language, license_, source = INFO[a.corpus]
    # AMI and CIEMPIESS have few test speakers, so each gives more clips.
    a.per_speaker = a.per_speaker or {"ami": 40, "ciempiess": 30, "edacc": 10}.get(a.corpus, 8)
    tokenizer = CharTokenizer("spanish" if language == "es" else "english")
    out = a.output or OUT / a.corpus

    # Pass 1, text only: filter, then shortlist in a fixed hash order, spread over speakers.
    candidates, dropped = defaultdict(list), defaultdict(Counter)
    out.mkdir(parents=True, exist_ok=True)
    for row in READERS[a.corpus](False):
        split, seconds = row["split"], row.get("seconds")
        if seconds is not None and not a.min_seconds <= seconds <= a.max_seconds:
            dropped[split]["duration"] += 1
            continue
        spoken = spoken_text(row["text"], language)
        if spoken is None:
            dropped[split]["numbers_unclear"] += 1
            continue
        text = normalize_text(spoken, tokenizer.normalization)
        if not text:
            dropped[split]["empty_text"] += 1
        elif lexical_normalization_loss(spoken, tokenizer):
            dropped[split]["unspellable_text"] += 1
        else:
            candidates[split].append({**row, "rank": rank(row["clip"]), "norm": text})
    shortlist = {}
    for split, rows in candidates.items():
        rows.sort(key=lambda r: r["rank"])
        per_speaker, keep = Counter(), []
        for row in rows:
            if per_speaker[row["speaker"]] < 2 * a.per_speaker and len(keep) < 3 * a.max_clips:
                per_speaker[row["speaker"]] += 1
                keep.append(row)
        shortlist.update({(split, r["clip"]): r for r in keep})

    # Pass 2: load audio for the shortlist only (16-bit to keep memory small).
    audio = {}
    for row in READERS[a.corpus](True):
        key = (row["split"], row["clip"])
        if key in shortlist and key not in audio:
            wave = decode(row["audio"])
            audio[key] = (np.clip(wave, -1, 1) * 32767).astype(np.int16)

    previous_path = out / "selection.json"
    previous = json.loads(previous_path.read_text()) if previous_path.exists() else None
    summary, metadata = {}, []
    for split in sorted({s for s, _ in shortlist}):
        rows = sorted((r for (s, _), r in shortlist.items() if s == split), key=lambda r: r["rank"])
        per_speaker, chosen = Counter(), []
        for row in rows:
            key = (split, row["clip"])
            if len(chosen) >= a.max_clips or key not in audio:
                continue
            if per_speaker[row["speaker"]] >= a.per_speaker:
                continue
            seconds = len(audio[key]) / 16000
            if not a.min_seconds <= seconds <= a.max_seconds:
                dropped[split]["duration"] += 1
                continue
            per_speaker[row["speaker"]] += 1
            chosen.append((row, audio[key], seconds))
        if not chosen:
            raise SystemExit(f"No usable clips in {split}")
        lines, raw_lines = [], []
        for row, wave, seconds in chosen:
            clip, speaker, original, text = row["clip"], row["speaker"], row["text"], row["norm"]
            extra = row.get("extra") or {}
            rel = f"audio/{split}/{re.sub(r'[^A-Za-z0-9._-]', '_', clip)}.flac"
            target = out / rel
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                sf.write(target, wave, 16000, format="FLAC", subtype="PCM_16")
            lines.append((rel, text))
            raw_lines.append(f"{rel}\t{' '.join(original.split())}\n")
            metadata.append(
                {
                    "file": rel,
                    "text": text,
                    "language": language,
                    "speaker": f"{a.corpus}:{speaker}",
                    "corpus": f"{a.corpus}-{split}",
                    "license": license_,
                    "source": source,
                    "prompt_id": f"{a.corpus}:{clip}",
                    "seconds": round(seconds, 3),
                    **{k: v for k, v in extra.items() if v},
                }
            )
        content = content_fingerprint([(out / rel, text) for rel, text in lines])
        if (
            previous
            and split in previous["sets"]
            and previous["sets"][split]["content_sha256"] != content
        ):
            raise SystemExit(
                f"The {split} set would change; it is frozen. Move the folder away to rebuild."
            )
        (out / f"{split}.tsv").write_text(
            "".join(f"{r}\t{t}\n" for r, t in lines), encoding="utf-8"
        )
        (out / "raw").mkdir(exist_ok=True)
        (out / "raw" / f"{split}.tsv").write_text("".join(raw_lines), encoding="utf-8")
        summary[split] = {
            "examples": len(chosen),
            "speakers": len(per_speaker),
            "audio_hours": round(sum(s for _, _, s in chosen) / 3600, 3),
            "content_sha256": content,
            "excluded": dict(dropped[split]),
        }
    (out / "metadata.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in metadata), encoding="utf-8"
    )
    report = {
        "purpose": "Report only: never used for training or for choosing settings.",
        "corpus": a.corpus,
        "language": language,
        "selection": f"1-{a.max_seconds:g} s, at most {a.max_clips} clips and {a.per_speaker} per speaker, fixed hash order",
        "sets": {**(previous or {}).get("sets", {}), **summary},
        "license": license_,
        "source": source,
    }
    previous_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {k: (v["examples"], v["speakers"], v["audio_hours"]) for k, v in summary.items()}
        )
    )


if __name__ == "__main__":
    main()
