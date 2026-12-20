"""Freeze the promotion set: LibriSpeech dev-clean and dev-other clips used to decide promotions.

The test sets are kept for reporting. Promotion decisions are made on this
separate set so the test sets aren't read again for every candidate.

Selection is deterministic: within each speaker, clips are ranked by a salted
hash of the clip name and the first --per-speaker eligible ones are kept.
Eligibility only looks at duration and whether the transcript survives text
normalisation, never at model results. Speakers that appear in any
--exclude-manifest or --exclude-metadata (training and development data of the
models being compared) are left out.

    python scripts/speech/prepare_promotion_set.py \\
        --exclude-manifest data/training/asr_swan_460_x4/train.tsv \\
        --exclude-manifest data/training/asr_swan_460_x4/dev.tsv

Writes data/speech_promotion/{clean,other}.tsv, metadata.jsonl and
selection.json. Running it again with the same inputs must give the same
clips; if it doesn't, it stops instead of overwriting.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import soundfile as sf
from linguaforge.speech.corpus import lexical_normalization_loss, load_metadata
from linguaforge.speech.dataset import load_librispeech, load_manifest
from linguaforge.speech.overlap import content_fingerprint
from linguaforge.speech.tokenizer import CharTokenizer, normalize_text

SETS = {"clean": "dev-clean", "other": "dev-other"}
SALT = "LinguaForge-promotion-2026:"


def librispeech_speaker(path):
    stem = Path(str(path).replace("\\", "/")).stem
    return stem.split("-")[0] if re.fullmatch(r"\d+-\d+-\d+", stem) else None


def excluded_speakers(manifests, metadata_files):
    """LibriSpeech speaker IDs found in the given training/development data."""
    speakers = set()
    sources = []
    for path in manifests:
        rows = load_manifest(path)
        speakers.update(s for s in (librispeech_speaker(p) for p, _ in rows) if s)
        sources.append({"path": shown(path), "content_sha256": content_fingerprint(rows)})
    for path in metadata_files:
        for record in load_metadata(path).values():
            if record["speaker"].startswith("librispeech:"):
                speakers.add(record["speaker"].split(":", 1)[1])
        sources.append(
            {"path": shown(path), "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}
        )
    return speakers, sources


def shown(path):
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def select(root, split, tokenizer, excluded, per_speaker, min_seconds, max_seconds):
    grouped = defaultdict(list)
    dropped = Counter()
    removed = set()
    for path, text in load_librispeech(root, split):
        speaker = librispeech_speaker(path)
        if speaker in excluded:
            dropped["speaker_in_excluded_data"] += 1
            removed.add(speaker)
            continue
        if lexical_normalization_loss(text, tokenizer):
            dropped["lexical_loss"] += 1
            continue
        if not min_seconds <= sf.info(path).duration <= max_seconds:
            dropped["duration"] += 1
            continue
        grouped[speaker].append((path, normalize_text(text, tokenizer.normalization)))
    selected = []
    for speaker in sorted(grouped):
        rows = sorted(
            grouped[speaker],
            key=lambda r: hashlib.sha256((SALT + Path(r[0]).stem).encode()).hexdigest(),
        )
        selected.extend(rows[:per_speaker])
    return selected, sorted(removed), dropped


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--librispeech", type=Path, default=ROOT / "data/speech_scale/LibriSpeech")
    p.add_argument("--output", type=Path, default=ROOT / "data/speech_promotion")
    p.add_argument("--tokenizer", type=Path, help="Tokenizer whose text rules to apply")
    p.add_argument("--per-speaker", type=int, default=6)
    p.add_argument("--min-seconds", type=float, default=1.0)
    p.add_argument("--max-seconds", type=float, default=18.0)
    p.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    p.add_argument("--exclude-metadata", type=Path, action="append", default=[])
    a = p.parse_args()
    if a.per_speaker < 1:
        p.error("--per-speaker must be positive")
    if not a.exclude_manifest and not a.exclude_metadata:
        p.error("Give the training data with --exclude-manifest or --exclude-metadata")
    tokenizer = CharTokenizer.load(a.tokenizer) if a.tokenizer else CharTokenizer()
    excluded, sources = excluded_speakers(a.exclude_manifest, a.exclude_metadata)
    a.output.mkdir(parents=True, exist_ok=True)
    previous_path = a.output / "selection.json"
    previous = (
        json.loads(previous_path.read_text(encoding="utf-8")) if previous_path.exists() else None
    )
    sets = {}
    manifests = {}
    metadata = []
    for name, split in SETS.items():
        rows, removed, dropped = select(
            a.librispeech, split, tokenizer, excluded, a.per_speaker, a.min_seconds, a.max_seconds
        )
        if not rows:
            raise ValueError(f"No eligible clips in {split}")
        content = content_fingerprint(rows)
        if previous and previous["sets"][name]["content_sha256"] != content:
            raise SystemExit(
                f"The {name} promotion set would change ({split}). It is frozen: check the "
                "--exclude inputs. To start a new promotion set on purpose, move the old folder away."
            )
        manifests[name] = "".join(
            f"{Path(os.path.relpath(Path(path).resolve(), a.output.resolve())).as_posix()}\t{text}\n"
            for path, text in rows
        )
        for path, text in rows:
            metadata.append(
                {
                    "file": Path(
                        os.path.relpath(Path(path).resolve(), a.output.resolve())
                    ).as_posix(),
                    "text": text,
                    "speaker": "librispeech:" + librispeech_speaker(path),
                    "language": "en",
                    "corpus": "LibriSpeech-" + split + "-promotion",
                    "license": "CC BY 4.0",
                    "source": "https://openslr.org/12/",
                    "prompt_id": "librispeech:" + Path(path).stem,
                }
            )
        sets[name] = {
            "split": split,
            "examples": len(rows),
            "speakers": len({librispeech_speaker(path) for path, _ in rows}),
            "audio_hours": sum(sf.info(path).duration for path, _ in rows) / 3600,
            "excluded": dict(dropped),
            "excluded_speakers": removed,
            "content_sha256": content,
            "manifest_sha256": hashlib.sha256(manifests[name].encode("utf-8")).hexdigest(),
        }
    for name, text in manifests.items():
        (a.output / f"{name}.tsv").write_text(text, encoding="utf-8")
    (a.output / "metadata.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in metadata), encoding="utf-8"
    )
    report = {
        "purpose": "Promotion decisions only. Not for training, tuning decoders or reporting results.",
        "sets": sets,
        "selection": (
            f"Up to {a.per_speaker} clips per speaker, ranked by sha256('{SALT}' + clip name); "
            f"{a.min_seconds:g}-{a.max_seconds:g} s; transcript must survive text normalisation."
        ),
        "speakers_in_excluded_data": len(excluded),
        "exclusion_sources": sources,
        "source": "https://openslr.org/12/",
        "license": "CC BY 4.0",
        "limits": "LibriSpeech read audiobook speech only; no regional or conversational speech.",
    }
    (a.output / "selection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps({name: {k: s[k] for k in ("examples", "speakers")} for name, s in sets.items()})
    )


if __name__ == "__main__":
    main()
