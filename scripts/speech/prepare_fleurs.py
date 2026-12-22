"""Build frozen FLEURS sets for any language: dev for choosing settings, test for reporting.

FLEURS (Google, CC BY 4.0) has the same read Wikipedia-style sentences in 100+
languages, so a FLEURS number is comparable across languages. This fetches
the chosen splits of one language (FLEURS codes: es_419 for Spanish, en_us,
cmn_hans_cn, ar_eg ...), converts the audio to 16 kHz mono WAV under
<output>/audio/, and writes <split>.tsv, metadata.jsonl and selection.json.

Transcripts the model's alphabet can't spell are dropped. For Spanish, digits
are first spelled out where the reading is certain (numbers_es); otherwise
the sentence is dropped. Like the other test sets the selection is frozen: a
rerun that would change a set stops. The cased source transcripts stay in
raw/<split>.tsv for score_named_words.py.

Example:
    python scripts/speech/prepare_fleurs.py --fleurs-language es_419 --language es \\
        --tokenizer data/tokenizer_es.json --output data/fleurs_es
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import soundfile as sf  # noqa: E402

from linguaforge.speech.corpus import lexical_normalization_loss  # noqa: E402
from linguaforge.speech.numbers_es import spell_numbers  # noqa: E402
from linguaforge.speech.overlap import content_fingerprint  # noqa: E402
from linguaforge.speech.tokenizer import CharTokenizer, normalize_text  # noqa: E402
from scripts.speech.prepare_realworld_english import fetch  # noqa: E402

FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/main/data"
NORMALISATION = {"en": "english", "es": "spanish"}


def extract(tar: Path, out: Path) -> None:
    marker = out / ".extracted"
    if marker.exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar) as archive:
        for member in archive.getmembers():
            if member.isfile() and member.name.endswith(".wav"):
                member.name = Path(member.name).name  # flat folder, no path tricks
                archive.extract(member, out, filter="data")
    marker.write_text("ok\n")


def rows_for(tsv: Path, audio: Path, language: str, tokenizer, fleurs_language: str, split: str):
    rows, dropped = [], {"numbers_unclear": 0, "unspellable_text": 0, "missing_audio": 0}
    with open(tsv, encoding="utf-8", newline="") as f:
        for fields in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            # id, file name, raw transcription, normalised transcription, ..., gender
            sentence_id, name, raw_text = fields[0], fields[1], fields[2]
            if language == "es":
                spelled = spell_numbers(raw_text)
                if spelled is None:
                    dropped["numbers_unclear"] += 1
                    continue
                raw_text = spelled
            if lexical_normalization_loss(raw_text, tokenizer):
                dropped["unspellable_text"] += 1
                continue
            wav = audio / name
            if not wav.exists():
                dropped["missing_audio"] += 1
                continue
            rows.append(
                (
                    wav,
                    normalize_text(raw_text, tokenizer.normalization),
                    {
                        "speaker": f"fleurs-{fleurs_language}:{name}",  # FLEURS gives no ids
                        "corpus": f"FLEURS-{fleurs_language}-{split}",
                        "source": "https://huggingface.co/datasets/google/fleurs",
                        "prompt_id": f"fleurs-{fleurs_language}:{sentence_id}",
                        "gender": fields[-1] if len(fields) > 6 else "",
                    },
                )
            )
    return rows, dropped


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--fleurs-language", required=True, help="FLEURS code, e.g. es_419")
    p.add_argument("--language", required=True, help="Language tag stored in metadata, e.g. es")
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--splits", nargs="+", choices=("dev", "test"), default=["dev", "test"])
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    tokenizer = CharTokenizer.load(a.tokenizer)
    expected = NORMALISATION.get(a.language, "unicode")
    if tokenizer.normalization != expected:
        p.error(f"--language {a.language} needs a tokenizer with {expected!r} normalisation")
    base = f"{FLEURS}/{a.fleurs_language}"
    raw = a.output / "raw"
    previous_path = a.output / "selection.json"
    previous = json.loads(previous_path.read_text()) if previous_path.exists() else None
    summary, metadata = {}, []
    for split in a.splits:
        tsv, tar = raw / f"{split}.tsv", raw / f"{split}.tar.gz"
        for path, url in ((tsv, f"{base}/{split}.tsv"), (tar, f"{base}/audio/{split}.tar.gz")):
            if not path.exists() and fetch(url, path) is None:
                raise SystemExit(f"FLEURS file not found: {url}")
        audio = a.output / "audio" / split
        extract(tar, audio)
        rows, dropped = rows_for(tsv, audio, a.language, tokenizer, a.fleurs_language, split)
        if not rows:
            raise SystemExit(f"No usable clips in {split}")
        content = content_fingerprint([(wav, text) for wav, text, _ in rows])
        if previous and split in previous["sets"]:
            if previous["sets"][split]["content_sha256"] != content:
                raise SystemExit(
                    f"The {split} set would change; it is frozen. Move the folder away to rebuild."
                )
        lines = []
        for wav, text, info in rows:
            rel = Path(os.path.relpath(wav.resolve(), a.output.resolve())).as_posix()
            lines.append(f"{rel}\t{text}\n")
            metadata.append(
                {"file": rel, "text": text, "language": a.language, **info, "license": "CC BY 4.0"}
            )
        (a.output / f"{split}.tsv").write_text("".join(lines), encoding="utf-8")
        summary[split] = {
            "examples": len(rows),
            "audio_hours": sum(sf.info(str(wav)).duration for wav, _, _ in rows) / 3600,
            "content_sha256": content,
            "excluded": dropped,
        }
    (a.output / "metadata.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in metadata), encoding="utf-8"
    )
    report = {
        "purpose": "dev: choosing decoder settings; test: reporting only.",
        "fleurs_language": a.fleurs_language,
        "language": a.language,
        "normalization": tokenizer.normalization,
        "sets": {**(previous or {}).get("sets", {}), **summary},
        "source": f"https://huggingface.co/datasets/google/fleurs ({a.fleurs_language})",
    }
    previous_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: (v["examples"], round(v["audio_hours"], 2)) for k, v in summary.items()}))


if __name__ == "__main__":
    main()
