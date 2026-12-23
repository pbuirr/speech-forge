"""Build training text for the capitals-and-punctuation model (punctuation.py).

Reads the raw, cased text already downloaded by download_lm_text.py (Tatoeba
and WikiText for English; Tatoeba and Wikipedia for Spanish), writes numbers as
words the way the speech models hear them, and labels every word with its case
and the mark after it:

    python scripts/speech/prepare_punctuation_data.py --language en

Sentences that can't be labelled cleanly (symbols, numbers that can't be read
out, characters outside the recogniser's alphabet) are dropped and counted.
FLEURS dev and test sentences are left out, so FLEURS can test the model
(evaluate_punctuation.py). A fixed 0.5% of sentences, chosen by hash, is kept
apart as dev for choosing when to stop training.

Writes data/punctuation/<language>/{train,dev}.jsonl.gz and info.json.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/speech"))
from download_lm_text import tatoeba_sentences, wikipedia_sentences, wikitext_sentences  # noqa: E402

from linguaforge.speech.itn import to_spoken  # noqa: E402
from linguaforge.speech.numbers_es import spell_numbers  # noqa: E402
from linguaforge.speech.punctuation import label_sentence  # noqa: E402
from linguaforge.speech.tokenizer import normalize_text  # noqa: E402

RAW = ROOT / "data/lm/text/raw"
SOURCES = {
    "en": [
        ("tatoeba", lambda: tatoeba_sentences(RAW / "eng_sentences.tsv.bz2")),
        ("wikitext", lambda: wikitext_sentences(sorted(RAW.glob("train-0000?-of-00002.parquet")))),
    ],
    "es": [
        ("tatoeba_es", lambda: tatoeba_sentences(RAW / "spa_sentences.tsv.bz2")),
        ("wikipedia_es", lambda: wikipedia_sentences(sorted(RAW.glob("train-*-of-00013.parquet")))),
    ],
}
FLEURS = {"en": ["data/fleurs_en/raw"], "es": ["data/fleurs_es/raw"]}
MODES = {"en": "english", "es": "spanish"}


def fleurs_sentences(language: str) -> set[str]:
    """Normalised FLEURS dev/test sentences, to keep them out of training."""
    seen = set()
    for folder in FLEURS[language]:
        for path in sorted((ROOT / folder).glob("*.tsv")):
            for line in path.read_text(encoding="utf-8").splitlines():
                fields = line.split("\t")
                if len(fields) > 2:
                    seen.add(normalize_text(fields[2], MODES[language]))
    return seen


def spoken(text: str, language: str) -> str | None:
    if language == "es":
        return spell_numbers(text)
    return to_spoken(text, "en")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--language", choices=sorted(SOURCES), required=True)
    p.add_argument("--max-per-source", type=int, default=3_000_000)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    out_dir = a.output or ROOT / "data/punctuation" / a.language
    out_dir.mkdir(parents=True, exist_ok=True)
    held_out = fleurs_sentences(a.language)
    mode = MODES[a.language]
    counts = {}
    with (
        gzip.open(out_dir / "train.jsonl.gz", "wt", encoding="utf-8") as train,
        gzip.open(out_dir / "dev.jsonl.gz", "wt", encoding="utf-8") as dev,
    ):
        for name, sentences in SOURCES[a.language]:
            c = counts[name] = {
                "kept": 0,
                "dev": 0,
                "dropped_numbers": 0,
                "dropped_labels": 0,
                "dropped_alphabet": 0,
                "dropped_fleurs": 0,
                "words": 0,
            }
            for text in sentences():
                if c["kept"] + c["dev"] >= a.max_per_source:
                    break
                try:
                    text = spoken(text.strip(), a.language)
                except (ValueError, KeyError, IndexError):
                    text = None  # a number the reader can't say; skip the sentence
                if text is None:
                    c["dropped_numbers"] += 1
                    continue
                example = label_sentence(text)
                if example is None:
                    c["dropped_labels"] += 1
                    continue
                joined = " ".join(example.words)
                if normalize_text(joined, mode) != joined:
                    c["dropped_alphabet"] += 1
                    continue
                if joined in held_out:
                    c["dropped_fleurs"] += 1
                    continue
                record = {"w": example.words, "c": example.cases, "m": example.marks}
                if example.mixed:
                    record["x"] = {str(k): v for k, v in example.mixed.items()}
                line = json.dumps(record, ensure_ascii=False)
                bucket = int(hashlib.sha256(joined.encode()).hexdigest()[:8], 16) % 1000
                if bucket < 5:
                    dev.write(line + "\n")
                    c["dev"] += 1
                else:
                    train.write(line + "\n")
                    c["kept"] += 1
                c["words"] += len(example.words)
            print(name, json.dumps(c), flush=True)
    info = {"language": a.language, "sources": counts, "fleurs_held_out": len(held_out)}
    (out_dir / "info.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
