"""Download modern public text (English or Spanish) for the word language model.

The book model (librispeech-lm-norm, 19th- and early 20th-century books) is
missing everyday words such as weekdays, food and technology. This script
fetches two public text sources and writes them as normalised sentences, one
per line, gzipped, for build_word_lm.py --extra-corpus:

  tatoeba    Tatoeba English sentences (CC BY 2.0 FR): short everyday sentences
  wikitext   WikiText-103 raw training text (CC BY-SA 3.0): Wikipedia articles,
             names and places
  tatoeba_es Tatoeba Spanish sentences (CC BY 2.0 FR)
  wikipedia_es  Spanish Wikipedia (wikimedia/wikipedia 20231101.es, CC BY-SA
             4.0), the first --wikipedia-files Parquet files

Spanish digits are spelled out where the reading is certain
(linguaforge.speech.numbers_es); other sentences with digits are dropped.

Sentences whose normalisation would lose words (digits, symbols, letters
outside the model's alphabet) are dropped rather than rewritten, as for the
speech transcripts. No overlap filtering happens here; build_word_lm.py
drops any sentence that shares 8 words with an evaluation sentence.

Example:
    python scripts/speech/download_lm_text.py --sources tatoeba wikitext --output-dir data/lm/text
"""

from __future__ import annotations

import argparse
import bz2
import gzip
import hashlib
import io
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from linguaforge.speech.corpus import lexical_normalization_loss  # noqa: E402
from linguaforge.speech.tokenizer import CharTokenizer, normalize_text  # noqa: E402

SOURCES = {
    "tatoeba": {
        "urls": ["https://downloads.tatoeba.org/exports/per_language/eng/eng_sentences.tsv.bz2"],
        "license": "CC BY 2.0 FR",
    },
    "wikitext": {
        "urls": [
            "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
            f"wikitext-103-raw-v1/train-0000{i}-of-00002.parquet"
            for i in range(2)
        ],
        "license": "CC BY-SA 3.0",
    },
    "tatoeba_es": {
        "urls": ["https://downloads.tatoeba.org/exports/per_language/spa/spa_sentences.tsv.bz2"],
        "license": "CC BY 2.0 FR",
        "language": "es",
    },
    "wikipedia_es": {
        "hub": ("wikimedia/wikipedia", "20231101.es"),
        "license": "CC BY-SA 4.0",
        "language": "es",
    },
}
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÑ¿¡\"'])")


def fetch(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print("downloading", url, flush=True)
        tmp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    return path


def tatoeba_sentences(path: Path):
    with bz2.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            fields = line.rstrip("\n").split("\t")
            if len(fields) >= 3:
                yield fields[2]


def detokenize_wikitext(line: str) -> str:
    """Undo WikiText's spacing: 'game 's' -> "game's", ' @-@ ' -> '-'."""
    line = line.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    line = re.sub(r" (n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", line)
    line = re.sub(r" ([.,;:!?)])", r"\1", line)
    return re.sub(r"([(]) ", r"\1", line)


def wikitext_sentences(paths: list[Path]):
    import pyarrow.parquet as pq

    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(columns=["text"], batch_size=10_000):
            for line in batch.column(0).to_pylist():
                line = line.strip()
                if not line or line.startswith("="):  # blank or section heading
                    continue
                yield from SENTENCE_SPLIT.split(detokenize_wikitext(line))


def wikipedia_sentences(paths: list[Path]):
    import pyarrow.parquet as pq

    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(columns=["text"], batch_size=2_000):
            for article in batch.column(0).to_pylist():
                for line in article.split("\n"):
                    line = line.strip()
                    if line and len(line.split()) > 3:  # skip headings and list stubs
                        yield from SENTENCE_SPLIT.split(line)


def clean(sentences, tokenizer, min_words: int = 3, language: str = "en"):
    """Normalised sentences, dropping any whose normalisation would lose words."""
    from linguaforge.speech.numbers_es import spell_numbers

    counts = {"kept": 0, "dropped_lossy": 0, "dropped_short": 0, "words": 0}
    out = []
    for text in sentences:
        if language == "es":
            spelled = spell_numbers(text)
            if spelled is None:
                counts["dropped_lossy"] += 1
                continue
            text = spelled
        if lexical_normalization_loss(text, tokenizer):
            counts["dropped_lossy"] += 1
            continue
        words = normalize_text(text, tokenizer.normalization).split()
        if len(words) < min_words:
            counts["dropped_short"] += 1
            continue
        counts["kept"] += 1
        counts["words"] += len(words)
        out.append(" ".join(words))
    return out, counts


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sources", nargs="+", choices=sorted(SOURCES), default=sorted(SOURCES))
    p.add_argument("--output-dir", type=Path, default=ROOT / "data/lm/text")
    p.add_argument("--tokenizer", type=Path, help="Tokenizer whose normalisation to use")
    p.add_argument("--wikipedia-files", type=int, default=8)
    a = p.parse_args()
    raw = a.output_dir / "raw"
    for name in a.sources:
        source = SOURCES[name]
        language = source.get("language", "en")
        if a.tokenizer:
            tokenizer = CharTokenizer.load(a.tokenizer)
        else:
            tokenizer = CharTokenizer("spanish" if language == "es" else "english")
        if tokenizer.normalization != ("spanish" if language == "es" else "english"):
            p.error(f"{name} needs a tokenizer for its language")
        if "hub" in source:
            from scripts.speech.download_hf_parquet import FILE, listing

            dataset, folder = source["hub"]
            parts = listing(dataset, folder)[: a.wikipedia_files]
            source = {
                **source,
                "urls": [FILE.format(dataset=dataset, path=f["path"]) for f in parts],
            }
        files = [fetch(url, raw / url.rsplit("/", 1)[1]) for url in source["urls"]]
        if name.startswith("tatoeba"):
            sentences = tatoeba_sentences(files[0])
        elif name == "wikitext":
            sentences = wikitext_sentences(files)
        else:
            sentences = wikipedia_sentences(files)
        kept, counts = clean(sentences, tokenizer, language=language)
        out = a.output_dir / f"{name}.txt.gz"
        buffer = io.BytesIO()
        with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as f:
            f.write(("\n".join(kept) + "\n").encode("utf-8"))
        out.write_bytes(buffer.getvalue())
        info = {
            "source": name,
            "urls": source["urls"],
            "language": language,
            "license": source["license"],
            "downloads_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
            "normalization": tokenizer.normalization,
            "output_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
            **counts,
        }
        out.with_suffix("").with_suffix(".json").write_text(
            json.dumps(info, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
