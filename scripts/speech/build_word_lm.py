"""Build a compact word trigram model from the LibriSpeech LM corpus and training transcripts.

The LibriSpeech language-model corpus (OpenSLR 11, public domain texts from
Project Gutenberg, about 800M words, already normalised to upper-case words)
excludes the books of LibriSpeech dev and test. On top of that, any corpus
sentence that shares an 8-word sequence with (or equals) a sentence of an
evaluation manifest given with --exclude is dropped, so no scored text is in
the model.

Counting is chunked and vectorised (linguaforge.core.compact_lm), the
vocabulary is the --vocab most frequent corpus words plus every
training-transcript word, and bigrams/trigrams seen fewer than --min-count
times are pruned. The result is one .npz file that evaluation and the app load
with --word-lm.

--extra-corpus adds more text (one normalised sentence a line, from
download_lm_text.py) as PATH[:MAX_WORDS[:WEIGHT]]. Its n-gram counts are
multiplied by WEIGHT, so a small modern corpus is not drowned out by 200M
words of books. The same overlap rule applies to every corpus.
--max-words 0 leaves the English book corpus out (for other languages).

Example:
    python scripts/speech/build_word_lm.py --transcripts data/speech_scale/980h/train.tsv \\
        --exclude data/speech_promotion/clean.tsv data/speech_promotion/other.tsv ... \\
        --max-words 200000000 --output data/lm/librispeech_word3.npz
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from linguaforge.core.compact_lm import (  # noqa: E402
    PAD,
    CompactNgramLM,
    count_chunk,
    merge_counts,
    sentence_ids,
)
from linguaforge.speech.dataset import load_manifest  # noqa: E402
from linguaforge.speech.tokenizer import CharTokenizer, normalize_text  # noqa: E402

CORPUS_URL = "https://www.openslr.org/resources/11/librispeech-lm-norm.txt.gz"
SPAN = 8  # words shared with an evaluation sentence that drop a corpus sentence


def spans(words: list[str]) -> set[tuple[str, ...]]:
    if len(words) <= SPAN:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + SPAN]) for i in range(len(words) - SPAN + 1)}


def corpus_sentences(path: Path, normalization: str, limit: int):
    seen = 0
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            words = normalize_text(line, normalization).split()
            if not words:
                continue
            yield words
            seen += len(words)
            if seen >= limit:
                return


def extra_sentences(path: Path, limit: int):
    """Already-normalised sentences, one a line (.txt or .txt.gz)."""
    opener = gzip.open if path.suffix == ".gz" else open
    seen = 0
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            words = line.split()
            if not words:
                continue
            yield words
            seen += len(words)
            if seen >= limit:
                return


def parse_extra(spec: str) -> tuple[Path, int, int]:
    parts = spec.split(":")
    if not 1 <= len(parts) <= 3:
        raise ValueError(f"Expected PATH[:MAX_WORDS[:WEIGHT]], got {spec!r}")
    limit = int(parts[1]) if len(parts) > 1 and parts[1] else 10**12
    weight = int(parts[2]) if len(parts) > 2 else 1
    if limit < 1 or not 1 <= weight <= 100:
        raise ValueError("MAX_WORDS must be positive and WEIGHT within 1..100")
    return Path(parts[0]), limit, weight


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--corpus", type=Path, default=ROOT / "data/lm/librispeech-lm-norm.txt.gz")
    p.add_argument("--transcripts", type=Path, nargs="+", required=True)
    p.add_argument("--exclude", type=Path, nargs="+", default=[], help="Evaluation manifests")
    p.add_argument("--tokenizer", type=Path, help="Tokenizer whose text normalisation to use")
    p.add_argument("--max-words", type=int, default=200_000_000)
    p.add_argument(
        "--extra-corpus",
        action="append",
        default=[],
        metavar="PATH[:MAX_WORDS[:WEIGHT]]",
        help="More normalised text; its counts are multiplied by WEIGHT",
    )
    p.add_argument("--vocab", type=int, default=200_000)
    p.add_argument("--min-count", type=int, default=2)
    p.add_argument("--chunk-words", type=int, default=20_000_000)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    extras = [parse_extra(spec) for spec in a.extra_corpus]
    for path, _, _ in extras:
        if not path.exists():
            p.error(f"Extra corpus not found: {path}")
    if a.max_words <= 0 and not extras:
        p.error("--max-words 0 needs at least one --extra-corpus")
    norm = (CharTokenizer.load(a.tokenizer) if a.tokenizer else CharTokenizer()).normalization
    if a.max_words > 0 and not a.corpus.exists():
        a.corpus.parent.mkdir(parents=True, exist_ok=True)
        print("downloading", CORPUS_URL, flush=True)
        tmp = a.corpus.with_suffix(".part")
        urllib.request.urlretrieve(CORPUS_URL, tmp)
        tmp.replace(a.corpus)

    transcripts = [
        normalize_text(text, norm).split()
        for path in a.transcripts
        for _, text in load_manifest(path)
    ]
    blocked: set[tuple[str, ...]] = set()
    for path in a.exclude:
        for _, text in load_manifest(path):
            blocked |= spans(normalize_text(text, norm).split())

    def kept(sentences, dropped):
        for words in sentences:
            if blocked and not spans(words).isdisjoint(blocked):
                dropped[0] += 1
                continue
            yield words

    def sources():
        """(name, sentences, weight) for the book corpus and each extra corpus."""
        if a.max_words > 0:
            yield CORPUS_URL, corpus_sentences(a.corpus, norm, a.max_words), 1
        for path, limit, weight in extras:
            yield str(path), extra_sentences(path, limit), weight

    # Pass 1: vocabulary.
    start = time.time()
    frequency = Counter()
    dropped = [0]
    for _, sentences, weight in sources():
        for words in kept(sentences, dropped):
            for w in words:
                frequency[w] += weight
    vocab_words = {w for w, _ in frequency.most_common(a.vocab)}
    vocab_words |= {w for words in transcripts for w in words}
    vocab = [PAD] + sorted(vocab_words - {PAD})
    if len(vocab) >= 2**21:
        raise SystemExit("Vocabulary too large for 63-bit trigram keys")
    index = {w: i for i, w in enumerate(vocab)}
    print(json.dumps({"vocab": len(vocab), "seconds": round(time.time() - start)}), flush=True)

    # Pass 2: counts, in chunks.
    parts = {"uni": [], "bi": [], "tri": []}

    def flush(batch, weight=1):
        if batch:
            for name, (keys, counts) in count_chunk(sentence_ids(batch, index), len(vocab)).items():
                parts[name].append((keys, counts * weight))

    used = {}
    corpus_words, corpus_sentences_kept, corpus_dropped = 0, 0, 0
    for source, sentences, weight in sources():
        batch, words_in_batch = [], 0
        dropped = [0]
        stats = used[source] = {"words": 0, "sentences": 0, "weight": weight}
        for words in kept(sentences, dropped):
            batch.append(words)
            words_in_batch += len(words)
            stats["words"] += len(words)
            stats["sentences"] += 1
            if words_in_batch >= a.chunk_words:
                flush(batch, weight)
                for name in parts:  # merge as we go to bound memory
                    parts[name] = [merge_counts(parts[name])]
                print(
                    json.dumps({"source": source, **stats, "seconds": round(time.time() - start)}),
                    flush=True,
                )
                batch, words_in_batch = [], 0
        flush(batch, weight)
        stats["sentences_dropped_for_overlap"] = dropped[0]
        if source == CORPUS_URL:
            corpus_words, corpus_sentences_kept = stats["words"], stats["sentences"]
            corpus_dropped = dropped[0]
    flush([w for w in transcripts if spans(w).isdisjoint(blocked)] if blocked else transcripts)
    counts = {name: merge_counts(value) for name, value in parts.items()}
    info = {
        "corpus": CORPUS_URL if a.max_words > 0 else None,
        "corpus_sha256": (
            hashlib.sha256(a.corpus.read_bytes()).hexdigest() if a.max_words > 0 else None
        ),
        "corpus_words_used": corpus_words,
        "corpus_sentences_used": corpus_sentences_kept,
        "corpus_sentences_dropped_for_overlap": corpus_dropped,
        "extra_corpora": {
            source: {
                **stats,
                "sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest(),
            }
            for source, stats in used.items()
            if source != CORPUS_URL
        },
        "overlap_rule": f"sentence equal to, or sharing {SPAN} consecutive words with, an excluded manifest sentence",
        "excluded_manifests": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in a.exclude
        },
        "transcripts": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in a.transcripts
        },
        "vocab": len(vocab),
        "min_count": a.min_count,
        "normalization": norm,
    }
    model = CompactNgramLM.from_counts(vocab, counts, a.min_count, info=info)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(a.output)
    info.update(
        bigrams=len(model.bi_keys),
        trigrams=len(model.tri_keys),
        file_bytes=a.output.stat().st_size,
        seconds=round(time.time() - start),
    )
    a.output.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
