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


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--corpus", type=Path, default=ROOT / "data/lm/librispeech-lm-norm.txt.gz")
    p.add_argument("--transcripts", type=Path, nargs="+", required=True)
    p.add_argument("--exclude", type=Path, nargs="+", default=[], help="Evaluation manifests")
    p.add_argument("--tokenizer", type=Path, help="Tokenizer whose text normalisation to use")
    p.add_argument("--max-words", type=int, default=200_000_000)
    p.add_argument("--vocab", type=int, default=200_000)
    p.add_argument("--min-count", type=int, default=2)
    p.add_argument("--chunk-words", type=int, default=20_000_000)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    norm = (CharTokenizer.load(a.tokenizer) if a.tokenizer else CharTokenizer()).normalization
    if not a.corpus.exists():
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

    # Pass 1: vocabulary.
    start = time.time()
    frequency = Counter()
    dropped = [0]
    for words in kept(corpus_sentences(a.corpus, norm, a.max_words), dropped):
        frequency.update(words)
    vocab_words = {w for w, _ in frequency.most_common(a.vocab)}
    vocab_words |= {w for words in transcripts for w in words}
    vocab = [PAD] + sorted(vocab_words - {PAD})
    if len(vocab) >= 2**21:
        raise SystemExit("Vocabulary too large for 63-bit trigram keys")
    index = {w: i for i, w in enumerate(vocab)}
    print(json.dumps({"vocab": len(vocab), "seconds": round(time.time() - start)}), flush=True)

    # Pass 2: counts, in chunks.
    parts = {"uni": [], "bi": [], "tri": []}

    def flush(batch):
        if batch:
            for name, value in count_chunk(sentence_ids(batch, index), len(vocab)).items():
                parts[name].append(value)

    batch, words_in_batch, corpus_words, corpus_sentences_kept = [], 0, 0, 0
    dropped = [0]
    for words in kept(corpus_sentences(a.corpus, norm, a.max_words), dropped):
        batch.append(words)
        words_in_batch += len(words)
        corpus_words += len(words)
        corpus_sentences_kept += 1
        if words_in_batch >= a.chunk_words:
            flush(batch)
            for name in parts:  # merge as we go to bound memory
                parts[name] = [merge_counts(parts[name])]
            print(
                json.dumps({"words": corpus_words, "seconds": round(time.time() - start)}),
                flush=True,
            )
            batch, words_in_batch = [], 0
    flush(batch)
    flush([w for w in transcripts if spans(w).isdisjoint(blocked)] if blocked else transcripts)
    counts = {name: merge_counts(value) for name, value in parts.items()}
    info = {
        "corpus": CORPUS_URL,
        "corpus_sha256": hashlib.sha256(a.corpus.read_bytes()).hexdigest(),
        "corpus_words_used": corpus_words,
        "corpus_sentences_used": corpus_sentences_kept,
        "corpus_sentences_dropped_for_overlap": dropped[0],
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
