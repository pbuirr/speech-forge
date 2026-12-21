"""Word trigram model with stupid backoff, stored in numpy arrays.

Scores the same way as ``NgramLM(order=3)``: trigram count / context count,
else 0.4 × bigram, else 0.4² × unigram, else a floor. The difference is
storage. N-grams are packed into int64 keys over word ids and kept in sorted
arrays, so a model from hundreds of millions of words fits in a few hundred MB,
loads in seconds from one .npz file, and is looked up by binary search.

Counting is vectorised (``count_chunk`` over an id array) so corpora far larger
than a Python dict can hold can be counted in chunks and merged.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np

PAD = "<s>"  # id 0, sentence-start context only


def pack(*ids: np.ndarray, base: int) -> np.ndarray:
    key = np.zeros_like(ids[0], dtype=np.int64)
    for part in ids:
        key = key * base + part.astype(np.int64)
    return key


def sentence_ids(sentences: Iterable[list[str]], index: dict[str, int]) -> np.ndarray:
    """Concatenate sentences as ids, each preceded by two PAD ids; unknown words are -1."""
    out: list[int] = []
    for words in sentences:
        if words:
            out += [0, 0]
            out += [index.get(w, -1) for w in words]
    return np.asarray(out, dtype=np.int64)


def count_chunk(ids: np.ndarray, vocab_size: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Unique packed unigram/bigram/trigram keys and counts for one id array.

    Positions holding a word (id > 0) end an n-gram. N-grams touching an
    unknown word (-1) are skipped, as are unigrams of unknown words.
    """
    if len(ids) < 3:
        empty = (np.zeros(0, np.int64), np.zeros(0, np.int64))
        return {"uni": empty, "bi": empty, "tri": empty}
    w2, w1, w0 = ids[2:], ids[1:-1], ids[:-2]
    word = w2 > 0
    bi = word & (w1 >= 0)
    tri = bi & (w0 >= 0)
    result = {}
    for name, mask, parts in (
        ("uni", word, (w2,)),
        ("bi", bi, (w1, w2)),
        ("tri", tri, (w0, w1, w2)),
    ):
        keys, counts = np.unique(
            pack(*(p[mask] for p in parts), base=vocab_size), return_counts=True
        )
        result[name] = (keys, counts.astype(np.int64))
    return result


def merge_counts(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    keys = np.concatenate([k for k, _ in parts]) if parts else np.zeros(0, np.int64)
    counts = np.concatenate([c for _, c in parts]) if parts else np.zeros(0, np.int64)
    unique, inverse = np.unique(keys, return_inverse=True)
    return unique, np.bincount(inverse, weights=counts, minlength=len(unique)).astype(np.int64)


class CompactNgramLM:
    order = 3
    context_size = 2

    def __init__(
        self,
        words: list[str],
        unigrams: np.ndarray,
        bigrams: tuple[np.ndarray, np.ndarray],
        trigrams: tuple[np.ndarray, np.ndarray],
        alpha: float = 0.4,
        info: dict | None = None,
    ) -> None:
        if not words or words[0] != PAD:
            raise ValueError("Word id 0 must be the sentence-start symbol")
        self.words = words
        self.index = {w: i for i, w in enumerate(words)}
        self.vocab_size = len(words)
        self.alpha = alpha
        self._log_alpha = math.log(alpha)
        self._log_alpha2 = 2 * self._log_alpha
        self.unigrams = unigrams.astype(np.int64)
        self._total = int(self.unigrams[1:].sum())
        self.bi_keys, self.bi_counts = bigrams
        self.tri_keys, self.tri_counts = trigrams
        v = self.vocab_size
        self.bi_ctx = np.bincount(self.bi_keys // v, weights=self.bi_counts, minlength=v).astype(
            np.int64
        )
        self.tri_ctx_keys, self.tri_ctx = merge_counts([(self.tri_keys // v, self.tri_counts)])
        self.info = info or {}
        self._finalized = True
        self._uni_dict = None

    # NgramLM compatibility for the decoder's lookahead table
    @property
    def _uni(self) -> dict[str, int]:
        if self._uni_dict is None:
            self._uni_dict = {w: int(c) for w, c in zip(self.words[1:], self.unigrams[1:]) if c > 0}
        return self._uni_dict

    def finalize(self) -> None:
        pass

    @staticmethod
    def _find(keys: np.ndarray, values: np.ndarray, key: int) -> int:
        i = int(np.searchsorted(keys, key))
        return int(values[i]) if i < len(keys) and keys[i] == key else 0

    def score(self, word: str, context) -> float:
        w = self.index.get(word)
        total = max(self._total, 1)
        if w is None or w == 0:
            return self._log_alpha2 + math.log(1 / (total + 1))
        c1 = self.index.get(context[-1], -1) if context else 0
        c2 = self.index.get(context[-2], -1) if len(context) >= 2 else 0
        v = self.vocab_size
        if c1 >= 0 and c2 >= 0:
            ctx = c2 * v + c1
            count = self._find(self.tri_keys, self.tri_counts, ctx * v + w)
            if count:
                return math.log(count / self._find(self.tri_ctx_keys, self.tri_ctx, ctx))
        if c1 >= 0:
            count = self._find(self.bi_keys, self.bi_counts, c1 * v + w)
            if count:
                return self._log_alpha + math.log(count / int(self.bi_ctx[c1]))
        if self.unigrams[w] > 0:
            return self._log_alpha2 + math.log(int(self.unigrams[w]) / total)
        return self._log_alpha2 + math.log(1 / (total + 1))

    @classmethod
    def from_sentences(cls, sentences: list[list[str]], min_count: int = 1) -> "CompactNgramLM":
        """Small in-memory build, mainly for tests and transcripts-only models."""
        vocab = [PAD] + sorted({w for s in sentences for w in s} - {PAD})
        index = {w: i for i, w in enumerate(vocab)}
        counts = count_chunk(sentence_ids(sentences, index), len(vocab))
        return cls.from_counts(vocab, counts, min_count)

    @classmethod
    def from_counts(cls, vocab, counts, min_count: int, info: dict | None = None):
        unigrams = np.zeros(len(vocab), np.int64)
        keys, values = counts["uni"]
        unigrams[keys] = values
        pruned = []
        for name in ("bi", "tri"):
            keys, values = counts[name]
            keep = values >= min_count
            pruned.append((keys[keep], values[keep]))
        return cls(list(vocab), unigrams, pruned[0], pruned[1], info=info)

    def save(self, path: Path) -> None:
        np.savez(
            path,
            words=np.array("\n".join(self.words)),
            unigrams=self.unigrams,
            bi_keys=self.bi_keys,
            bi_counts=self.bi_counts,
            tri_keys=self.tri_keys,
            tri_counts=self.tri_counts,
            info=np.array(json.dumps(self.info)),
        )

    @classmethod
    def load(cls, path: Path) -> "CompactNgramLM":
        with np.load(path, allow_pickle=False) as data:
            return cls(
                str(data["words"]).split("\n"),
                data["unigrams"],
                (data["bi_keys"], data["bi_counts"]),
                (data["tri_keys"], data["tri_counts"]),
                info=json.loads(str(data["info"])),
            )
