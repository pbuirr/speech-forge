"""Word lists that the decoder favours: names, places and other words the user needs.

A bias list is plain text, one word or phrase a line (``#`` starts a comment),
so a user can edit it by hand. Each line is normalised the same way as the
transcripts and split into words; the decoder gives a small bonus per
character while a word being spelled could still become a listed word, keeps
it if the word is completed, and drops it again if the spelling leaves the
list. Listed words also escape the out-of-vocabulary penalty.

``corrected_words`` harvests candidates from the correction button: words the
user typed that the recogniser did not produce.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from linguaforge.speech.tokenizer import normalize_text

MAX_WORDS = 5000


@dataclass(frozen=True)
class BiasList:
    words: frozenset[str]
    prefixes: frozenset[str] = field(init=False)

    def __post_init__(self):
        if len(self.words) > MAX_WORDS:
            raise ValueError(f"A bias list holds at most {MAX_WORDS} words")
        prefixes = {w[:i] for w in self.words for i in range(1, len(w) + 1)}
        object.__setattr__(self, "prefixes", frozenset(prefixes))

    @classmethod
    def from_lines(cls, lines, normalization: str = "english") -> "BiasList":
        words = set()
        for line in lines:
            line = line.split("#", 1)[0]
            words.update(normalize_text(line, normalization).split())
        return cls(frozenset(words))

    @classmethod
    def load(cls, path: Path, normalization: str = "english") -> "BiasList":
        return cls.from_lines(Path(path).read_text(encoding="utf-8").splitlines(), normalization)

    def __len__(self) -> int:
        return len(self.words)


def corrected_words(
    metadata: Path,
    language: str | None = None,
    normalization: str = "english",
    min_length: int = 3,
    known=None,
) -> dict[str, int]:
    """Words in corrected transcripts that the model's transcript lacked, with counts.

    ``known`` (a container of ordinary words, such as a word model's
    vocabulary) leaves out everyday words, so mostly names remain.
    """
    from linguaforge.speech.evaluate import align_units

    counts: dict[str, int] = {}
    path = Path(metadata)
    if not path.exists():
        return counts
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if language and record.get("language", "").split("-")[0] != language.split("-")[0]:
            continue
        reference = normalize_text(record.get("text", ""), normalization).split()
        hypothesis = normalize_text(record.get("model_transcript", ""), normalization).split()
        for ref_word, hyp_word in align_units(reference, hypothesis):
            if ref_word is None or ref_word == hyp_word or len(ref_word) < min_length:
                continue
            if known is not None and ref_word in known:
                continue
            counts[ref_word] = counts.get(ref_word, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
