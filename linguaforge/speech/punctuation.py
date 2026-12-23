"""Capital letters and punctuation for recogniser output.

The speech models write lowercase words with no punctuation. This module puts
back what a person would type: "my friend peter lives in lincoln nebraska" ->
"My friend Peter lives in Lincoln, Nebraska." It is a small model trained here
on public text (Tatoeba and Wikipedia), one per language.

For every word the model predicts two things:

- case: lowercase, Capitalised, UPPER, or a mixed form ("iPhone", "McDonald")
  taken from the most common spelling seen in training
- the mark after it: nothing, comma, period, question mark or exclamation mark

Each word is represented by an embedding of the word itself (the most common
words) plus the mean of hashed character 3- to 5-grams, so unseen names still
get a representation; a two-layer bidirectional LSTM reads the sentence.

Spanish opening marks (¿ ¡) are not predicted: they go at the start of the
clause that ends with the matching ? or !. Numbers are written as digits by
itn.py, after this step.
"""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

CASES = ("lower", "capital", "upper", "mixed")
MARKS = ("", ",", ".", "?", "!")
PAD, UNK = 0, 1
NGRAM_BUCKETS = 200_003
MAX_NGRAMS = 24
SENTENCE_END = {".", "?", "!"}


def char_ngrams(word: str) -> list[int]:
    """Hashed character 3- to 5-grams of "<word>", at most MAX_NGRAMS of them."""
    padded = f"<{word}>"
    grams = [padded[i : i + n] for n in (3, 4, 5) for i in range(len(padded) - n + 1)]
    return [1 + zlib.crc32(g.encode()) % (NGRAM_BUCKETS - 1) for g in grams[:MAX_NGRAMS]]


def label_word(word: str) -> tuple[str, int, int, str] | None:
    """Split a written word into (lowercase core, case label, mark label, core).

    "Lincoln," -> ("lincoln", capital, comma, "Lincoln"). Returns None for words this
    scheme can't describe (inner punctuation other than apostrophes and
    hyphens, or more than one trailing mark).
    """
    core = word
    mark = ""
    while core and core[-1] in ",.?!;:\"')]»":
        ch = core[-1]
        core = core[:-1]
        if ch in ",.?!;:":
            mapped = {";": ",", ":": ","}.get(ch, ch)
            # "..." or "?!" keep the strongest mark.
            if not mark or MARKS.index(mapped) > MARKS.index(mark):
                mark = mapped
    core = core.lstrip("\"'([«¿¡")
    if not core or not any(c.isalpha() for c in core):
        return None
    if any(not (c.isalpha() or c in "'-") for c in core):
        return None
    lower = core.lower()
    if core == lower:
        case = 0
    elif len(core) > 1 and core == core.upper():
        case = 2
    elif core == core[0].upper() + core[1:].lower():
        case = 1
    else:
        case = 3
    return lower, case, MARKS.index(mark), core


@dataclass
class Example:
    words: list[str]
    cases: list[int]
    marks: list[int]
    mixed: dict[int, str]  # position -> spelling, for mixed-case words


def label_sentence(text: str) -> Example | None:
    """Label one written sentence, or None if any word can't be labelled."""
    words, cases, marks, mixed = [], [], [], {}
    for token in text.split():
        labelled = label_word(token)
        if labelled is None:
            # A stray mark on its own ("--", "—") just ends the previous word.
            if all(not c.isalnum() for c in token):
                continue
            return None
        if labelled[1] == 3:
            mixed[len(words)] = labelled[3]
        words.append(labelled[0])
        cases.append(labelled[1])
        marks.append(labelled[2])
    if len(words) < 2:
        return None
    return Example(words, cases, marks, mixed)


class Vocabulary:
    def __init__(self, words: list[str], mixed: dict[str, str]):
        self.words = words
        self.index = {w: i + 2 for i, w in enumerate(words)}
        self.mixed = mixed

    def ids(self, words: list[str]) -> list[int]:
        return [self.index.get(w, UNK) for w in words]

    def to_json(self) -> dict:
        return {"words": self.words, "mixed": self.mixed}

    @classmethod
    def from_json(cls, data: dict) -> Vocabulary:
        return cls(data["words"], data["mixed"])


class PunctuationModel(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 192, hidden: int = 256, layers: int = 2):
        super().__init__()
        self.word = nn.Embedding(vocab_size + 2, dim, padding_idx=PAD)
        self.ngram = nn.EmbeddingBag(NGRAM_BUCKETS, dim, mode="mean", padding_idx=0)
        self.lstm = nn.LSTM(
            dim,
            hidden,
            num_layers=layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.2 if layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(0.2)
        self.case = nn.Linear(2 * hidden, len(CASES))
        self.mark = nn.Linear(2 * hidden, len(MARKS))

    def forward(self, word_ids, ngram_ids, lengths):
        batch, length = word_ids.shape
        grams = self.ngram(ngram_ids.view(batch * length, -1)).view(batch, length, -1)
        x = self.dropout(self.word(word_ids) + grams)
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=length)
        out = self.dropout(out)
        return self.case(out), self.mark(out)


def batch_tensors(vocab: Vocabulary, sequences: list[list[str]]):
    """Padded word ids, n-gram ids and lengths for a list of word lists."""
    length = max(len(s) for s in sequences)
    word_ids = torch.zeros(len(sequences), length, dtype=torch.long)
    ngram_ids = torch.zeros(len(sequences), length, MAX_NGRAMS, dtype=torch.long)
    for b, words in enumerate(sequences):
        word_ids[b, : len(words)] = torch.tensor(vocab.ids(words))
        for t, w in enumerate(words):
            grams = char_ngrams(w)
            ngram_ids[b, t, : len(grams)] = torch.tensor(grams)
    lengths = torch.tensor([len(s) for s in sequences])
    return word_ids, ngram_ids, lengths


def apply_labels(
    words: list[str], cases: list[int], marks: list[int], mixed: dict[str, str], language: str
) -> str:
    """Write words with their predicted case and marks."""
    out = []
    for w, case, mark in zip(words, cases, marks):
        if case == 1 or (case == 3 and w not in mixed):
            w = w[:1].upper() + w[1:]
        elif case == 2:
            w = w.upper()
        elif case == 3:
            w = mixed[w]
        out.append(w + MARKS[mark])
    if language == "es":
        start = 0
        for i, mark in enumerate(marks):
            if MARKS[mark] in SENTENCE_END:
                opener = {"?": "¿", "!": "¡"}.get(MARKS[mark])
                if opener:
                    out[start] = opener + out[start]
                start = i + 1
    return " ".join(out)


class Punctuator:
    """A trained model for one language, ready to format transcripts."""

    def __init__(self, model: PunctuationModel, vocab: Vocabulary, language: str):
        self.model = model.eval()
        self.vocab = vocab
        self.language = language

    @classmethod
    def load(cls, path: str | Path) -> Punctuator:
        state = torch.load(path, map_location="cpu", weights_only=True)
        meta = json.loads(state["meta"])
        vocab = Vocabulary.from_json(meta["vocab"])
        model = PunctuationModel(len(vocab.words), **meta["shape"])
        model.load_state_dict(state["weights"])
        return cls(model, vocab, meta["language"])

    @torch.no_grad()
    def format(self, text: str) -> str:
        words = [w.lower() for w in text.split()]
        if not words:
            return text
        case_logits, mark_logits = self.model(*batch_tensors(self.vocab, [words]))
        cases = case_logits[0].argmax(-1).tolist()
        marks = mark_logits[0].argmax(-1).tolist()
        # A transcript is at least one sentence: start with a capital, end with a mark.
        cases[0] = max(cases[0], 1) if cases[0] != 3 else 3
        if MARKS[marks[-1]] not in SENTENCE_END:
            marks[-1] = MARKS.index(".")
        if self.language == "en":
            for i, w in enumerate(words):
                if w == "i" or w.startswith("i'"):
                    cases[i] = max(cases[i], 1)
        return apply_labels(words, cases, marks, self.vocab.mixed, self.language)


def save_model(
    path: str | Path,
    model: PunctuationModel,
    vocab: Vocabulary,
    language: str,
    shape: dict,
    extra: dict | None = None,
) -> None:
    meta = {"vocab": vocab.to_json(), "language": language, "shape": shape, **(extra or {})}
    torch.save({"weights": model.state_dict(), "meta": json.dumps(meta)}, path)
