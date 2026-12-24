"""Fingerprints and overlap checks that keep evaluation data out of training data.

- content_fingerprint: sha256 of the sorted "basename<TAB>transcript" lines of an
  evaluation set. A hash of the manifest file changes when the audio moves to
  another folder or machine; this one does not.
- pcm_fingerprint: sha256 of the decoded audio (mono, 16 kHz, peak-normalised,
  int16), so the same recording saved as FLAC or WAV, or as stereo, gives the
  same value. A re-recording or a volume change does not match.
- text_overlap: exact sentence matches and shared word 8-grams between
  evaluation transcripts and some training text (LM text, corrections).
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import unicodedata
from pathlib import Path

# Frozen evaluation manifests, relative to the project folder. Missing ones are skipped.
FROZEN_EVALUATION_MANIFESTS = (
    "data/speech_scale/fresh_test/test.tsv",
    "data/speech_challenge/test.tsv",
    "data/speech_dialects/mixed/dev.tsv",
    "data/speech_dialects/mixed/test.tsv",
    "data/speech_promotion/clean.tsv",
    "data/speech_promotion/other.tsv",
    # report-only sets from scripts/speech/prepare_extra_tests.py
    *(
        f"data/testsets/{name}/{split}.tsv"
        for name in ("edacc", "ami", "earnings22", "ciempiess", "latam")
        for split in ("dev", "test")
    ),
)


def frozen_evaluation_manifests(root: Path) -> list[Path]:
    return [
        Path(root) / name for name in FROZEN_EVALUATION_MANIFESTS if (Path(root) / name).is_file()
    ]


def normalise_sentence(text: str) -> str:
    """Lowercase, keep letters, digits and apostrophes, one space between words."""
    text = unicodedata.normalize("NFC", str(text).lower())
    text = "".join(c if unicodedata.category(c)[0] in "LN" or c == "'" else " " for c in text)
    return re.sub(r"\s+", " ", text).strip()


def read_manifest_rows(path: Path) -> list[tuple[str, str]]:
    """(audio path as written, transcript) pairs from a TSV manifest, without touching the audio."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        audio, sep, text = line.partition("\t")
        if not sep:
            raise ValueError(f"{path}: expected audio<TAB>transcript, got {line!r}")
        rows.append((audio.strip(), text.strip()))
    return rows


def content_fingerprint(rows) -> str:
    """Location-independent fingerprint of (audio path, transcript) pairs."""
    lines = sorted(
        f"{Path(str(path).replace(chr(92), '/')).name}\t{normalise_sentence(text)}\n"
        for path, text in rows
    )
    if len(set(lines)) != len(lines):
        raise ValueError("Duplicate clips in evaluation set")
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def manifest_content_fingerprint(path: Path) -> str:
    return content_fingerprint(read_manifest_rows(path))


def pcm_fingerprint(source) -> str:
    """Fingerprint of decoded audio. ``source`` is a path or the bytes of an audio file."""
    import numpy as np
    import soundfile as sf
    from linguaforge.speech.audio import normalize_amplitude, resample, to_mono

    data, rate = sf.read(
        io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else str(source),
        dtype="float32",
        always_2d=True,
    )
    wave = normalize_amplitude(resample(to_mono(data.T), rate, 16000))
    pcm = np.round(np.clip(wave, -1.0, 1.0) * 32767).astype("<i2")
    return hashlib.sha256(pcm.tobytes()).hexdigest()


def ngrams(words: list[str], n: int) -> set[str]:
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def iter_text(path: Path):
    """Transcripts from a manifest (.tsv), speech metadata (.jsonl) or plain text (one sentence a line)."""
    path = Path(path)
    with path.open(encoding="utf-8", errors="replace") as source:
        for line in source:
            if path.suffix == ".tsv":
                if line.strip() and not line.startswith("#"):
                    yield line.partition("\t")[2]
            elif path.suffix == ".jsonl":
                if line.strip():
                    yield json.loads(line).get("text", "")
            else:
                yield line


class EvaluationText:
    """Normalised evaluation sentences and their word n-grams, for checking other text against."""

    def __init__(self, sentences, n: int = 8):
        self.n = n
        self.sentences = [normalise_sentence(s) for s in sentences]
        self.sentence_set = {s for s in self.sentences if s}
        self.ngram_set = set()
        for sentence in self.sentence_set:
            self.ngram_set |= ngrams(sentence.split(), n)

    def line_overlap(self, line: str) -> str | None:
        """'exact' if the line is an evaluation sentence, 'ngram' if it shares an n-gram, else None."""
        sentence = normalise_sentence(line)
        if sentence in self.sentence_set:
            return "exact"
        words = sentence.split()
        if any(
            " ".join(words[i : i + self.n]) in self.ngram_set
            for i in range(len(words) - self.n + 1)
        ):
            return "ngram"
        return None


def text_overlap(evaluation_sentences, training_lines, n: int = 8, min_words: int = 4) -> dict:
    """How much evaluation text appears in some training text.

    Exact matches of sentences shorter than ``min_words`` words are counted
    separately: a short line like "yes sir" turns up in any large corpus.
    """
    evaluation = EvaluationText(evaluation_sentences, n)
    found = set()
    shared = set()
    lines = 0
    for line in training_lines:
        lines += 1
        sentence = normalise_sentence(line)
        if sentence in evaluation.sentence_set:
            found.add(sentence)
        words = sentence.split()
        for i in range(len(words) - n + 1):
            gram = " ".join(words[i : i + n])
            if gram in evaluation.ngram_set:
                shared.add(gram)
    matched = [s for s in evaluation.sentences if s in found]
    long_matches = [s for s in matched if len(s.split()) >= min_words]
    return {
        "evaluation_sentences": len(evaluation.sentences),
        "training_lines": lines,
        "exact_matches": len(long_matches),
        "short_exact_matches": len(matched) - len(long_matches),
        "min_words": min_words,
        "examples": sorted(set(long_matches))[:5],
        "ngram_order": n,
        "evaluation_ngrams": len(evaluation.ngram_set),
        "shared_ngrams": len(shared),
        "shared_ngram_rate": len(shared) / len(evaluation.ngram_set)
        if evaluation.ngram_set
        else 0.0,
    }
