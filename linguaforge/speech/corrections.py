"""Keep transcripts the user corrected in the app as extra speech training data.

Each correction stores the original WAV and one metadata line in the same format
as the other corpora (see corpus.load_metadata), so it can be merged into a
training set with scripts/speech/add_speech_corrections.py. Everything stays in
a local folder that git ignores.
"""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import date
from pathlib import Path

from linguaforge.speech.overlap import pcm_fingerprint

CORPUS = "linguaforge-corrections"
MAX_TEXT = 1000
_lock = threading.Lock()


def clean_text(text: str) -> str:
    """Collapse whitespace so the text fits on one manifest line."""
    text = " ".join(str(text).split())
    if not text:
        raise ValueError("The corrected transcript is empty")
    if len(text) > MAX_TEXT:
        raise ValueError(f"The corrected transcript is longer than {MAX_TEXT} characters")
    return text


def audio_fingerprint(wav: bytes) -> str | None:
    try:
        return pcm_fingerprint(wav)
    except (RuntimeError, ValueError):
        return None


def save_correction(
    folder: Path,
    wav: bytes,
    corrected: str,
    model_transcript: str,
    language: str,
    checkpoint_sha256: str | None = None,
    speaker: str = "local-user",
) -> dict:
    """Store one recording with its corrected transcript and return its metadata."""
    text = clean_text(corrected)
    digest = hashlib.sha256(wav).hexdigest()
    folder = Path(folder)
    metadata = folder / "metadata.jsonl"
    record = {
        "file": f"audio/{digest[:20]}.wav",
        "text": text,
        "speaker": speaker,
        "corpus": CORPUS,
        "language": language,
        "license": "Own recording; not for redistribution",
        "source": "LinguaForge app correction",
        "prompt_id": "correction-" + digest[:20],
        "model_transcript": " ".join(str(model_transcript).split()),
        "checkpoint_sha256": checkpoint_sha256,
        "saved": date.today().isoformat(),
        # Lets add_speech_corrections.py spot a test clip that was played back into the app.
        "pcm_sha256": audio_fingerprint(wav),
    }
    with _lock:
        if metadata.exists() and any(
            json.loads(line)["file"] == record["file"]
            for line in metadata.read_text(encoding="utf-8").splitlines()
            if line
        ):
            raise ValueError("This recording has already been saved")
        (folder / "audio").mkdir(parents=True, exist_ok=True)
        (folder / record["file"]).write_bytes(wav)
        with metadata.open("a", encoding="utf-8") as target:
            target.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def count(folder: Path) -> int:
    metadata = Path(folder) / "metadata.jsonl"
    if not metadata.exists():
        return 0
    return sum(1 for line in metadata.read_text(encoding="utf-8").splitlines() if line)
