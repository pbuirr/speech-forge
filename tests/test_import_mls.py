import json
from pathlib import Path
import sys

import numpy as np
import pytest
import soundfile as sf


def make_mls(raw, split, clips):
    folder = raw / split
    transcripts, segments = [], []
    for clip, text, seconds in clips:
        speaker, book, _ = clip.split("_")
        path = folder / "audio" / speaker / book / f"{clip}.flac"
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, np.zeros(16000, dtype="float32"), 16000, format="FLAC")
        transcripts.append(f"{clip}\t{text}\n")
        segments.append(f"{clip}\thttp://x 0.0 {seconds}\n")
    (folder / "transcripts.txt").write_text("".join(transcripts), encoding="utf-8")
    (folder / "segments.txt").write_text("".join(segments), encoding="utf-8")


def test_mls_spanish_import(tmp_path, monkeypatch):
    from linguaforge.speech.corpus import load_metadata
    from linguaforge.speech.dataset import load_manifest
    from linguaforge.speech.tokenizer import CharTokenizer
    from scripts.speech import import_mls

    raw = tmp_path / "mls_spanish"
    make_mls(
        raw,
        "train",
        [
            ("10_20_000001", "el niño corrió", 5.0),
            ("10_20_000002", "muy corto", 0.4),
            ("11_21_000001", "año 3", 5.0),
        ],
    )
    make_mls(raw, "dev", [("12_22_000001", "la señora habló", 4.0)])
    make_mls(raw, "test", [("13_23_000001", "qué pasó aquí", 3.0)])
    tokenizer = tmp_path / "tok.json"
    CharTokenizer("spanish").save(tokenizer)
    out = tmp_path / "mls_es"
    argv = ["x", "--raw", str(raw), "--language", "es", "--tokenizer", str(tokenizer)]
    argv += ["--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    import_mls.main()
    selection = json.loads((out / "selection.json").read_text())
    assert selection["clips"] == {"train": 1, "dev": 1, "test": 1}
    assert selection["dropped"]["train"] == {"duration": 1, "unspellable_text": 1}
    ((path, text),) = load_manifest(out / "train.tsv")
    assert text == "el niño corrió" and Path(path).exists()
    assert len(load_metadata(out / "metadata.jsonl")) == 3
    assert len(load_metadata(out / "metadata_test.jsonl")) == 2
    # The test set is frozen.
    (raw / "test/transcripts.txt").write_text("13_23_000001\totra cosa\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        import_mls.main()


def test_mls_parquet_release_is_written_as_flac(tmp_path, monkeypatch):
    import io

    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from linguaforge.speech.dataset import load_manifest
    from linguaforge.speech.tokenizer import CharTokenizer
    from scripts.speech import import_mls

    def audio_bytes(seconds):
        buffer = io.BytesIO()
        sf.write(buffer, np.zeros(int(16000 * seconds), dtype="float32"), 16000, format="FLAC")
        return buffer.getvalue()

    raw = tmp_path / "spanish"
    raw.mkdir()
    for split, rows in {
        "train": [("10_20_000001", "el niño corrió", 3.0), ("10_20_000002", "corto", 0.3)],
        "dev": [("12_22_000001", "la señora habló", 2.0)],
        "test": [("13_23_000001", "qué pasó aquí", 2.0)],
    }.items():
        table = pa.Table.from_pylist(
            [
                {
                    "id": clip,
                    "speaker_id": clip.split("_")[0],
                    "transcript": text,
                    "audio_duration": seconds,
                    "audio": {"bytes": audio_bytes(seconds), "path": clip + ".opus"},
                }
                for clip, text, seconds in rows
            ]
        )
        pq.write_table(table, raw / f"{split}-00000-of-00001.parquet")
    tokenizer = tmp_path / "tok.json"
    CharTokenizer("spanish").save(tokenizer)
    out = tmp_path / "mls_es"
    argv = ["x", "--raw", str(raw), "--language", "es", "--tokenizer", str(tokenizer)]
    argv += ["--output", str(out), "--workers", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    import_mls.main()
    selection = json.loads((out / "selection.json").read_text())
    assert selection["clips"] == {"train": 1, "dev": 1, "test": 1}
    assert selection["dropped"]["train"] == {"duration": 1}
    ((path, text),) = load_manifest(out / "train.tsv")
    assert text == "el niño corrió"
    audio, rate = sf.read(path)
    assert rate == 16000 and len(audio) == 48000
