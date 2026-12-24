import io
import json
import sys
import zipfile

import numpy as np
import soundfile as sf

from scripts.speech import prepare_extra_tests as extra


def wav(seconds, rate=48000, value=0.1):
    buffer = io.BytesIO()
    sf.write(buffer, np.full(int(seconds * rate), value, dtype="float32"), rate, format="WAV")
    return buffer.getvalue()


def run(monkeypatch, tmp_path, *args):
    monkeypatch.setattr(extra, "RAW", tmp_path / "raw")
    monkeypatch.setattr(sys, "argv", ["prepare_extra_tests.py", *args])
    extra.main()


def test_latam_set_is_frozen_spoken_and_keeps_written_text(tmp_path, monkeypatch):
    folder = tmp_path / "raw/latam/es_cl"
    folder.mkdir(parents=True)
    lines, z = [], zipfile.ZipFile(folder / "es_cl_female.zip", "w")
    texts = {
        "clf_001_01": "Hola, ¿cómo estás?",
        "clf_001_02": "Tengo 21 años.",  # reading depends on the noun: dropped
        "clf_002_01": "Nos vemos en Santiago.",
        "clf_002_02": "Muy bien.",
        "clf_003_01": "Corto.",
    }
    for clip, text in texts.items():
        lines.append(f"{clip}\t{text}")
        z.writestr(
            f"{clip}.wav", wav(0.5 if clip == "clf_003_01" else 2.0, value=0.1 + len(clip) / 100)
        )
    z.close()
    (folder / "line_index_female.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    run(monkeypatch, tmp_path, "--corpus", "latam", "--output", str(out), "--per-speaker", "1")
    rows = [line.split("\t") for line in (out / "test.tsv").read_text().splitlines()]
    raw = dict(line.split("\t") for line in (out / "raw/test.tsv").read_text().splitlines())
    texts_out = {t for _, t in rows}
    assert (
        "tengo veintiún años" not in texts_out and len(rows) == 2
    )  # one per speaker, short clip out
    assert all(t == t.lower() and "?" not in t for t in texts_out)
    assert {raw[r] for r, _ in rows} <= set(texts.values())
    info = sf.info(str(out / rows[0][0]))
    assert info.samplerate == 16000
    selection = json.loads((out / "selection.json").read_text())
    assert selection["sets"]["test"]["excluded"]["numbers_unclear"] == 1
    meta = [json.loads(line) for line in (out / "metadata.jsonl").read_text().splitlines()]
    assert {m["country"] for m in meta} == {"Chile"} and all(m["language"] == "es" for m in meta)
    # The same run again keeps the same set; a changed source stops.
    run(monkeypatch, tmp_path, "--corpus", "latam", "--output", str(out), "--per-speaker", "1")
    (folder / "line_index_female.tsv").write_text(
        "\n".join(lines).replace("Muy bien.", "Muy mal.").replace("Hola", "Adiós") + "\n"
    )
    try:
        run(monkeypatch, tmp_path, "--corpus", "latam", "--output", str(out), "--per-speaker", "1")
    except SystemExit as stop:
        assert "frozen" in str(stop)
    else:
        raise AssertionError("a changed set must stop")


def test_english_digits_are_read_out_and_marks_dropped(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    folder = tmp_path / "raw/edacc/data"
    folder.mkdir(parents=True)
    rows = [
        ("S1", "WE PAID FIFTY DOLLARS <LAUGH>"),
        ("S2", "IGNORE_TIME_SEGMENT_IN_SCORING"),
        ("S3", "<OVERLAP> YES"),
        ("S4", "IT WAS GOOD"),
    ]
    table = pa.table(
        {
            "speaker": [s for s, _ in rows],
            "text": [t for _, t in rows],
            "accent": ["Kenyan English"] * 4,
            "l1": ["Swahili"] * 4,
            "gender": ["female"] * 4,
            "audio": [{"bytes": wav(2.0, 16000), "path": "x.wav"} for _ in rows],
        }
    )
    pq.write_table(table, folder / "test-00000-of-00001.parquet")
    out = tmp_path / "out"
    run(monkeypatch, tmp_path, "--corpus", "edacc", "--output", str(out))
    texts = sorted(
        t for _, t in (l.split("\t") for l in (out / "test.tsv").read_text().splitlines())
    )
    assert texts == ["it was good", "we paid fifty dollars"]
