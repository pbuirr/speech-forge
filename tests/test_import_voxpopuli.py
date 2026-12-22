import io
import json
import sys

import numpy as np
import pytest
import soundfile as sf

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

RATE = 16_000


def wav(seconds):
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(int(RATE * seconds), dtype="float32"), RATE, format="WAV")
    return buffer.getvalue()


def parquet(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(
        [
            {
                "audio_id": audio_id,
                "audio": {"bytes": wav(seconds), "path": audio_id + ".wav"},
                "normalized_text": text,
                "speaker_id": speaker,
                "accent": accent,
            }
            for audio_id, seconds, text, speaker, accent in rows
        ]
    )
    pq.write_table(table, path)


def test_import_keeps_test_speakers_out_of_training_and_samples_accents(tmp_path, monkeypatch):
    from linguaforge.speech.corpus import load_metadata
    from linguaforge.speech.tokenizer import CharTokenizer
    from scripts.speech import import_voxpopuli

    raw = tmp_path / "raw"
    parquet(
        raw / "en/train-00000-of-00001.parquet",
        [
            ("t1-10:00:01_0", 2, "the house", "A", None),
            ("t2", 2, "a vote", "B", None),
            ("t3", 2, "held out speaker", "T", None),
            ("t4", 2, "about 25 percent", "A", None),  # digits: can't be spelled
            ("t5", 0.5, "too short", "B", None),
            ("t6", 2, "no speaker", None, None),
        ],
    )
    parquet(raw / "en/test-00000-of-00001.parquet", [("e1", 3, "test speech", "T", None)])
    parquet(
        raw / "en_accented/test-00000-of-00001.parquet",
        [(f"x{i}", 2, "accented speech", "X", "en_pl") for i in range(3)]
        + [(f"y{i}", 2, "more speech", "Y", "en_ro") for i in range(3)],
    )
    tokenizer = tmp_path / "tokenizer.json"
    CharTokenizer().save(tokenizer)

    previous = tmp_path / "previous"
    previous.mkdir()
    meta = []
    for name in ("train", "dev", "test"):
        clip = previous / f"{name}.flac"
        sf.write(clip, np.zeros(RATE, dtype="float32"), RATE)
        (previous / f"{name}.tsv").write_text(f"{clip}\thello\n")
        meta.append(
            {
                "file": str(clip),
                "text": "hello",
                "speaker": "ls:" + name,
                "language": "en",
                "corpus": "LS",
                "license": "CC BY 4.0",
                "source": "x",
                "prompt_id": "p" + name,
            }
        )
    (previous / "metadata.jsonl").write_text("".join(json.dumps(m) + "\n" for m in meta))

    out = tmp_path / "vp"
    combined = tmp_path / "combined"
    argv = ["import", "--raw", str(raw), "--output", str(out), "--tokenizer", str(tokenizer)]
    argv += ["--workers", "1", "--per-accent", "2", "--test-sample", "1"]
    argv += ["--combine-with", str(previous), "--combined-output", str(combined)]
    monkeypatch.setattr(sys, "argv", argv)
    import_voxpopuli.main()

    selection = json.loads((out / "selection.json").read_text())
    assert selection["clips"] == {"train": 2, "test": 1, "accented": 6}
    assert selection["dropped"]["train"] == {
        "speaker_in_test_sets": 1,
        "unspellable_text": 1,
        "duration": 1,
        "unknown_speaker": 1,
    }
    assert selection["report_samples"]["accented"]["per_accent"] == {"en_pl": 2, "en_ro": 2}
    train = (out / "train.tsv").read_text().splitlines()
    assert train[0] == "audio/train/t1-10-00-01_0.flac\tthe house"
    audio, rate = sf.read(out / "audio/train/t1-10-00-01_0.flac")
    assert rate == RATE and len(audio) == 2 * RATE
    assert len(load_metadata(out / "metadata.jsonl")) == 9  # passes the evaluator's checks
    assert len(load_metadata(out / "metadata_test.jsonl")) == 7

    assert [
        len(x.splitlines())
        for x in ((combined / n).read_text() for n in ("train.tsv", "dev.tsv", "test.tsv"))
    ] == [3, 1, 1]
    records = load_metadata(combined / "metadata.jsonl")
    assert {r["corpus"] for r in records.values()} == {"LS", "VoxPopuli-en-train"}


def test_spanish_import_spells_numbers_keeps_dev_and_holds_out_other_test_speakers(
    tmp_path, monkeypatch
):
    from linguaforge.speech.corpus import load_metadata
    from linguaforge.speech.tokenizer import CharTokenizer
    from scripts.speech import import_voxpopuli

    raw = tmp_path / "raw"
    parquet(
        raw / "es/train-00000-of-00001.parquet",
        [
            ("s1", 2, "¿Qué pasó con 3 votos?", "A", None),
            ("s2", 2, "hay 21 casas", "A", None),  # gender of 21 unclear: dropped
            ("s3", 2, "el señor habló", "E", None),  # in the English test: held out
            ("s4", 2, "la sesión", "D", None),  # in the Spanish dev split: held out
        ],
    )
    parquet(raw / "es/test-00000-of-00001.parquet", [("e1", 2, "la votación", "T", None)])
    parquet(raw / "es/validation-00000-of-00001.parquet", [("d1", 2, "el debate", "D", None)])
    english = tmp_path / "en_metadata_test.jsonl"
    english.write_text(
        json.dumps(
            {
                "file": "audio/test/x.flac",
                "text": "x",
                "speaker": "voxpopuli:E",
                "corpus": "VoxPopuli-en-test",
                "language": "en",
                "license": "CC0 1.0",
                "source": "s",
                "prompt_id": "p",
            }
        )
        + "\n"
    )
    tokenizer = tmp_path / "tokenizer.json"
    CharTokenizer("spanish").save(tokenizer)
    out = tmp_path / "vp_es"
    argv = ["import", "--language", "es", "--raw", str(raw), "--output", str(out)]
    argv += ["--tokenizer", str(tokenizer), "--workers", "1", "--hold-out-speakers", str(english)]
    monkeypatch.setattr(sys, "argv", argv)
    import_voxpopuli.main()

    selection = json.loads((out / "selection.json").read_text())
    assert selection["language"] == "es"
    assert selection["clips"] == {"train": 1, "test": 1, "dev": 1}
    assert selection["dropped"]["train"] == {"numbers_unclear": 1, "speaker_in_test_sets": 2}
    assert (out / "train.tsv").read_text() == "audio/train/s1.flac\tqué pasó con tres votos\n"
    assert (out / "dev.tsv").read_text().startswith("audio/dev/d1.flac\tel debate")
    assert not (out / "accented.tsv").exists()
    records = load_metadata(out / "metadata.jsonl").values()
    assert {r["corpus"] for r in records} == {
        "VoxPopuli-es-train",
        "VoxPopuli-es-test",
        "VoxPopuli-es-dev",
    }
    # An English tokenizer can't import Spanish.
    CharTokenizer().save(tokenizer)
    with pytest.raises(SystemExit):
        import_voxpopuli.main()
