import base64
import io
import json
import sys
import wave

import numpy as np
import pytest

from linguaforge.speech.corpus import load_metadata
from linguaforge.speech.corrections import count, save_correction


def wav_bytes(value=16384):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(np.full(1600, value, dtype="<i2").tobytes())
    return buffer.getvalue()


def test_correction_is_stored_as_loadable_corpus_metadata(tmp_path):
    record = save_correction(tmp_path, wav_bytes(), "  hello\tthere ", "helo ther", "en", "abc")
    assert record["text"] == "hello there" and record["model_transcript"] == "helo ther"
    assert (tmp_path / record["file"]).read_bytes() == wav_bytes()
    loaded = load_metadata(tmp_path / "metadata.jsonl")
    assert list(loaded) == [str((tmp_path / record["file"]).resolve())]
    assert count(tmp_path) == 1


def test_correction_rejects_empty_text_and_duplicates(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        save_correction(tmp_path, wav_bytes(), "   ", "x", "en")
    save_correction(tmp_path, wav_bytes(), "hi", "x", "en")
    with pytest.raises(ValueError, match="already"):
        save_correction(tmp_path, wav_bytes(), "hi", "x", "en")
    assert count(tmp_path) == 1


def test_correction_endpoint_saves_locally(tmp_path, monkeypatch):
    from webapp import server
    from test_morphology_integration import http_json

    monkeypatch.setattr(server, "CORRECTIONS_DIR", tmp_path)
    payload = {
        "audio_base64": base64.b64encode(wav_bytes()).decode(),
        "model_transcript": "helo",
        "corrected": "hello",
    }
    result = http_json("/api/speech_correction", payload)
    assert result["saved"] and result["total"] == 1
    http_json("/api/speech_correction", payload, expected_status=400)
    http_json("/api/speech_correction", {**payload, "audio_base64": "!!"}, expected_status=400)
    bad = base64.b64encode(b"not a wav").decode()
    http_json("/api/speech_correction", {**payload, "audio_base64": bad}, expected_status=400)
    assert count(tmp_path) == 1


def test_corrections_join_train_only(tmp_path, monkeypatch):
    from scripts.speech import add_speech_corrections as script

    data = tmp_path / "data"
    data.mkdir()
    records = []
    for split, name, speaker in [("train", "t", "s1"), ("dev", "d", "s2"), ("test", "e", "s3")]:
        audio = data / f"{name}.wav"
        audio.write_bytes(b"")
        (data / f"{split}.tsv").write_text(f"{name}.wav\t{name}\n", encoding="utf-8")
        records.append(
            {
                "file": f"{name}.wav",
                "text": name,
                "speaker": speaker,
                "corpus": "c",
                "language": "en",
                "license": "CC0",
                "source": "local",
                "prompt_id": name,
            }
        )
    (data / "metadata.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )
    corrections = tmp_path / "corrections"
    saved = save_correction(corrections, wav_bytes(), "Fixed, text!", "fixd", "en")
    save_correction(corrections, wav_bytes(1000), "room 3", "room", "en")  # skipped: digit
    output = tmp_path / "out"
    argv = ["x", "--data", str(data), "--metadata", str(data / "metadata.jsonl")]
    argv += ["--corrections", str(corrections), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", argv)
    script.main()
    train = (output / "train.tsv").read_text(encoding="utf-8").splitlines()
    assert len(train) == 2 and train[1].endswith("\tfixed text")
    assert (output / "dev.tsv").read_text().count("\n") == 1
    merged = load_metadata(output / "metadata.jsonl")
    assert str((corrections / saved["file"]).resolve()) in merged
    with pytest.raises(SystemExit):
        script.main()  # refuses to overwrite an existing training set


def tone_wav(step):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        samples = (np.sin(np.arange(1600) / step) * 9000).astype("<i2")
        audio.writeframes(samples.tobytes())
    return buffer.getvalue()


def test_corrections_matching_evaluation_audio_or_text_are_dropped(tmp_path, monkeypatch, capsys):
    from scripts.speech import add_speech_corrections as script

    data = tmp_path / "data"
    data.mkdir()
    records = []
    for split, name, speaker in [("train", "t", "s1"), ("dev", "d", "s2"), ("test", "e", "s3")]:
        (data / f"{name}.wav").write_bytes(wav_bytes(100 + len(name)))
        (data / f"{split}.tsv").write_text(f"{name}.wav\t{name}\n", encoding="utf-8")
        records.append(
            {"file": f"{name}.wav", "text": name, "speaker": speaker, "corpus": "c"}
            | {"language": "en", "license": "CC0", "source": "local", "prompt_id": name}
        )
    (data / "metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    evaluation = tmp_path / "eval"
    evaluation.mkdir()
    (evaluation / "clip.wav").write_bytes(tone_wav(3))
    (evaluation / "test.tsv").write_text("clip.wav\tthe test sentence\n", encoding="utf-8")
    corrections = tmp_path / "corrections"
    saved = save_correction(corrections, tone_wav(3), "something new", "x", "en")
    assert saved["pcm_sha256"]
    save_correction(corrections, tone_wav(5), "The test sentence.", "x", "en")
    save_correction(corrections, tone_wav(7), "a fresh line", "x", "en")
    output = tmp_path / "out"
    argv = ["x", "--data", str(data), "--metadata", str(data / "metadata.jsonl")]
    argv += ["--corrections", str(corrections), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", argv + ["--evaluation-manifest", str(evaluation / "test.tsv")])
    script.main()
    out = capsys.readouterr().out
    assert "audio matches an evaluation clip" in out and "transcript matches" in out
    train = (output / "train.tsv").read_text(encoding="utf-8").splitlines()
    assert [line.split("\t")[1] for line in train] == ["t", "a fresh line"]
    summary = json.loads((output / "selection.json").read_text())
    assert summary["corrections_dropped_evaluation_overlap"] == 2


def test_correction_keeps_spoken_words_for_training(tmp_path, monkeypatch):
    from webapp import server
    from test_morphology_integration import http_json

    monkeypatch.setattr(server, "CORRECTIONS_DIR", tmp_path)
    audio = base64.b64encode(wav_bytes()).decode()
    raw = "see you at three thirty"
    shown = "See you at 3:30."
    # Unchanged display text: the model's own words are what gets saved.
    http_json(
        "/api/speech_correction",
        {"audio_base64": audio, "model_transcript": raw, "displayed": shown, "corrected": shown},
    )
    # Edited text: digits are read back out as words.
    audio2 = base64.b64encode(wav_bytes(1000)).decode()
    http_json(
        "/api/speech_correction",
        {
            "audio_base64": audio2,
            "model_transcript": raw,
            "displayed": shown,
            "corrected": "See you at 4:30.",
        },
    )
    texts = [json.loads(line)["text"] for line in (tmp_path / "metadata.jsonl").open()]
    assert texts[0] == raw
    assert "four thirty" in texts[1].lower() and "4" not in texts[1]


def test_format_transcript_without_model_still_writes_digits(monkeypatch, tmp_path):
    from webapp import server

    monkeypatch.setattr(server, "PROJECT_ROOT", tmp_path)
    text, model = server.format_transcript("it costs twenty five dollars", "en")
    assert model is None and "25" in text
