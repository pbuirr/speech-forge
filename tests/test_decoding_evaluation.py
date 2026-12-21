import json
import sys

import numpy as np
import pytest
import soundfile as sf
import torch


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    from scripts.speech import train_real_speech as driver

    root = tmp_path_factory.mktemp("decoding")
    data = root / "data"
    data.mkdir()
    noise = np.random.default_rng(0)
    for name, speaker, seconds in [
        ("train", "101", 1),
        ("dev", "202", 1),
        ("test", "303", 1),
        ("long", "404", 35),
    ]:
        audio = data / (speaker + "-1-1.wav")
        sf.write(audio, noise.normal(0, 0.1, 16000 * seconds).astype("float32"), 16000)
        (data / (name + ".tsv")).write_text(f"{audio}\thello\n", encoding="utf-8")
    run = root / "run"
    argv = ["train", "--data", str(data), "--output", str(run), "--epochs", "1", "--device", "cpu"]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.cuda, "is_available", lambda: False)
        patch.setattr(sys, "argv", argv)
        driver.main()
    return data, run


def test_decoding_scores_clips_longer_than_thirty_seconds_when_asked(
    trained, tmp_path, monkeypatch
):
    from scripts.speech import evaluate_speech_decoding as evaluate

    data, run = trained
    base = ["evaluate", "--directory", str(run), "--manifest", str(data / "long.tsv")]
    base += ["--mode", "greedy", "--split", "long"]
    monkeypatch.setattr(sys, "argv", base + ["--output", str(tmp_path / "a.json")])
    with pytest.raises(ValueError, match="max_frames"):
        evaluate.main()
    monkeypatch.setattr(
        sys, "argv", base + ["--output", str(tmp_path / "b.json"), "--max-seconds", "40"]
    )
    evaluate.main()
    report = json.loads((tmp_path / "b.json").read_text())
    assert report["examples"] == 1 and report["max_seconds"] == 40


def test_modes_name_a_word_model_built_from_books(trained, tmp_path, monkeypatch):
    from linguaforge.core.compact_lm import CompactNgramLM
    from scripts.speech import evaluate_speech_decoding as evaluate

    data, run = trained
    books = tmp_path / "books.npz"
    CompactNgramLM.from_sentences([["hello"], ["hello", "there"]]).save(books)
    base = ["evaluate", "--directory", str(run), "--manifest", str(data / "test.tsv")]
    base += ["--mode", "word", "--word-weights", "0.5", "--word-bonuses", "1"]
    base += ["--word-oov-penalties", "3", "--split", "books"]
    monkeypatch.setattr(
        sys, "argv", base + ["--word-lm", str(books), "--output", str(tmp_path / "a.json")]
    )
    evaluate.main()
    modes = set(json.loads((tmp_path / "a.json").read_text())["metrics"])
    assert {"word_w0.5_b1_books", "word_w0.5_b1_la_o3_books"} <= modes
    assert "word_w0.5_b1" not in modes
