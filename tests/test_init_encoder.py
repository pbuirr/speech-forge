import json
import sys

import numpy as np
import pytest
import soundfile as sf
import torch


def make_data(folder, text, speakers=("101", "202", "303")):
    folder.mkdir(parents=True)
    noise = np.random.default_rng(0)
    for name, speaker in zip(("train", "dev", "test"), speakers):
        audio = folder / f"{speaker}-1-1.wav"
        sf.write(audio, noise.normal(0, 0.1, 16000).astype("float32"), 16000)
        (folder / f"{name}.tsv").write_text(f"{audio}\t{text}\n", encoding="utf-8")


def run(argv, monkeypatch):
    from scripts.speech import train_real_speech as driver

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sys, "argv", ["train", *argv, "--epochs", "1", "--device", "cpu"])
    driver.main()


def test_spanish_model_starts_from_the_english_acoustic_layers(tmp_path, monkeypatch):
    from linguaforge.speech.tokenizer import CharTokenizer

    make_data(tmp_path / "en", "hello")
    make_data(tmp_path / "es", "año pasó", speakers=("404", "505", "606"))
    run(["--data", str(tmp_path / "en"), "--output", str(tmp_path / "run_en")], monkeypatch)
    english = tmp_path / "run_en" / "best.pt"
    argv = ["--data", str(tmp_path / "es"), "--output", str(tmp_path / "run_es")]
    run(argv + ["--language", "es", "--init-encoder", str(english)], monkeypatch)

    es = torch.load(tmp_path / "run_es" / "best.pt", map_location="cpu", weights_only=True)
    assert es["config"]["asr_language"] == "es"
    tokenizer = CharTokenizer.load(tmp_path / "run_es" / "tokenizer.json")
    assert tokenizer.normalization == "spanish" and "ñ" in tokenizer._char_to_id
    logged = [
        json.loads(p.read_text())
        for p in (tmp_path / "run_es").glob("*.json")
        if "init_encoder" in p.read_text()
    ]
    assert logged and logged[0]["init_encoder"]["copied_tensors"] > 0
    fresh = logged[0]["init_encoder"]["fresh_tensors"]
    assert fresh and all(es["model"][k].shape[0] == tokenizer.vocab_size for k in fresh)


def test_init_encoder_rejects_a_different_architecture(tmp_path, monkeypatch):
    make_data(tmp_path / "en", "hello")
    run(["--data", str(tmp_path / "en"), "--output", str(tmp_path / "run_en")], monkeypatch)
    english = tmp_path / "run_en" / "best.pt"
    make_data(tmp_path / "es", "hola", speakers=("404", "505", "606"))
    argv = ["--data", str(tmp_path / "es"), "--output", str(tmp_path / "run_es")]
    argv += ["--language", "es", "--init-encoder", str(english), "--time-reduction", "4"]
    with pytest.raises(ValueError, match="same architecture"):
        run(argv, monkeypatch)
