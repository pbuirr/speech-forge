import json
import sys

import numpy as np
import pytest
import soundfile as sf
import torch


def test_decoding_scores_clips_longer_than_thirty_seconds_when_asked(tmp_path, monkeypatch):
    from scripts.speech import evaluate_speech_decoding as evaluate
    from scripts.speech import train_real_speech as driver

    data = tmp_path / "data"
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
    run = tmp_path / "run"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    argv = ["train", "--data", str(data), "--output", str(run), "--epochs", "1", "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", argv)
    driver.main()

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
