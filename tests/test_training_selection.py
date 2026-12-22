import json

import numpy as np
import soundfile as sf

from scripts.speech.train_real_speech import clip_durations, ctc_fits


def test_fast_speech_is_dropped_only_when_the_encoder_cannot_align_it():
    # 1 s gives 100 frames: 50 outputs at twofold reduction, 25 at fourfold.
    text = "a" * 10 + " " + "b" * 2  # 13 characters + 10 repeats = 23 outputs needed
    assert ctc_fits(text, 1.0, 2)
    assert ctc_fits(text, 1.0, 4)
    assert not ctc_fits(text, 1.0, 4, fastest_speed=1.1)  # 22 outputs
    assert not ctc_fits("abcdefghijklmnopqrstuvwxyz", 1.0, 4)


def test_durations_are_remembered_until_the_file_changes(tmp_path, monkeypatch):
    clip = tmp_path / "a.wav"
    sf.write(clip, np.zeros(8000, dtype="float32"), 16000)
    cache = tmp_path / "clip_durations.json"
    assert clip_durations([clip], cache) == {str(clip): 0.5}
    stored = json.loads(cache.read_text())
    stored[str(clip)][2] = 9.0  # a remembered value is used without reopening the file
    cache.write_text(json.dumps(stored))
    assert clip_durations([clip], cache)[str(clip)] == 9.0
    sf.write(clip, np.zeros(16000, dtype="float32"), 16000)
    assert clip_durations([clip], cache)[str(clip)] == 1.0


def test_training_opens_each_clip_once_for_its_duration(tmp_path, monkeypatch):
    """Bucketing reuses the remembered durations instead of reopening every clip."""
    import sys

    import soundfile
    import torch

    from scripts.speech import train_real_speech as driver

    data = tmp_path / "data"
    data.mkdir()
    for name, speaker in [("train", "101"), ("dev", "202"), ("test", "303")]:
        audio = data / (speaker + "-1-1.wav")
        sf.write(audio, np.random.default_rng(0).normal(0, 0.1, 16000).astype("float32"), 16000)
        (data / (name + ".tsv")).write_text(f"{audio}\thello\n", encoding="utf-8")
    calls = []
    real_info = soundfile.info

    def counting_info(path, *args, **kwargs):
        import inspect

        if inspect.stack()[1].filename.endswith("train_real_speech.py"):
            calls.append(path)
        return real_info(path, *args, **kwargs)

    monkeypatch.setattr(soundfile, "info", counting_info)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    argv = ["train", "--data", str(data), "--output", str(tmp_path / "run"), "--epochs", "1"]
    argv += ["--device", "cpu", "--bucket-batches", "--samples-per-epoch", "2"]
    monkeypatch.setattr(sys, "argv", argv)
    driver.main()
    assert len(calls) == 3  # one per clip, on the first run only
