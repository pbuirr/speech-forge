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
