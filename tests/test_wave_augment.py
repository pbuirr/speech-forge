import json
import sys

import numpy as np
import pytest
import soundfile as sf
import torch

from linguaforge.speech.wave_augment import (
    WaveAugment,
    apply_reverb,
    mix_at_snr,
    phone_band,
    read_file_list,
)

RATE = 16_000


def tone(freq, seconds=1.0, amplitude=0.3):
    t = np.arange(int(RATE * seconds)) / RATE
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_noise_is_mixed_at_the_requested_snr():
    speech = tone(440)
    noise = np.random.default_rng(0).normal(0, 1, RATE // 3).astype(np.float32)  # shorter: tiled
    mixed = mix_at_snr(speech, noise, 10.0)
    added = mixed - speech
    snr = 10 * np.log10(np.mean(speech**2) / np.mean(added**2))
    assert len(mixed) == len(speech) and abs(snr - 10.0) < 0.01


def test_reverb_keeps_length_and_timing():
    speech = np.zeros(RATE, dtype=np.float32)
    speech[1000] = 1.0
    rir = np.zeros(4000, dtype=np.float32)
    rir[200] = 1.0  # direct path after a delay
    rir[1200] = 0.5  # one echo 1000 samples later
    wet = apply_reverb(speech, rir)
    assert len(wet) == RATE
    assert int(np.argmax(np.abs(wet))) == 1000  # aligned on the direct path
    assert wet[2000] > 0.3  # the echo is there


def test_phone_band_removes_high_and_low_frequencies():
    def level(signal, freq):
        spectrum = np.abs(np.fft.rfft(signal))
        return spectrum[int(freq * len(signal) / RATE)]

    for freq, kept in ((1000, True), (6000, False), (100, False)):
        out = phone_band(tone(freq))
        assert len(out) == RATE
        assert (level(out, freq) > 0.3 * level(tone(freq), freq)) == kept


def test_augmentation_repeats_for_the_same_generator(tmp_path):
    noise = tmp_path / "n.wav"
    rir = tmp_path / "r.wav"
    sf.write(noise, np.random.default_rng(1).normal(0, 0.1, RATE * 2).astype("float32"), RATE)
    impulse = np.zeros(800, dtype="float32")
    impulse[0], impulse[400] = 1.0, 0.3
    sf.write(rir, impulse, RATE)
    augment = WaveAugment([str(noise)], [str(rir)], 1.0, 1.0, 1.0)
    speech = tone(500)
    a = augment(speech, np.random.default_rng(5))
    b = augment(speech, np.random.default_rng(5))
    c = augment(speech, np.random.default_rng(6))
    assert np.array_equal(a, b) and not np.array_equal(a, c) and len(a) == len(speech)
    assert augment(speech, np.random.default_rng(5)) is not speech
    assert WaveAugment().active is False
    with pytest.raises(ValueError, match="noise files"):
        WaveAugment(noise_prob=0.5)
    with pytest.raises(ValueError, match="0..1"):
        WaveAugment(phone_prob=2)


def test_file_lists_resolve_against_their_folder(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "list.txt").write_text("sub/a.wav\n\nsub/b.wav\n")
    assert read_file_list(tmp_path / "list.txt") == [
        str((tmp_path / "sub/a.wav").resolve()),
        str((tmp_path / "sub/b.wav").resolve()),
    ]


def test_download_lists_cover_rirs_and_noises(tmp_path):
    from scripts.speech.download_rirs_noises import write_lists

    root = tmp_path / "RIRS_NOISES"
    for name in ("simulated_rirs/smallroom/Room001/a.wav", "pointsource_noises/n1.wav"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(b"")
    assert write_lists(root, tmp_path) == {"rirs": 1, "noises": 1}
    assert (
        tmp_path / "rirs.txt"
    ).read_text() == "RIRS_NOISES/simulated_rirs/smallroom/Room001/a.wav\n"


def test_trainer_records_augmentation_and_refuses_a_feature_cache(tmp_path, monkeypatch):
    from scripts.speech import train_real_speech as driver

    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(0)
    for name, speaker in [("train", "101"), ("dev", "202"), ("test", "303")]:
        audio = data / (speaker + "-1-1.wav")
        sf.write(audio, rng.normal(0, 0.1, RATE).astype("float32"), RATE)
        (data / (name + ".tsv")).write_text(f"{audio}\thello\n", encoding="utf-8")
    noise = tmp_path / "noise.wav"
    sf.write(noise, rng.normal(0, 0.1, RATE).astype("float32"), RATE)
    (tmp_path / "noises.txt").write_text("noise.wav\n")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    base = ["train", "--data", str(data), "--epochs", "1", "--device", "cpu"]
    base += [
        "--noise-list",
        str(tmp_path / "noises.txt"),
        "--noise-prob",
        "1",
        "--phone-prob",
        "0.5",
    ]
    monkeypatch.setattr(sys, "argv", base + ["--output", str(tmp_path / "x")])
    with pytest.raises(ValueError, match="no-train-feature-cache"):
        driver.main()
    run = tmp_path / "run"
    extra = ["--output", str(run), "--no-train-feature-cache", "--samples-per-epoch", "2"]
    monkeypatch.setattr(sys, "argv", base + extra)
    driver.main()
    config = torch.load(run / "best.pt", weights_only=True)["config"]
    assert config["wave_augment"]["noise_prob"] == 1 and config["wave_augment"]["noise_files"] == 1
    assert json.loads((run / "evaluation.json").read_text())["wave_augment"]["phone_prob"] == 0.5
