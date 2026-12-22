import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from linguaforge.speech.corpus import load_metadata

ROOT = Path(__file__).resolve().parents[1]
RATE = 16_000


def build(tmp_path, monkeypatch, seed="2027"):
    from scripts.speech import prepare_noisy_english

    argv = ["prepare", "--promotion", str(tmp_path / "promo"), "--output", str(tmp_path / "noisy")]
    argv += ["--augment-root", str(tmp_path / "RIRS_NOISES"), "--seed", seed]
    monkeypatch.setattr(sys, "argv", argv)
    prepare_noisy_english.main()


def test_noisy_set_is_fixed_uses_held_out_audio_and_passes_the_evaluator_checks(
    tmp_path, monkeypatch
):
    rng = np.random.default_rng(0)
    promo = tmp_path / "promo"
    (promo / "audio").mkdir(parents=True)
    real = tmp_path / "RIRS_NOISES/real_rirs_isotropic_noises"
    real.mkdir(parents=True)
    sf.write(real / "room_noise_1.wav", rng.normal(0, 0.1, (RATE, 2)).astype("float32"), RATE)
    rir = np.zeros((4000, 2), dtype="float32")
    rir[100], rir[900] = 1.0, 0.4
    sf.write(real / "room_rir_1.wav", rir, RATE)
    meta = []
    for name in ("clean", "other"):
        rows = []
        for i in range(4):
            stem = f"{name}{i}"
            t = np.arange(RATE) / RATE
            sf.write(
                promo / f"audio/{stem}.wav",
                (0.3 * np.sin(2 * np.pi * 300 * t)).astype("float32"),
                RATE,
            )
            rows.append(f"audio/{stem}.wav\thello there")
            meta.append(
                {
                    "file": f"audio/{stem}.wav",
                    "text": "hello there",
                    "speaker": "s:" + stem,
                    "language": "en",
                    "corpus": "C",
                    "license": "CC BY 4.0",
                    "source": "https://example.org",
                    "prompt_id": "p:" + stem,
                }
            )
        (promo / f"{name}.tsv").write_text("\n".join(rows) + "\n")
    (promo / "metadata.jsonl").write_text("".join(json.dumps(m) + "\n" for m in meta))

    build(tmp_path, monkeypatch)
    noisy = tmp_path / "noisy"
    selection = json.loads((noisy / "selection.json").read_text())
    assert selection["conditions"] == {"noise": 2, "reverb": 2, "phone": 2, "reverb+noise": 2}
    from linguaforge.speech.overlap import manifest_content_fingerprint

    assert selection["sets"]["clean"] == {
        "examples": 4,
        "content_sha256": manifest_content_fingerprint(noisy / "clean.tsv"),
    }
    records = load_metadata(noisy / "metadata.jsonl")
    assert len(records) == 8
    lines = [json.loads(x) for x in (noisy / "metadata.jsonl").read_text().splitlines()]
    assert {x.get("noise") for x in lines} - {None} == {"room_noise_1.wav"}
    assert {x.get("rir") for x in lines} - {None} == {"room_rir_1.wav"}
    assert all(x["prompt_id"].endswith(":noisy") for x in lines)
    for row in (noisy / "clean.tsv").read_text().splitlines():
        audio, rate = sf.read(noisy / row.split("\t")[0])
        assert rate == RATE and len(audio) == RATE

    build(tmp_path, monkeypatch)  # the same seed rebuilds the same audio
    with pytest.raises(SystemExit, match="frozen"):
        build(tmp_path, monkeypatch, seed="1")
    assert json.loads((noisy / "selection.json").read_text()) == selection
