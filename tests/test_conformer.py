import pytest
import torch

from linguaforge.speech.model_conformer import ConformerCTC
from linguaforge.speech.models import ARCHITECTURES, build_model, model_settings


def tiny(**kw):
    torch.manual_seed(0)
    return ConformerCTC(31, d_model=32, num_layers=2, num_heads=4, conv_kernel=5, **kw).eval()


def test_output_shape_and_lengths_match_fourfold_reduction():
    model = tiny()
    lengths = torch.tensor([401, 400, 9, 1])
    out = model(torch.randn(4, 80, 401), lengths)
    assert out.shape == (101, 4, 31)
    assert model.encoder_output_length(lengths).tolist() == [101, 100, 3, 1]
    assert torch.allclose(out.exp().sum(-1), torch.ones(101, 4), atol=1e-5)


def test_padding_does_not_change_an_utterance():
    model = tiny()
    clip = torch.randn(1, 80, 301)
    alone = model(clip, torch.tensor([301]))
    batch = torch.cat([torch.cat([clip, torch.randn(1, 80, 99)], 2), torch.randn(1, 80, 400)])
    padded = model(batch, torch.tensor([301, 400]))
    assert torch.allclose(alone[:, 0], padded[: alone.shape[0], 0], atol=1e-5)


def test_it_can_fit_a_ctc_target():
    torch.manual_seed(0)
    model = ConformerCTC(5, d_model=32, num_layers=1, num_heads=2, conv_kernel=3, dropout=0)
    mel, lengths = torch.randn(2, 80, 80), torch.tensor([80, 60])
    targets, target_lengths = torch.tensor([[1, 2, 3], [2, 4, 0]]), torch.tensor([3, 2])
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = torch.nn.CTCLoss(zero_infinity=True)
    losses = []
    for _ in range(60):
        log_probs = model(mel, lengths)
        loss = loss_fn(log_probs, targets, model.encoder_output_length(lengths), target_lengths)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.2 * losses[0]


def test_factory_builds_both_model_families_from_checkpoint_configs():
    legacy = {"cnn_channels": [2, 2, 2], "hidden_size": 4, "num_lstm_layers": 1}
    assert model_settings(legacy)["model_type"] == "cnn_bilstm"
    assert type(build_model(10, legacy)).__name__ == "CTCModel"
    small = {**ARCHITECTURES["conformer"], "d_model": 32, "num_layers": 1}
    model = build_model(10, small)
    assert isinstance(model, ConformerCTC) and len(model.blocks) == 1
    assert 24e6 < build_model(31, ARCHITECTURES["conformer"]).count_parameters() < 28e6
    with pytest.raises(ValueError):
        ConformerCTC(10, d_model=30, num_heads=4)


def test_installed_conformer_checkpoint_transcribes(tmp_path):
    import io
    import wave

    import numpy as np

    from linguaforge.speech.local_asr import LocalCTCRecognizer, read_pcm_wav
    from linguaforge.speech.tokenizer import CharTokenizer

    tokenizer = CharTokenizer()
    tokenizer.save(tmp_path / "tokenizer.json")
    config = {**ARCHITECTURES["conformer"], "d_model": 32, "num_layers": 1}
    model = build_model(tokenizer.vocab_size, config)
    with torch.no_grad():
        model.classifier.weight.zero_()
        model.classifier.bias.fill_(-20)
        model.classifier.bias[tokenizer.encode("a")[0]] = 20
    torch.save({"model": model.state_dict(), "config": config}, tmp_path / "model.pt")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(np.full(1600, 16384, dtype="<i2").tobytes())
    recognizer = LocalCTCRecognizer(tmp_path / "model.pt", tmp_path / "tokenizer.json", "en")
    assert recognizer.transcribe(read_pcm_wav(buffer.getvalue())) == "a"


def test_training_driver_trains_and_reloads_a_conformer(tmp_path, monkeypatch):
    import json
    import sys

    import numpy as np
    import soundfile as sf

    from scripts.speech import train_real_speech as driver

    data = tmp_path / "data"
    data.mkdir()
    for name, speaker in [("train", "101"), ("dev", "202"), ("test", "303")]:
        audio = data / (speaker + "-1-1.wav")
        sf.write(audio, np.random.default_rng(0).normal(0, 0.1, 16000).astype("float32"), 16000)
        (data / (name + ".tsv")).write_text(f"{audio}\thello\n", encoding="utf-8")
    output = tmp_path / "run"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    argv = ["train", "--data", str(data), "--output", str(output), "--epochs", "1"]
    argv += ["--architecture", "conformer-small", "--time-reduction", "4", "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", argv + ["--warmup-steps", "5"])
    driver.main()
    checkpoint = torch.load(output / "best.pt", weights_only=True)
    assert checkpoint["config"]["model_type"] == "conformer"
    assert checkpoint["config"]["warmup_steps"] == 5
    report = json.loads((output / "evaluation.json").read_text())
    assert report["architecture"] == "conformer-small" and report["parameters"] > 8e6
    # The stride must be fourfold for a Conformer.
    other = ["train", "--data", str(data), "--output", str(tmp_path / "x")]
    monkeypatch.setattr(sys, "argv", other + ["--architecture", "conformer", "--device", "cpu"])
    with pytest.raises(ValueError, match="fourfold"):
        driver.main()
