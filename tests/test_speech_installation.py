import json, sys
import pytest
import torch
from scripts.speech import install_local_speech as installer
from linguaforge.speech.tokenizer import CharTokenizer


def test_speech_packaging_requires_matching_evaluation_and_development_selection(
    tmp_path, monkeypatch
):
    directory = tmp_path / "training"
    directory.mkdir()
    tokenizer = directory / "tokenizer.json"
    CharTokenizer().save(tokenizer)
    manifest = directory / "train.tsv"
    manifest.write_text("unused.wav\thello\n", encoding="utf-8")
    checkpoint = directory / "best.pt"
    torch.save(
        {"model": {}, "config": {"tokenizer_sha256": installer.digest(tokenizer)}}, checkpoint
    )
    report = {
        "checkpoint_sha256": installer.digest(checkpoint),
        "training_manifest_sha256": installer.digest(manifest),
        "metrics": {
            "greedy": {"wer": 0.9, "cer": 0.5},
            "lm02": {"wer": 0.8, "cer": 0.4, "lm_weight": 0.2, "token_reward": 0.2},
        },
    }
    dev = tmp_path / "dev.json"
    test = tmp_path / "test.json"
    for path in [dev, test]:
        path.write_text(json.dumps(report), encoding="utf-8")
    output = tmp_path / "app.pt"
    args = [
        "install",
        "--directory",
        str(directory),
        "--development-report",
        str(dev),
        "--test-report",
        str(test),
        "--output",
        str(output),
    ]
    monkeypatch.setattr(sys, "argv", args + ["--mode", "greedy"])
    with pytest.raises(ValueError, match="development WER"):
        installer.main()
    assert not output.exists()
    monkeypatch.setattr(sys, "argv", args + ["--mode", "lm02"])
    installer.main()
    saved = torch.load(output, weights_only=True)
    assert saved["config"]["asr_decoder"]["training_manifest_sha256"] == installer.digest(manifest)
    assert saved["config"]["asr_decoder"]["lm_order"] == 3
    assert output.with_suffix(".tokenizer.json").read_bytes() == tokenizer.read_bytes()
    # The LM transcripts travel with the model, referenced by a relative name.
    lm_copy = output.with_suffix(".lm.tsv")
    assert saved["config"]["asr_decoder"]["training_manifest_path"] == lm_copy.name
    assert lm_copy.read_bytes() == manifest.read_bytes()
    alternative = tmp_path / "other_training.tsv"
    alternative.write_text("other.wav\tworld\n", encoding="utf-8")
    report["lm_training_manifest_path"] = str(alternative)
    report["lm_training_manifest_sha256"] = installer.digest(alternative)
    for path in [dev, test]:
        path.write_text(json.dumps(report), encoding="utf-8")
    installer.main()
    assert torch.load(output, weights_only=True)["config"]["asr_decoder"][
        "training_manifest_sha256"
    ] == installer.digest(alternative)
    previous = installer.digest(output)
    bad = {**report, "lm_training_manifest_sha256": "changed"}
    test.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="LM data differs"):
        installer.main()
    assert installer.digest(output) == previous
    # A word decoding mode records its word settings for the app.
    word = {"wer": 0.7, "cer": 0.4, "lm_weight": 0.2, "token_reward": 0.2}
    word_report = {
        **report,
        "word_lm_order": 3,
        "metrics": {
            **report["metrics"],
            "word_w0.3_b2": {**word, "word_weight": 0.3, "word_bonus": 2.0},
        },
    }
    for path in [dev, test]:
        path.write_text(json.dumps(word_report), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", args + ["--mode", "word_w0.3_b2"])
    installer.main()
    decoder = torch.load(output, weights_only=True)["config"]["asr_decoder"]
    assert (decoder["word_weight"], decoder["word_bonus"], decoder["word_lm_order"]) == (
        0.3,
        2.0,
        3,
    )
    # A compact word model is copied beside the installed checkpoint.
    from linguaforge.core.compact_lm import CompactNgramLM

    compact = tmp_path / "word.npz"
    CompactNgramLM.from_sentences([["a", "b"]]).save(compact)
    with_file = {
        **word_report,
        "word_lm_path": str(compact),
        "word_lm_sha256": installer.digest(compact),
    }
    for path in [dev, test]:
        path.write_text(json.dumps(with_file), encoding="utf-8")
    installer.main()
    decoder = torch.load(output, weights_only=True)["config"]["asr_decoder"]
    copied = output.with_suffix(".wordlm.npz")
    assert decoder["word_lm_file"] == copied.name
    assert installer.digest(copied) == decoder["word_lm_sha256"] == installer.digest(compact)
    test.write_text(json.dumps({**with_file, "word_lm_sha256": "other"}), encoding="utf-8")
    with pytest.raises(ValueError, match="word models differ"):
        installer.main()
    test.write_text(json.dumps({**word_report, "word_lm_order": 5}), encoding="utf-8")
    dev.write_text(json.dumps(word_report), encoding="utf-8")
    with pytest.raises(ValueError, match="word context order"):
        installer.main()
    monkeypatch.setattr(sys, "argv", args + ["--mode", "lm02"])
    previous = installer.digest(output)
    report["lm_order"] = 5
    dev.write_text(json.dumps(report), encoding="utf-8")
    test.write_text(json.dumps({**report, "lm_order": 3}), encoding="utf-8")
    with pytest.raises(ValueError, match="context order differs"):
        installer.main()
    assert installer.digest(output) == previous
    test.write_text(json.dumps(report), encoding="utf-8")
    installer.main()
    assert torch.load(output, weights_only=True)["config"]["asr_decoder"]["lm_order"] == 5
    report["checkpoint_sha256"] = "changed"
    test.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="Evaluation"):
        installer.main()


def test_install_records_an_explicit_names_list_boost(tmp_path, monkeypatch):
    directory = tmp_path / "training"
    directory.mkdir()
    tokenizer = directory / "tokenizer.json"
    CharTokenizer().save(tokenizer)
    manifest = directory / "train.tsv"
    manifest.write_text("unused.wav\thello\n", encoding="utf-8")
    checkpoint = directory / "best.pt"
    torch.save(
        {"model": {}, "config": {"tokenizer_sha256": installer.digest(tokenizer)}}, checkpoint
    )
    report = {
        "checkpoint_sha256": installer.digest(checkpoint),
        "training_manifest_sha256": installer.digest(manifest),
        "metrics": {"lm02": {"wer": 0.8, "cer": 0.4, "lm_weight": 0.2, "token_reward": 0.2}},
    }
    dev = tmp_path / "dev.json"
    dev.write_text(json.dumps(report), encoding="utf-8")
    output = tmp_path / "app.pt"
    args = ["install", "--directory", str(directory), "--development-report", str(dev)]
    args += ["--test-report", str(dev), "--output", str(output), "--mode", "lm02"]
    monkeypatch.setattr(sys, "argv", args)
    installer.main()
    assert torch.load(output, weights_only=True)["config"]["asr_decoder"]["bias_boost"] == 0.0
    monkeypatch.setattr(sys, "argv", args + ["--bias-boost", "0.5"])
    installer.main()
    assert torch.load(output, weights_only=True)["config"]["asr_decoder"]["bias_boost"] == 0.5
    monkeypatch.setattr(sys, "argv", args + ["--bias-boost", "-1"])
    with pytest.raises(SystemExit):
        installer.main()
