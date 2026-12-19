import json
import sys
import hashlib
import pytest
from linguaforge.speech.promotion import current_model, decide, load_history, record, scores_from_reports


def scores(**wers):
    return {
        name: {"wer": wer, "cer": wer / 2, "examples": 10, "manifest_sha256": name}
        for name, wer in wers.items()
    }


def report(checkpoint, wer, manifest="m", mode="lm02"):
    return {
        "checkpoint_sha256": checkpoint,
        "manifest_sha256": manifest,
        "examples": 10,
        "metrics": {mode: {"wer": wer, "cer": wer / 2}},
    }


def test_first_model_is_promoted():
    assert decide(scores(clean=0.3), None)["promote"]


def test_better_average_is_promoted():
    result = decide(scores(clean=0.20, other=0.40), scores(clean=0.22, other=0.41))
    assert result["promote"]
    assert result["changes"]["clean"] == pytest.approx(-0.02)


def test_worse_average_is_rejected():
    result = decide(scores(clean=0.25, other=0.41), scores(clean=0.22, other=0.41))
    assert not result["promote"]


def test_large_drop_on_one_test_set_blocks_promotion_even_if_average_improves():
    candidate = scores(clean=0.10, dialect=0.60)
    champion = scores(clean=0.20, dialect=0.55)
    assert not decide(candidate, champion)["promote"]
    assert decide(candidate, champion, max_regression=0.06)["promote"]


def test_changed_test_sets_must_be_rescored():
    with pytest.raises(ValueError, match="different test sets"):
        decide(scores(clean=0.2), scores(other=0.3))
    changed = scores(clean=0.2)
    changed["clean"]["manifest_sha256"] = "new"
    with pytest.raises(ValueError, match="changed"):
        decide(changed, scores(clean=0.3))


def test_reports_must_share_one_checkpoint_and_mode():
    sha, collected = scores_from_reports({"a": report("x", 0.2), "b": report("x", 0.3)}, "lm02")
    assert sha == "x" and collected["b"]["wer"] == 0.3
    with pytest.raises(ValueError, match="different checkpoints"):
        scores_from_reports({"a": report("x", 0.2), "b": report("y", 0.3)}, "lm02")
    with pytest.raises(ValueError, match="greedy"):
        scores_from_reports({"a": report("x", 0.2)}, "greedy")


def test_history_keeps_rejected_models_and_tracks_the_current_one(tmp_path):
    path = tmp_path / "history.jsonl"
    assert current_model(load_history(path)) is None
    record(path, {"checkpoint_sha256": "a", "promoted": True})
    record(path, {"checkpoint_sha256": "b", "promoted": False})
    history = load_history(path)
    assert [entry["version"] for entry in history] == [1, 2]
    assert current_model(history)["checkpoint_sha256"] == "a"


def test_promote_script_end_to_end(tmp_path, monkeypatch):
    from scripts.speech import promote_speech_model as script

    history = tmp_path / "history.jsonl"

    def run(name, wer, mode="lm02"):
        folder = tmp_path / name
        folder.mkdir(exist_ok=True)
        (folder / "best.pt").write_bytes(name.encode())
        sha = hashlib.sha256(name.encode()).hexdigest()
        path = tmp_path / f"{name}_{mode}.json"
        path.write_text(json.dumps(report(sha, wer, mode=mode)), encoding="utf-8")
        argv = ["x", "--candidate", str(folder), "--report", f"clean={path}", "--mode", mode]
        monkeypatch.setattr(sys, "argv", argv + ["--history", str(history)])
        with pytest.raises(SystemExit) as stop:
            script.main()
        return stop.value.code

    assert run("first", 0.30) == 0
    assert run("worse", 0.35) == 1
    assert run("better", 0.25) == 0
    # Same checkpoint with a better decoder is a new candidate; the same pair twice is refused.
    assert run("better", 0.20, mode="word_w0.5_b1") == 0
    with pytest.raises(SystemExit) as again:
        script.main()
    assert again.value.code == 2
    entries = load_history(history)
    assert [e["promoted"] for e in entries] == [True, False, True, True]
    assert entries[2]["compared_with"] == 1
    assert current_model(entries)["mode"] == "word_w0.5_b1"
