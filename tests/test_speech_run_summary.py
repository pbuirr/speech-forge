import json
import sys


def test_summary_of_an_older_run_without_command(tmp_path, monkeypatch):
    from scripts.speech import summarize_speech_run as script

    run = tmp_path / "asr_run"
    run.mkdir()
    report = {
        "counts": {"train": 10, "dev": 2},
        "architecture": "full",
        "seed": 839,
        "checkpoint_sha256": "abc",
        "history": {
            "train_losses": [3.0, 2.0, 1.5],
            "val_losses": [2.5, 1.8, 1.9],
            "epoch_elapsed_s": [10.0, 11.0, 12.0],
        },
        "development": {"wer": 0.4, "cer": 0.2, "examples": []},
    }
    (run / "evaluation.json").write_text(json.dumps(report))
    output = tmp_path / "summary.json"
    monkeypatch.setattr(sys, "argv", ["x", str(run), "--output", str(output)])
    script.main()
    summary = json.loads(output.read_text())
    assert summary["run"] == "asr_run" and summary["command"] is None and summary["note"]
    assert summary["settings"] == {"architecture": "full", "seed": 839}
    assert [e["epoch"] for e in summary["epochs"]] == [1, 2, 3]
    assert summary["best_epoch"] == 2 and summary["best_val_loss"] == 1.8
    assert summary["development_greedy"] == {"wer": 0.4, "cer": 0.2}


def test_epoch_numbers_continue_after_resume_and_git_state():
    from scripts.speech.summarize_speech_run import epoch_table, git_state

    rows = epoch_table({"train_losses": [1.23456], "val_losses": [1.0]}, first_epoch=97)
    assert rows == [{"epoch": 97, "train_loss": 1.2346, "val_loss": 1.0, "seconds": None}]
    state = git_state()
    assert state is None or len(state["commit"]) == 40
