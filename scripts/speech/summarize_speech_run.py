"""Write a small, committable summary of a speech training run.

train_real_speech.py --summary writes one at the end of training. For a run
that finished before that option existed, make it from the run folder:

    python scripts/speech/summarize_speech_run.py data/training/asr_swan_460_x8 \\
        --output results/asr_swan_460_x8_train_config.json

The summary holds the command, git commit, data sizes, settings, the
checkpoint hash and the per-epoch losses, but no audio or model weights.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SETTINGS = (
    "architecture",
    "parameters",
    "time_reduction",
    "seed",
    "batch_size",
    "peak_lr",
    "samples_per_epoch",
    "bucket_batches",
    "amp",
    "spec_augment",
    "feature_masking",
    "speed_factors",
    "balance_corpora",
    "train_corpus",
    "train_max_duration",
    "eval_max_duration",
    "device",
)


def shown(path):
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def git_state():
    """Current commit and whether the work tree had uncommitted changes, or None outside git."""
    try:
        commit = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return {"commit": commit, "uncommitted_changes": bool(dirty)}


def epoch_table(history, first_epoch=1):
    """[{epoch, train_loss, val_loss, seconds}] from train()'s history."""
    rows = []
    train = history.get("train_losses", [])
    val = history.get("val_losses", [])
    seconds = history.get("epoch_elapsed_s", [])
    for i, loss in enumerate(train):
        rows.append(
            {
                "epoch": first_epoch + i,
                "train_loss": round(loss, 4),
                "val_loss": round(val[i], 4) if i < len(val) else None,
                "seconds": round(seconds[i], 1) if i < len(seconds) else None,
            }
        )
    return rows


def summarize(report, run_dir):
    """A short record of one run from its evaluation.json content."""
    epochs = report.get("epochs") or epoch_table(report.get("history", {}))
    scored = [e for e in epochs if e.get("val_loss") is not None]
    best = min(scored, key=lambda e: e["val_loss"]) if scored else None
    development = report.get("development") or {}
    return {
        "run": Path(run_dir).name,
        "directory": shown(run_dir),
        "command": report.get("command"),
        "git": report.get("git"),
        "data": report.get("data"),
        "counts": report.get("counts"),
        "audio_hours": report.get("audio_hours"),
        "settings": {key: report.get(key) for key in SETTINGS if key in report},
        "checkpoint_sha256": report.get("checkpoint_sha256"),
        "accepted_manifest_sha256": report.get("accepted_manifest_sha256"),
        "metadata_sha256": report.get("metadata_sha256"),
        "resumed_from": report.get("resumed_from"),
        "epochs": epochs,
        "best_epoch": best["epoch"] if best else None,
        "best_val_loss": best["val_loss"] if best else None,
        "development_greedy": {k: development.get(k) for k in ("wer", "cer") if k in development},
        "note": None
        if report.get("command")
        else "Run trained before command logging; command and git commit unknown.",
    }


def write_summary(report, run_dir, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summarize(report, run_dir), indent=2) + "\n", encoding="utf-8")
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run", type=Path, help="Training output folder with evaluation.json")
    p.add_argument("--output", type=Path, help="Default: results/<run>_train_config.json")
    a = p.parse_args()
    report = json.loads((a.run / "evaluation.json").read_text(encoding="utf-8"))
    output = a.output or ROOT / "results" / f"{a.run.name}_train_config.json"
    print("Wrote " + shown(write_summary(report, a.run, output)))


if __name__ == "__main__":
    main()
