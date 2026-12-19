"""Decide whether a newly trained speech model should replace the one the app uses.

A candidate is only promoted when it beats the current model on the same fixed
test sets: lower average WER, and no single test set more than a small margin
worse. Every decision, promoted or not, is kept in a JSON Lines history so any
earlier model can be traced and restored.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path


def scores_from_reports(reports: dict[str, dict], mode: str) -> tuple[str, dict]:
    """Collect one model's scores from evaluate_speech_decoding.py reports.

    ``reports`` maps a test-set name to its parsed report. All reports must come
    from the same checkpoint and include ``mode``.
    """
    if not reports:
        raise ValueError("At least one evaluation report is required")
    checkpoints = {report["checkpoint_sha256"] for report in reports.values()}
    if len(checkpoints) != 1:
        raise ValueError("Evaluation reports come from different checkpoints")
    scores = {}
    for name, report in reports.items():
        if mode not in report["metrics"]:
            raise ValueError(f"Report for {name} has no {mode} decoding results")
        metrics = report["metrics"][mode]
        scores[name] = {
            "wer": metrics["wer"],
            "cer": metrics["cer"],
            "examples": report["examples"],
            "manifest_sha256": report["manifest_sha256"],
        }
    return checkpoints.pop(), scores


def decide(candidate: dict, champion: dict | None, max_regression=0.01, min_gain=0.0) -> dict:
    """Compare candidate and champion scores (test-set name -> wer/cer/examples/manifest).

    WER values are fractions, so ``max_regression=0.01`` allows one WER point.
    """
    if champion is None:
        return {"promote": True, "reasons": ["No current model; the first model is promoted"]}
    if set(candidate) != set(champion):
        raise ValueError(
            "Candidate and current model were scored on different test sets: "
            f"{sorted(candidate)} vs {sorted(champion)}"
        )
    for name in candidate:
        if (
            candidate[name]["manifest_sha256"] != champion[name]["manifest_sha256"]
            or candidate[name]["examples"] != champion[name]["examples"]
        ):
            raise ValueError(
                f"Test set {name} changed since the current model was scored; "
                "score the current model again on it"
            )
    mean = lambda scores: sum(s["wer"] for s in scores.values()) / len(scores)
    gain = mean(champion) - mean(candidate)
    reasons = []
    promote = True
    if gain <= min_gain:
        promote = False
        reasons.append(
            f"Average WER {mean(candidate):.2%} does not beat the current {mean(champion):.2%}"
        )
    for name in sorted(candidate):
        change = candidate[name]["wer"] - champion[name]["wer"]
        if change > max_regression:
            promote = False
            reasons.append(
                f"{name} WER got worse by {change * 100:.1f} points "
                f"({champion[name]['wer']:.2%} -> {candidate[name]['wer']:.2%})"
            )
    if promote:
        reasons.append(f"Average WER improved by {gain * 100:.1f} points")
    return {
        "promote": promote,
        "reasons": reasons,
        "average_wer": mean(candidate),
        "previous_average_wer": mean(champion),
        "changes": {name: candidate[name]["wer"] - champion[name]["wer"] for name in candidate},
    }


def load_history(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def current_model(history: list[dict]) -> dict | None:
    """The most recently promoted entry: the checkpoint and decoding mode the app should use."""
    promoted = [entry for entry in history if entry["promoted"]]
    return promoted[-1] if promoted else None


def record(path: Path, entry: dict) -> dict:
    """Append a decision to the history and return it with its version number."""
    history = load_history(path)
    entry = {"version": len(history) + 1, "date": date.today().isoformat(), **entry}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a", encoding="utf-8") as target:
        target.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry
