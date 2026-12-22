"""Decide whether a newly trained speech model should replace the one the app uses.

The decision is made on a promotion set (LibriSpeech dev-clean and dev-other
samples, see scripts/speech/prepare_promotion_set.py), not on the test sets.
Test-set reports can be passed along; they are stored in the history and their
read counts are tracked, but they never change the decision.

Default rule: a paired speaker-level bootstrap of the WER difference
(candidate minus current). The candidate is promoted only if the 95% interval
of the average difference is entirely below zero and no set is clearly worse
than the allowed margin. The older rule (lower average WER, no set more than a
point worse) is kept as ``decide`` for comparison.

Every decision is kept in a JSON Lines history so any earlier model can be
traced and restored.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import date
from pathlib import Path

from linguaforge.speech.overlap import content_fingerprint

BOOTSTRAP_SEED = 20261219


def word_errors(reference: str, hypothesis: str) -> int:
    """Word-level edit distance (substitutions + deletions + insertions)."""
    ref, hyp = reference.split(), hypothesis.split()
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        current = [i]
        for j, h in enumerate(hyp, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (r != h)))
        previous = current
    return previous[-1]


def utterance_errors(rows: list[dict]) -> list[list]:
    """Compact per-utterance results: [clip id, speaker, word errors, reference words]."""
    result = []
    for row in rows:
        clip = Path(str(row["file"]).replace("\\", "/")).stem
        result.append(
            [
                clip,
                row["speaker"],
                word_errors(row["reference"], row["hypothesis"]),
                len(row["reference"].split()),
            ]
        )
    if len({r[0] for r in result}) != len(result):
        raise ValueError("Clip names repeat within one evaluation set")
    return sorted(result)


def report_content_fingerprint(report: dict, mode: str) -> str | None:
    if report.get("content_sha256"):
        return report["content_sha256"]
    rows = report["metrics"][mode].get("rows")
    if not rows:
        return None
    return content_fingerprint((row["file"], row["reference"]) for row in rows)


def scores_from_reports(reports: dict[str, dict], mode: str, paths: dict | None = None):
    """Collect one model's scores from evaluate_speech_decoding.py reports.

    ``reports`` maps a set name to its parsed report. All reports must come from
    the same checkpoint and include ``mode``. Per-utterance error counts are kept
    when the report has rows, so the model never needs rescoring for the bootstrap.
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
        content = report_content_fingerprint(report, mode)
        if content:
            scores[name]["content_sha256"] = content
        if metrics.get("rows"):
            scores[name]["utterances"] = utterance_errors(metrics["rows"])
        if paths and name in paths:
            scores[name]["report"] = paths[name]
    return checkpoints.pop(), scores


def same_set(a: dict, b: dict) -> bool:
    """Content fingerprints when both sides have one, else the old manifest hash."""
    if a.get("content_sha256") and b.get("content_sha256"):
        return a["content_sha256"] == b["content_sha256"] and a["examples"] == b["examples"]
    return a["manifest_sha256"] == b["manifest_sha256"] and a["examples"] == b["examples"]


def check_comparable(candidate: dict, champion: dict) -> None:
    if set(candidate) != set(champion):
        raise ValueError(
            "Candidate and current model were scored on different sets: "
            f"{sorted(candidate)} vs {sorted(champion)}"
        )
    for name in candidate:
        if not same_set(candidate[name], champion[name]):
            raise ValueError(
                f"Set {name} changed since the current model was scored; "
                "score the current model again on it"
            )


def mean_wer(scores: dict) -> float:
    return sum(s["wer"] for s in scores.values()) / len(scores)


def decide(candidate: dict, champion: dict | None, max_regression=0.01, min_gain=0.0) -> dict:
    """The simple rule: lower average WER and no set more than ``max_regression`` worse.

    WER values are fractions, so ``max_regression=0.01`` allows one WER point.
    """
    if champion is None:
        return {
            "promote": True,
            "rule": "simple",
            "reasons": ["No current model; the first model is promoted"],
        }
    check_comparable(candidate, champion)
    gain = mean_wer(champion) - mean_wer(candidate)
    reasons = []
    promote = True
    if gain <= min_gain:
        promote = False
        reasons.append(
            f"Average WER {mean_wer(candidate):.2%} does not beat the current {mean_wer(champion):.2%}"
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
        "rule": "simple",
        "reasons": reasons,
        "average_wer": mean_wer(candidate),
        "previous_average_wer": mean_wer(champion),
        "changes": {name: candidate[name]["wer"] - champion[name]["wer"] for name in candidate},
    }


def speaker_totals(candidate: list, champion: list):
    """Per-speaker [candidate errors, current errors, reference words], paired by clip."""
    current = {clip: (errors, words) for clip, _, errors, words in champion}
    if set(current) != {row[0] for row in candidate}:
        raise ValueError("Candidate and current model were scored on different clips")
    totals = defaultdict(lambda: [0, 0, 0])
    for clip, speaker, errors, words in candidate:
        if current[clip][1] != words:
            raise ValueError(f"Reference for {clip} differs between the two reports")
        total = totals[speaker]
        total[0] += errors
        total[1] += current[clip][0]
        total[2] += words
    return [totals[s] for s in sorted(totals)]


def bootstrap(candidate: dict, champion: dict, resamples=10000, seed=BOOTSTRAP_SEED) -> dict:
    """Paired speaker-level bootstrap of the WER difference, per set and averaged over sets.

    Speakers are resampled with replacement within each set; the overall
    difference in one resample is the mean of the per-set differences, like
    the average WER the gate reports.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    result = {}
    draws = []
    for name in sorted(candidate):
        table = np.array(
            speaker_totals(candidate[name]["utterances"], champion[name]["utterances"]),
            dtype=np.float64,
        )
        picks = rng.integers(0, len(table), size=(resamples, len(table)))
        sample = table[picks].sum(axis=1)
        diff = (sample[:, 0] - sample[:, 1]) / sample[:, 2]
        draws.append(diff)
        low, high = np.percentile(diff, [2.5, 97.5])
        result[name] = {
            "difference": float((table[:, 0].sum() - table[:, 1].sum()) / table[:, 2].sum()),
            "low": float(low),
            "high": float(high),
            "speakers": len(table),
        }
    overall = np.mean(draws, axis=0)
    low, high = np.percentile(overall, [2.5, 97.5])
    result["overall"] = {
        "difference": float(np.mean([result[n]["difference"] for n in sorted(candidate)])),
        "low": float(low),
        "high": float(high),
    }
    return {"resamples": resamples, "seed": seed, "intervals": result}


def decide_bootstrap(
    candidate: dict,
    champion: dict | None,
    max_regression=0.0,
    resamples=10000,
    seed=BOOTSTRAP_SEED,
) -> dict:
    """Promote only if the average WER gain is beyond resampling noise.

    Needs per-utterance error counts for both models on every set.
    """
    if champion is None:
        return {
            "promote": True,
            "rule": "bootstrap",
            "reasons": ["No current model; the first model is promoted"],
        }
    check_comparable(candidate, champion)
    for side, scores in (("candidate", candidate), ("current model", champion)):
        missing = [name for name in sorted(scores) if not scores[name].get("utterances")]
        if missing:
            raise ValueError(f"No per-utterance results for the {side} on {', '.join(missing)}")
    test = bootstrap(candidate, champion, resamples, seed)
    intervals = test["intervals"]
    overall = intervals["overall"]
    reasons = []
    promote = overall["high"] < 0
    span = f"95% interval [{overall['low'] * 100:+.2f}, {overall['high'] * 100:+.2f}] points"
    if promote:
        reasons.append(f"Average WER changed by {overall['difference'] * 100:+.2f} points, {span}")
    else:
        reasons.append(
            f"Average WER changed by {overall['difference'] * 100:+.2f} points, {span}: "
            "not clearly better than resampling noise"
        )
    for name in sorted(candidate):
        if intervals[name]["low"] > max_regression:
            promote = False
            reasons.append(
                f"{name} is clearly worse (95% interval starts at "
                f"{intervals[name]['low'] * 100:+.2f} points, above {max_regression * 100:.1f})"
            )
    return {
        "promote": promote,
        "rule": "bootstrap",
        "reasons": reasons,
        "average_wer": mean_wer(candidate),
        "previous_average_wer": mean_wer(champion),
        "changes": {name: candidate[name]["wer"] - champion[name]["wer"] for name in candidate},
        "bootstrap": test,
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


def champion_scores(history: list[dict], champion: dict) -> dict:
    """The current model's scores: its own, plus any later rescoring on new sets."""
    scores = dict(champion.get("scores", {}))
    for entry in history:
        rescored = entry.get("champion_scores")
        if rescored and entry.get("compared_with") == champion["version"]:
            scores.update(rescored)
    return scores


def set_reads(history: list[dict], score: dict) -> int:
    """How many earlier history entries scored the same set (any model, any role)."""

    def matches(other):
        if score.get("content_sha256") and other.get("content_sha256"):
            return score["content_sha256"] == other["content_sha256"]
        return score["manifest_sha256"] == other.get("manifest_sha256")

    count = 0
    for entry in history:
        for field in ("scores", "report_only", "champion_scores"):
            count += sum(matches(other) for other in (entry.get(field) or {}).values())
    return count


def record(path: Path, entry: dict) -> dict:
    """Append a decision to the history and return it with its version number."""
    history = load_history(path)
    entry = {"version": len(history) + 1, "date": date.today().isoformat(), **entry}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a", encoding="utf-8") as target:
        target.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry
