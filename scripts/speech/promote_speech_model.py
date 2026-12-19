"""Promote a trained speech model only if it beats the current one on the same test sets.

Score the candidate first with evaluate_speech_decoding.py, once per test set, then:

    python scripts/speech/promote_speech_model.py --candidate data/training/asr_swan_460 \\
        --report clean=results/asr_swan_460_fresh160.json \\
        --report other=results/asr_swan_460_other.json \\
        --report dialect=results/asr_swan_460_dialect.json

The decision is added to results/speech_model_history.jsonl either way. The exit
status is 0 when the candidate is promoted and 1 when it is not, so installing
can be chained with ``&&``.
"""

import argparse, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from linguaforge.speech.promotion import current_model, decide, load_history, record, scores_from_reports


def named_reports(values, parser):
    reports = {}
    for value in values or []:
        name, sep, path = value.partition("=")
        if not sep or not name or not path:
            parser.error(f"Expected NAME=REPORT.json, got {value!r}")
        if name in reports:
            parser.error(f"Test set {name} given twice")
        reports[name] = json.loads(Path(path).read_text(encoding="utf-8"))
    return reports


def shown(path):
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--candidate", type=Path, required=True, help="Training output folder")
    p.add_argument(
        "--report", action="append", required=True, help="NAME=report.json for the candidate"
    )
    p.add_argument(
        "--champion-report",
        action="append",
        help="NAME=report.json for the current model, when the test sets changed since it was scored",
    )
    p.add_argument("--mode", default="lm02", help="Decoding mode the app uses")
    p.add_argument(
        "--max-regression",
        type=float,
        default=1.0,
        help="Largest WER increase allowed on any single test set, in points",
    )
    p.add_argument("--history", type=Path, default=ROOT / "results/speech_model_history.jsonl")
    p.add_argument("--note", default="", help="What changed in this model, for the history")
    a = p.parse_args()

    checkpoint_sha, scores = scores_from_reports(named_reports(a.report, p), a.mode)
    actual = hashlib.sha256((a.candidate / "best.pt").read_bytes()).hexdigest()
    if actual != checkpoint_sha:
        p.error("The reports were not made from this candidate's best.pt")
    history = load_history(a.history)
    # A new decoding setup for the same checkpoint is a new candidate.
    if any(
        entry["checkpoint_sha256"] == checkpoint_sha and entry["mode"] == a.mode
        for entry in history
    ):
        p.error("This checkpoint and decoding mode have already been through the check")
    champion = current_model(history)
    champion_scores = champion["scores"] if champion else None
    if a.champion_report:
        if not champion:
            p.error("There is no current model to rescore")
        rescored_sha, champion_scores = scores_from_reports(
            named_reports(a.champion_report, p), a.mode
        )
        if rescored_sha != champion["checkpoint_sha256"]:
            p.error("--champion-report files do not belong to the current model")

    decision = decide(scores, champion_scores, a.max_regression / 100)
    entry = record(
        a.history,
        {
            "directory": shown(a.candidate),
            "checkpoint_sha256": checkpoint_sha,
            "mode": a.mode,
            "scores": scores,
            "promoted": decision["promote"],
            "compared_with": champion["version"] if champion else None,
            "reasons": decision["reasons"],
            "note": a.note,
        },
    )

    print(f"Candidate: {shown(a.candidate)}  (history version {entry['version']})")
    for name in sorted(scores):
        line = f"  {name:<12} WER {scores[name]['wer']:.2%}  CER {scores[name]['cer']:.2%}"
        if champion_scores:
            line += f"   current {champion_scores[name]['wer']:.2%}"
        print(line)
    print("PROMOTED" if decision["promote"] else "NOT PROMOTED: keeping the current model")
    for reason in decision["reasons"]:
        print("  - " + reason)
    sys.exit(0 if decision["promote"] else 1)


if __name__ == "__main__":
    main()
