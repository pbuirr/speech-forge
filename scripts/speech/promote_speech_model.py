"""Promote a trained speech model only if it beats the current one on the promotion set.

Score the candidate first with evaluate_speech_decoding.py on the promotion set
(scripts/speech/prepare_promotion_set.py), then:

    python scripts/speech/promote_speech_model.py --candidate data/training/asr_swan_460_x8 \\
        --mode word_w0.3_b2 \\
        --report promo-clean=results/asr_swan_460_x8_promo_clean.json \\
        --report promo-other=results/asr_swan_460_x8_promo_other.json \\
        --test-report clean=results/asr_swan_460_x8_fresh160.json

--report sets decide. --test-report sets are only recorded (with how many times
that test set has now been scored); they never change the decision.

The default rule is a paired speaker-level bootstrap: promote only if the 95%
interval of the average WER difference is below zero and no set is clearly
worse: its own interval must not lie entirely above --max-regression (0 points
by default). Every frozen promotion set must be passed with --report: the
clean and other sets and, once built, their noisy copies
(scripts/speech/prepare_noisy_english.py) and FLEURS English dev
(scripts/speech/prepare_fleurs.py --fleurs-language en_us --splits dev
--output data/fleurs_en). --rule simple keeps the older point
comparison.

Spanish models have their own promotion sets and history: pass --language es
to check against data/speech_promotion_es (prepare_spanish_promotion.py) and
record in results/speech_model_history_es.jsonl. Reports must come from a
model trained for the language given.

The decision is added to results/speech_model_history.jsonl either way. The exit
status is 0 when the candidate is promoted and 1 when it is not, so installing
can be chained with ``&&``.
"""

import argparse, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from linguaforge.speech.promotion import (
    BOOTSTRAP_SEED,
    champion_scores,
    current_model,
    decide,
    decide_bootstrap,
    load_history,
    record,
    scores_from_reports,
    set_reads,
)

PROMOTION_SELECTION = ROOT / "data/speech_promotion/selection.json"
NOISY_SELECTION = ROOT / "data/speech_noisy/selection.json"
# Everyday read sentences (FLEURS English dev): only its dev split decides;
# FLEURS test stays report-only.
FLEURS_SELECTION = f"{ROOT / 'data/fleurs_en/selection.json'}:dev"
DEFAULTS = {
    "en": {
        "selections": [PROMOTION_SELECTION, NOISY_SELECTION, FLEURS_SELECTION],
        "history": ROOT / "results/speech_model_history.jsonl",
    },
    "es": {
        "selections": [ROOT / "data/speech_promotion_es/selection.json"],
        "history": ROOT / "results/speech_model_history_es.jsonl",
    },
}


def shown(path):
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def named_reports(values, parser):
    reports, paths = {}, {}
    for value in values or []:
        name, sep, path = value.partition("=")
        if not sep or not name or not path:
            parser.error(f"Expected NAME=REPORT.json, got {value!r}")
        if name in reports:
            parser.error(f"Set {name} given twice")
        reports[name] = json.loads(Path(path).read_text(encoding="utf-8"))
        paths[name] = shown(path)
    return reports, paths


def selection_spec(value) -> tuple[Path, set | None]:
    """'PATH' or 'PATH:set,set': a selection file and, optionally, the sets that count."""
    text = str(value)
    path, sep, names = text.rpartition(":")
    if sep and names and not names.startswith(("/", "\\")) and path:
        return Path(path), set(names.split(","))
    return Path(text), None


def promotion_fingerprints(paths):
    """Content fingerprints of the frozen promotion sets, by fingerprint -> label.

    The first path (the clean/other promotion set) must exist; later ones (the
    noisy copy, FLEURS dev) count once they have been built. ``PATH:name``
    keeps only the named sets of that file.
    """
    specs = [selection_spec(p) for p in paths]
    if not specs or not specs[0][0].is_file():
        return None
    found = {}
    for path, names in specs:
        if not path.is_file():
            continue
        selection = json.loads(path.read_text(encoding="utf-8"))
        for name, entry in selection.get("sets", {}).items():
            if names is None or name in names:
                found[entry["content_sha256"]] = f"{path.parent.name}/{name}"
    return found


def interval_line(name, interval):
    return (
        f"  {name:<12} change {interval['difference'] * 100:+6.2f} points   "
        f"95% interval [{interval['low'] * 100:+.2f}, {interval['high'] * 100:+.2f}]"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--candidate", type=Path, required=True, help="Training output folder")
    p.add_argument(
        "--report",
        action="append",
        required=True,
        help="NAME=report.json on a promotion set; these decide",
    )
    p.add_argument(
        "--test-report",
        action="append",
        help="NAME=report.json on a test set; recorded only, never used in the decision",
    )
    p.add_argument(
        "--champion-report",
        action="append",
        help="NAME=report.json for the current model, when the history has no per-clip results for a set",
    )
    p.add_argument("--mode", default="lm02", help="Decoding mode the app uses")
    p.add_argument(
        "--max-regression",
        type=float,
        default=0.0,
        help="A set whose 95%% interval lies entirely above this many points blocks promotion",
    )
    p.add_argument(
        "--rule",
        choices=("bootstrap", "simple"),
        default="bootstrap",
        help="bootstrap: promote only beyond resampling noise; simple: the older point comparison",
    )
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    p.add_argument(
        "--promotion-selection",
        action="append",
        help="Frozen promotion set selection.json, or PATH:set to count only that set "
        "(repeatable; default: the clean/other promotion set, its noisy copy and "
        "FLEURS English dev)",
    )
    p.add_argument(
        "--allow-non-promotion-sets",
        action="store_true",
        help="Let sets that are not in the promotion selection decide (old behaviour)",
    )
    p.add_argument(
        "--language",
        choices=sorted(DEFAULTS),
        default="en",
        help="Which language's promotion sets and history to use",
    )
    p.add_argument(
        "--history",
        type=Path,
        help="Decision history (default: results/speech_model_history.jsonl, _es for Spanish)",
    )
    p.add_argument("--note", default="", help="What changed in this model, for the history")
    a = p.parse_args()

    reports, paths = named_reports(a.report, p)
    defaults = DEFAULTS[a.language]
    a.history = a.history or defaults["history"]
    checkpoint_sha, scores = scores_from_reports(reports, a.mode, paths)
    report_only = {}
    if a.test_report:
        test_reports, test_paths = named_reports(a.test_report, p)
        if set(test_reports) & set(reports):
            p.error("A set name is used both as --report and --test-report")
        test_sha, report_only = scores_from_reports(test_reports, a.mode, test_paths)
        if test_sha != checkpoint_sha:
            p.error("--test-report files do not belong to this candidate")
    else:
        test_reports = {}
    # Reports from before languages were recorded are English.
    languages = {
        name: report.get("language", "en") for name, report in {**reports, **test_reports}.items()
    }
    wrong = sorted(name for name, language in languages.items() if language != a.language)
    if wrong:
        p.error(
            f"{', '.join(wrong)}: scored a model trained for "
            f"{languages[wrong[0]]}, not --language {a.language}"
        )
    if not a.allow_non_promotion_sets:
        selections = a.promotion_selection or defaults["selections"]
        allowed = promotion_fingerprints(selections)
        if allowed is None:
            p.error(
                f"No promotion set at {shown(selections[0])}; run "
                "scripts/speech/prepare_promotion_set.py or pass --allow-non-promotion-sets"
            )
        for name, score in scores.items():
            if score.get("content_sha256") not in allowed:
                p.error(f"{name} is not a promotion set; pass test sets with --test-report instead")
        missing = sorted(
            label
            for fingerprint, label in allowed.items()
            if fingerprint not in {score.get("content_sha256") for score in scores.values()}
        )
        if missing:
            p.error("Every promotion set decides; also pass --report for " + ", ".join(missing))
    actual = hashlib.sha256((a.candidate / "best.pt").read_bytes()).hexdigest()
    if actual != checkpoint_sha:
        p.error("The reports were not made from this candidate's best.pt")
    # The word model file is part of the decoder: the same mode name with a
    # different word model (e.g. more text) is a different candidate.
    word_lms = {report.get("word_lm_sha256") for report in reports.values()}
    if len(word_lms) != 1:
        p.error("The reports were decoded with different word models")
    word_lm_sha = word_lms.pop()
    history = load_history(a.history)
    # A new decoding setup for the same checkpoint is a new candidate. Entries
    # from before word models were recorded only match a candidate without one.
    if any(
        entry["checkpoint_sha256"] == checkpoint_sha
        and entry["mode"] == a.mode
        and entry.get("word_lm_sha256") == word_lm_sha
        for entry in history
    ):
        p.error("This checkpoint and decoding mode have already been through the check")
    champion = current_model(history)
    current = None
    rescored = {}
    if champion:
        current = champion_scores(history, champion)
        if a.champion_report:
            champion_reports, champion_paths = named_reports(a.champion_report, p)
            rescored_sha, rescored = scores_from_reports(
                champion_reports, champion["mode"], champion_paths
            )
            if rescored_sha != champion["checkpoint_sha256"]:
                p.error("--champion-report files do not belong to the current model")
            current.update(rescored)
        missing = [
            name
            for name in sorted(scores)
            if name not in current
            or (a.rule == "bootstrap" and not current[name].get("utterances"))
        ]
        if missing:
            p.error(
                "The history has no per-clip results for the current model on "
                + ", ".join(missing)
                + f"; score it ({champion['directory']}, mode {champion['mode']}) on them "
                "and pass --champion-report NAME=report.json"
            )
        current = {name: current[name] for name in scores}
    elif a.champion_report:
        p.error("There is no current model to rescore")

    try:
        if a.rule == "bootstrap":
            decision = decide_bootstrap(
                scores, current, a.max_regression / 100, a.resamples, a.seed
            )
        else:
            decision = decide(scores, current, a.max_regression / 100)
    except ValueError as error:
        p.error(str(error))

    reads = {}
    for role, group in (("decision", scores), ("report_only", report_only)):
        for name, score in group.items():
            reads[name] = {
                "role": role,
                "content_sha256": score.get("content_sha256"),
                "times_scored": set_reads(history, score) + 1,
            }
    entry = {
        "directory": shown(a.candidate),
        "language": a.language,
        "checkpoint_sha256": checkpoint_sha,
        "mode": a.mode,
        "word_lm_sha256": word_lm_sha,
        "scores": scores,
        "promoted": decision["promote"],
        "compared_with": champion["version"] if champion else None,
        "rule": decision["rule"],
        "reasons": decision["reasons"],
        "note": a.note,
        "set_reads": reads,
    }
    if report_only:
        entry["report_only"] = report_only
    if rescored:
        entry["champion_scores"] = rescored
    if "bootstrap" in decision:
        entry["bootstrap"] = decision["bootstrap"]
    entry = record(a.history, entry)

    print(f"Candidate: {shown(a.candidate)}  (history version {entry['version']})")
    for name in sorted(scores):
        line = f"  {name:<12} WER {scores[name]['wer']:.2%}  CER {scores[name]['cer']:.2%}"
        if current:
            line += f"   current {current[name]['wer']:.2%}"
        print(line)
    if "bootstrap" in decision:
        print(
            f"Paired speaker bootstrap, {decision['bootstrap']['resamples']} resamples "
            "(candidate minus current, negative is better):"
        )
        intervals = decision["bootstrap"]["intervals"]
        for name in sorted(scores):
            print(interval_line(name, intervals[name]))
        print(interval_line("average", intervals["overall"]))
    for name in sorted(report_only):
        print(
            f"  report only: {name:<12} WER {report_only[name]['wer']:.2%}"
            f"  (this test set has now been scored {reads[name]['times_scored']} times)"
        )
    print("PROMOTED" if decision["promote"] else "NOT PROMOTED: keeping the current model")
    for reason in decision["reasons"]:
        print("  - " + reason)
    sys.exit(0 if decision["promote"] else 1)


if __name__ == "__main__":
    main()
