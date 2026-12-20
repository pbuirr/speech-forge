"""Check training text against every frozen evaluation set, and optionally filter it.

Use this before training a language model on new text (for example the
LibriSpeech LM corpus) or adding corrections:

    python scripts/speech/check_text_overlap.py data/lm/librispeech-lm-norm.txt \\
        --filter-output data/lm/librispeech-lm-filtered.txt

Inputs can be plain text (one sentence a line), manifests (.tsv) or speech
metadata (.jsonl). By default they are compared with the frozen test,
promotion and dev manifests under data/. The exit status is 1 when an
evaluation sentence of at least --min-words words appears in the input.
With --filter-output, lines that repeat an evaluation sentence (and with
--drop ngram, also lines that share a word 8-gram with one) are left out.
"""

import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from linguaforge.speech.overlap import (
    EvaluationText,
    frozen_evaluation_manifests,
    iter_text,
    read_manifest_rows,
    text_overlap,
)


def shown(path):
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("inputs", type=Path, nargs="+", help="Text, manifest or metadata files")
    p.add_argument(
        "--against",
        type=Path,
        action="append",
        help="Evaluation manifest (default: every frozen one under data/)",
    )
    p.add_argument("--ngram", type=int, default=8)
    p.add_argument("--min-words", type=int, default=4)
    p.add_argument("--filter-output", type=Path, help="Write the input without overlapping lines")
    p.add_argument("--drop", choices=("exact", "ngram"), default="ngram")
    p.add_argument("--json", type=Path, help="Also save the counts here")
    a = p.parse_args()
    manifests = a.against or frozen_evaluation_manifests(ROOT)
    if not manifests:
        p.error("No evaluation manifests found; pass --against")
    if a.filter_output and len(a.inputs) != 1:
        p.error("--filter-output takes exactly one input file")
    evaluation = {shown(m): [text for _, text in read_manifest_rows(m)] for m in manifests}
    sentences = [s for group in evaluation.values() for s in group]
    results = {"evaluation_manifests": list(evaluation)}
    exact = 0
    # One pass over each input: large LM corpora take a while to read.
    for source in a.inputs:
        counts = text_overlap(sentences, iter_text(source), a.ngram, a.min_words)
        results[shown(source)] = counts
        exact += counts["exact_matches"]
        print(
            f"{shown(source)}: {counts['exact_matches']} evaluation sentences found "
            f"({counts['short_exact_matches']} shorter than {a.min_words} words not counted), "
            f"{counts['shared_ngram_rate']:.1%} of evaluation {counts['ngram_order']}-grams shared"
        )
    if a.filter_output:
        checker = EvaluationText(sentences, a.ngram)
        kept = dropped = 0
        with a.filter_output.open("w", encoding="utf-8") as target:
            for line in iter_text(a.inputs[0]):
                found = checker.line_overlap(line)
                if found == "exact" or (found == "ngram" and a.drop == "ngram"):
                    dropped += 1
                    continue
                target.write(line if line.endswith("\n") else line + "\n")
                kept += 1
        results["filtered"] = {"output": shown(a.filter_output), "kept": kept, "dropped": dropped}
        print(f"Wrote {kept} lines to {shown(a.filter_output)}; dropped {dropped}")
    if a.json:
        a.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    sys.exit(1 if exact else 0)


if __name__ == "__main__":
    main()
