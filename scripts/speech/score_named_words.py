"""Score names, places and number words separately from the rest.

Word error rate counts a wrong "the" the same as a wrong "Lincoln", but for
translation the name matters far more. This script takes a saved evaluation
report (evaluate_speech_decoding.py) and the cased source transcripts, tags
each reference word, and reports how often each kind of word was misheard.

Tagging uses only the cased transcript, with no outside name list:
  name    a capitalised word inside a sentence, or a capitalised first word
          that the transcripts also capitalise mid-sentence elsewhere and never
          write in lower case ("Paris ..." counts if "... in Paris" occurs);
          other first words are not counted as names, so the rate errs low;
          "I" is not a name
  number  a spelled-out number word ("three", "hundred")
  other   everything else

A tagged word counts as an error when the alignment substitutes or deletes it.
Rows whose cased words don't line up one-to-one with the reference are
skipped and counted, never guessed.

--write-bias-lists also writes a per-clip name list for the decoder's bias
test (evaluate_speech_decoding.py --bias-lists): each clip's own names hidden
among names from other clips, to the given total, so a gain must come from
picking the right name and not from boosting every listed word. With
--decoys-only the clip's own names are left out, which measures how much a
list hurts when it holds none of the spoken names.

Usage:
  python scripts/speech/score_named_words.py --report results/x_rw_fleurs.json \\
      --cased-tsv data/speech_realworld/raw/fleurs/test.tsv --output results/x_names.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from linguaforge.speech.evaluate import align_units  # noqa: E402
from linguaforge.speech.tokenizer import normalize_text  # noqa: E402

NUMBER_WORDS = set(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty "
    "sixty seventy eighty ninety hundred thousand million billion first second third "
    "fourth fifth sixth seventh eighth ninth tenth".split()
)
SENTENCE_END = (".", "!", "?", ":", ";", '"', "\u201d")


def read_cased(path: Path) -> dict[str, str]:
    """FLEURS-style TSV: id, audio file name, cased transcript, ... -> {file name: text}."""
    out = {}
    with open(path, encoding="utf-8", newline="") as f:
        for fields in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(fields) >= 3:
                out[fields[1]] = fields[2]
    return out


def _tokens(cased: str, normalization: str = "english"):
    """(normalised pieces, capitalised, sentence start) for each written token."""
    sentence_start = True
    for token in cased.split():
        word = token.strip("\"'()[]\u201c\u201d")
        pieces = normalize_text(token, normalization).split()
        yield pieces, bool(word) and word[0].isupper(), sentence_start
        if pieces:
            sentence_start = token.endswith(SENTENCE_END)


def name_vocabulary(texts, normalization: str = "english") -> set[str]:
    """Words capitalised mid-sentence somewhere and never written in lower case."""
    capitalised, lower = set(), set()
    for text in texts:
        for pieces, capital, start in _tokens(text, normalization):
            if not capital:
                lower.update(pieces)
            elif not start:
                capitalised.update(pieces)
    return capitalised - lower - {"i"}


def tag_words(cased: str, names: set[str], normalization: str = "english"):
    """Normalised words of one transcript, each with a tag (name/number/other)."""
    tagged = []
    for pieces, capital, start in _tokens(cased, normalization):
        for piece in pieces:
            if piece in NUMBER_WORDS:
                tag = "number"
            elif capital and piece != "i" and (not start or piece in names):
                tag = "name"
            else:
                tag = "other"
            tagged.append((piece, tag))
    return tagged


def score_rows(rows, cased_by_file, normalization="english"):
    names = name_vocabulary(cased_by_file.values(), normalization)
    totals = Counter()
    errors = Counter()
    misheard = Counter()
    skipped = Counter()
    for row in rows:
        cased = cased_by_file.get(Path(row["file"]).name)
        if cased is None:
            skipped["no_cased_transcript"] += 1
            continue
        tagged = tag_words(cased, names, normalization)
        reference = row["reference"].split()
        if [w for w, _ in tagged] != reference:
            skipped["words_do_not_line_up"] += 1
            continue
        position = 0
        for ref_word, hyp_word in align_units(reference, row["hypothesis"].split()):
            if ref_word is None:
                continue  # insertion: belongs to no reference word
            tag = tagged[position][1]
            position += 1
            totals[tag] += 1
            if hyp_word != ref_word:
                errors[tag] += 1
                if tag == "name":
                    misheard[(ref_word, hyp_word or "")] += 1
    rates = {
        tag: {
            "words": totals[tag],
            "errors": errors[tag],
            "error_rate": errors[tag] / totals[tag] if totals[tag] else None,
        }
        for tag in ("name", "number", "other")
    }
    other = rates["other"]["error_rate"]
    for tag in ("name", "number"):
        rate = rates[tag]["error_rate"]
        rates[tag]["times_other"] = rate / other if rate is not None and other else None
    return {
        "by_tag": rates,
        "rows_scored": len(rows) - sum(skipped.values()),
        "rows_skipped": dict(skipped),
        "misheard_names": [
            {"reference": r, "hypothesis": h, "count": n} for (r, h), n in misheard.most_common(60)
        ],
    }


def bias_lists(rows, cased_by_file, total=100, decoys_only=False, seed=13, normalization="english"):
    """{audio file name: sorted words}: the clip's names plus decoys from other clips."""
    names = name_vocabulary(cased_by_file.values(), normalization)
    own = {}
    for row in rows:
        name = Path(row["file"]).name
        cased = cased_by_file.get(name)
        if cased is not None:
            own[name] = sorted(
                {w for w, t in tag_words(cased, names, normalization) if t == "name"}
            )
    pool = sorted({w for words in own.values() for w in words})
    rng = random.Random(seed)
    out = {}
    for name, words in sorted(own.items()):
        keep = [] if decoys_only else words
        decoys = [w for w in pool if w not in words]
        rng.shuffle(decoys)
        out[name] = sorted(keep + decoys[: max(0, total - len(keep))])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--cased-tsv", type=Path, required=True)
    p.add_argument("--mode", help="Decoding mode in the report (default: every mode)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--write-bias-lists", type=Path, help="Also write per-clip name lists here")
    p.add_argument("--list-size", type=int, default=100)
    p.add_argument("--decoys-only", action="store_true")
    a = p.parse_args()
    report = json.loads(a.report.read_text(encoding="utf-8"))
    cased = read_cased(a.cased_tsv)
    modes = [a.mode] if a.mode else list(report["metrics"])
    result = {
        "report": a.report.name,
        "content_sha256": report.get("content_sha256"),
        "tagging": "capitalisation in the cased transcripts plus spelled-out number words; "
        "no outside name list",
        "modes": {},
    }
    for mode in modes:
        scored = score_rows(report["metrics"][mode]["rows"], cased)
        scored["wer"] = report["metrics"][mode]["wer"]
        result["modes"][mode] = scored
        summary = {t: v["error_rate"] for t, v in scored["by_tag"].items()}
        print(mode, json.dumps(summary), scored["rows_skipped"], flush=True)
    a.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if a.write_bias_lists:
        rows = report["metrics"][modes[0]]["rows"]
        lists = bias_lists(rows, cased, a.list_size, a.decoys_only)
        a.write_bias_lists.write_text(json.dumps(lists, indent=1), encoding="utf-8")
        print("bias lists:", len(lists), "clips", flush=True)


if __name__ == "__main__":
    main()
