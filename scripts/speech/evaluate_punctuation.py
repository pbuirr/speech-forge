"""Score the capitals-and-punctuation model on FLEURS sentences it never saw.

    python scripts/speech/evaluate_punctuation.py --language en \\
        --checkpoint data/training/punctuation_en/best.pt --output results/punctuation_en_fleurs.json
    python scripts/speech/evaluate_punctuation.py --language en \\
        --checkpoint checkpoints/punctuation_en.pt --raw data/testsets/earnings22/raw/test.tsv \\
        --output results/punctuation_en_earnings22.json

FLEURS keeps the written form of every sentence it reads aloud (Wikipedia-style
sentences), and prepare_punctuation_data.py left them out of training, so this
is an outside test. Each sentence is turned into what the recogniser would
write (lowercase words, numbers as words), formatted again, and compared word
by word. The report also lists example outputs, with numbers written as digits.

--raw scores another set's original transcripts instead (a TSV of audio
path and written text, as prepare_extra_tests.py writes in raw/). It also
reports how often the numbers come out as written: every token with a digit
("$25", "3:30", "2024,") in the formatted text against those in the original.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/speech"))
import torch  # noqa: E402
from prepare_punctuation_data import FLEURS, spoken  # noqa: E402
from train_punctuation import score  # noqa: E402

from linguaforge.speech.itn import to_written  # noqa: E402
from linguaforge.speech.punctuation import Punctuator, label_sentence  # noqa: E402


def fleurs_examples(language: str, splits: list[str]) -> tuple[list[dict], list[str], int]:
    examples, written, dropped = [], [], 0
    seen = set()
    for folder in FLEURS[language]:
        for split in splits:
            path = ROOT / folder / f"{split}.tsv"
            if not path.exists():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                fields = line.split("\t")
                if len(fields) < 3 or fields[2] in seen:
                    continue
                seen.add(fields[2])
                text = spoken(fields[2], language)
                example = label_sentence(text) if text else None
                if example is None:
                    dropped += 1
                    continue
                examples.append({"w": example.words, "c": example.cases, "m": example.marks})
                written.append(fields[2])
    return examples, written, dropped


def raw_examples(paths: list[Path], language: str) -> tuple[list[dict], list[str], int]:
    examples, written, dropped = [], [], 0
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if "\t" not in line:
                continue
            original = line.split("\t", 1)[1].strip()
            text = spoken(original, language)
            example = label_sentence(text) if text else None
            if example is None:
                dropped += 1
                continue
            examples.append({"w": example.words, "c": example.cases, "m": example.marks})
            written.append(original)
    return examples, written, dropped


NUMBER = re.compile(r"[$€£]?\d[\d,.:]*\d%?|[$€£]?\d%?")


def numbers(text: str) -> list[str]:
    # Thousands commas are a style choice ("2712" and "2,712" both count).
    return [n.rstrip(".,:").replace(",", "") for n in NUMBER.findall(text)]


def number_scores(pairs: list[tuple[str, str]]) -> dict:
    """Digit tokens in the formatted text against the original, on sentences that have any."""
    tp = fp = fn = exact = sentences = 0
    for original, formatted in pairs:
        gold, guess = Counter(numbers(original)), Counter(numbers(formatted))
        if not gold and not guess:
            continue
        sentences += 1
        hit = sum((gold & guess).values())
        tp, fp, fn = tp + hit, fp + sum(guess.values()) - hit, fn + sum(gold.values()) - hit
        exact += int(gold == guess)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "sentences_with_numbers": sentences,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "sentences_all_numbers_right": round(exact / sentences, 4) if sentences else None,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--language", choices=("en", "es"), required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--splits", nargs="+", default=["dev", "test"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--examples", type=int, default=25)
    p.add_argument("--raw", type=Path, nargs="+", help="Score these written transcripts instead")
    a = p.parse_args()
    punctuator = Punctuator.load(a.checkpoint)
    if a.raw:
        examples, written, dropped = raw_examples(a.raw, a.language)
    else:
        examples, written, dropped = fleurs_examples(a.language, a.splits)
    if not examples:
        raise SystemExit("No sentences found")
    report = score(punctuator.model, punctuator.vocab, examples, torch.device("cpu"))
    formatted = [to_written(punctuator.format(" ".join(e["w"])), a.language) for e in examples]
    samples = [
        {"original": o, "heard": " ".join(e["w"]), "formatted": f}
        for e, o, f in list(zip(examples, written, formatted))[: a.examples]
    ]
    result = {
        "language": a.language,
        "checkpoint": a.checkpoint.name,
        "source": [
            str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name
            for path in a.raw
        ]
        if a.raw
        else {"fleurs_splits": a.splits},
        "sentences": len(examples),
        "dropped_unlabelable": dropped,
        "scores": report,
        "numbers": number_scores(list(zip(written, formatted))),
        "examples": samples,
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "examples"}))


if __name__ == "__main__":
    main()
