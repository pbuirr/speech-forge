"""Score the capitals-and-punctuation model on FLEURS sentences it never saw.

    python scripts/speech/evaluate_punctuation.py --language en \\
        --checkpoint data/training/punctuation_en/best.pt --output results/punctuation_en_fleurs.json

FLEURS keeps the written form of every sentence it reads aloud (Wikipedia-style
sentences), and prepare_punctuation_data.py left them out of training, so this
is an outside test. Each sentence is turned into what the recogniser would
write (lowercase words, numbers as words), formatted again, and compared word
by word. The report also lists example outputs, with numbers written as digits.
"""

import argparse
import json
from pathlib import Path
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


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--language", choices=("en", "es"), required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--splits", nargs="+", default=["dev", "test"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--examples", type=int, default=25)
    a = p.parse_args()
    punctuator = Punctuator.load(a.checkpoint)
    examples, written, dropped = fleurs_examples(a.language, a.splits)
    if not examples:
        raise SystemExit("No FLEURS sentences found")
    report = score(punctuator.model, punctuator.vocab, examples, torch.device("cpu"))
    samples = []
    for e, original in list(zip(examples, written))[: a.examples]:
        formatted = punctuator.format(" ".join(e["w"]))
        samples.append(
            {
                "original": original,
                "heard": " ".join(e["w"]),
                "formatted": to_written(formatted, a.language),
            }
        )
    result = {
        "language": a.language,
        "checkpoint": a.checkpoint.name,
        "fleurs_splits": a.splits,
        "sentences": len(examples),
        "dropped_unlabelable": dropped,
        "scores": report,
        "examples": samples,
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "examples"}))


if __name__ == "__main__":
    main()
