"""Train and evaluate the Spanish inflection model on UniMorph.

Downloads the pinned UniMorph Spanish file (checked against its checksum),
splits the verbs by lemma (80/10/10 by hash, so test verbs are never seen in
training), trains one averaged perceptron per paradigm cell, fits the
softmax temperature on dev and reports on test. It also compares the model
and the UniMorph data with the verified tables in conjugation.py.

    python scripts/analysis/train_inflection.py
    python scripts/analysis/train_inflection.py --input path/to/spa --epochs 8
"""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from linguaforge.linguistics import conjugation
from linguaforge.linguistics.inflection import (
    GERUND_TAG,
    PARTICIPLE_TAG,
    TENSE_TAGS,
    InflectionModel,
    lemma_split,
    paradigm_slots,
    read_unimorph,
)

COMMIT = "b9655efb0e5ce0f99809badaa7f4e93017ab8430"
SOURCE = f"https://github.com/unimorph/spa/tree/{COMMIT}"
RAW = f"https://raw.githubusercontent.com/unimorph/spa/{COMMIT}/"
CHECKSUMS = {"spa": "7a165d4b44eb078d23964f3eee3813f5140c5df0ffab0143c806c562e67f8771"}
LICENSE = "CC-BY-SA-3.0"
LICENSE_NOTE = """UniMorph Spanish (https://github.com/unimorph/spa), commit {commit}

License: Creative Commons Attribution-ShareAlike 3.0
https://creativecommons.org/licenses/by-sa/3.0/

The paradigms come from English Wiktionary. Cite the UniMorph project:
Batsuren et al. (2022), UniMorph 4.0: Universal Morphology. LREC 2022.

The data file and the model trained from it are not committed. Rebuild them
with scripts/analysis/train_inflection.py. A shared model must carry the
same license.
"""
FLAG_BELOW = 0.9


def fetch(download_dir: Path) -> Path:
    download_dir.mkdir(parents=True, exist_ok=True)
    for name in ["README.md", "spa"]:
        path = download_dir / name
        if not path.exists():
            with urlopen(RAW + name, timeout=300) as response:
                raw = response.read()
            if name in CHECKSUMS and sha256(raw).hexdigest() != CHECKSUMS[name]:
                raise ValueError(f"Checksum mismatch for {name}")
            path.write_bytes(raw)
        if name in CHECKSUMS and sha256(path.read_bytes()).hexdigest() != CHECKSUMS[name]:
            raise ValueError(f"Cached {name} does not match the pinned dataset")
    return download_dir / "spa"


def tense_of(tag: str) -> str:
    if tag == GERUND_TAG:
        return "gerund"
    if tag == PARTICIPLE_TAG:
        return "participle"
    for tense, tags in paradigm_slots().items():
        if tag in tags:
            return tense
    return "other"


def evaluate(model, paradigms, threshold=FLAG_BELOW, baseline=False):
    """Exact-match accuracy per cell, per tense and per whole paradigm."""
    by_tense = defaultdict(lambda: [0, 0])
    above, below = [0, 0], [0, 0]
    full = 0
    base_full = model_full_same = model_same = 0
    base_by_tense = defaultdict(lambda: [0, 0])
    errors = []
    for lemma in sorted(paradigms):
        cells = paradigms[lemma]
        predicted = model.predict(lemma, list(cells))
        rules = rule_paradigm(lemma) if baseline else {}
        all_right = True
        base_right = model_right_same = True
        for tag, gold in cells.items():
            form, p = predicted[tag]
            ok = form == gold
            all_right &= ok
            tense = tense_of(tag)
            by_tense[tense][0] += ok
            by_tense[tense][1] += 1
            bucket = above if p >= threshold else below
            bucket[0] += ok
            bucket[1] += 1
            if not ok and len(errors) < 40:
                errors.append({"lemma": lemma, "cell": tag, "gold": gold, "predicted": form})
            if tag in rules:
                base_by_tense[tense][0] += rules[tag] == gold
                base_by_tense[tense][1] += 1
                base_right &= rules[tag] == gold
                model_right_same &= ok
                model_same += ok
        full += all_right
        if rules:
            base_full += base_right
            model_full_same += model_right_same
    cells_right = sum(v[0] for v in by_tense.values())
    cells_total = sum(v[1] for v in by_tense.values())
    out = {
        "lemmas": len(paradigms),
        "cells": cells_total,
        "cell_accuracy": round(cells_right / max(cells_total, 1), 4),
        "paradigm_accuracy": round(full / max(len(paradigms), 1), 4),
        "per_tense": {t: round(r / n, 4) for t, (r, n) in sorted(by_tense.items())},
        "confidence": {
            "threshold": threshold,
            "share_flagged": round(below[1] / max(cells_total, 1), 4),
            "accuracy_above": round(above[0] / max(above[1], 1), 4),
            "accuracy_flagged": round(below[0] / max(below[1], 1), 4),
        },
        "sample_errors": errors[:20],
    }
    if baseline:
        with_rules = sum(1 for lemma in paradigms if lemma.endswith(("ar", "er", "ir")))
        right = sum(v[0] for v in base_by_tense.values())
        total = sum(v[1] for v in base_by_tense.values())
        out["rule_baseline"] = {
            "note": "Regular-pattern generator used before the model, on the same cells",
            "cells": total,
            "cell_accuracy": round(right / max(total, 1), 4),
            "model_cell_accuracy": round(model_same / max(total, 1), 4),
            "lemmas": with_rules,
            "paradigm_accuracy": round(base_full / max(with_rules, 1), 4),
            "model_paradigm_accuracy": round(model_full_same / max(with_rules, 1), 4),
            "per_tense": {t: round(r / n, 4) for t, (r, n) in sorted(base_by_tense.items())},
        }
    return out


def rule_paradigm(lemma: str) -> dict[str, str]:
    """The old regular-pattern prediction in UniMorph tags (where it applies)."""
    if not lemma.endswith(("ar", "er", "ir")):
        return {}
    g = conjugation._generate(lemma)
    out = {GERUND_TAG: g["gerund"], PARTICIPLE_TAG: g["participle"]}
    slots = paradigm_slots()
    for tense, forms in g["tenses"].items():
        for tag, form in zip(slots[tense], forms):
            out[tag] = form
    return out


def verified_tags(infinitive: str) -> dict[str, str]:
    table = conjugation.conjugate(infinitive)
    out = {GERUND_TAG: table.gerund_es, PARTICIPLE_TAG: table.participle_es}
    for tense, tags in paradigm_slots().items():
        for tag, form in zip(tags, table.tenses[tense]):
            if tag:
                out[tag] = form
    return out


def compare_verified(model, paradigms, train_lemmas):
    """Agreement of the verified tables with UniMorph and with the model."""
    data_agree = data_total = 0
    model_agree = model_total = 0
    unseen_agree = unseen_total = 0
    data_diffs, model_diffs = [], []
    verbs = [v for v in conjugation.known_verbs() if v in paradigms]
    for verb in verbs:
        ours = verified_tags(verb)
        predicted = model.predict(verb, list(ours))
        for tag, form in ours.items():
            gold = paradigms[verb].get(tag)
            if gold is not None:
                data_total += 1
                data_agree += gold == form
                if gold != form:
                    data_diffs.append(
                        {"verb": verb, "cell": tag, "verified": form, "unimorph": gold}
                    )
            guess = predicted[tag][0]
            model_total += 1
            model_agree += guess == form
            if verb not in train_lemmas:
                unseen_total += 1
                unseen_agree += guess == form
            if guess != form:
                model_diffs.append({"verb": verb, "cell": tag, "verified": form, "model": guess})
    return {
        "verified_verbs": len(conjugation.known_verbs()),
        "verified_verbs_in_unimorph": len(verbs),
        "unimorph_agreement": round(data_agree / max(data_total, 1), 4),
        "unimorph_cells_compared": data_total,
        "unimorph_disagreements": data_diffs,
        "model_agreement": round(model_agree / max(model_total, 1), 4),
        "model_agreement_on_verbs_not_in_training": round(unseen_agree / max(unseen_total, 1), 4),
        "verbs_not_in_training": len([v for v in verbs if v not in train_lemmas]),
        "model_disagreements": model_diffs[:60],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Use this UniMorph file instead of downloading")
    parser.add_argument("--download-dir", type=Path, default=Path("data/corpora/unimorph-spa"))
    parser.add_argument("--output", type=Path, default=conjugation.DEFAULT_MODEL_PATH)
    parser.add_argument("--report", type=Path, default=Path("results/inflection_es.json"))
    parser.add_argument("--license-dir", type=Path, default=Path("data/linguistics"))
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()

    path = args.input or fetch(args.download_dir)
    if args.input is None:
        args.license_dir.mkdir(parents=True, exist_ok=True)
        readme = (args.download_dir / "README.md").read_bytes()
        (args.license_dir / "UniMorph_spa.README.md").write_bytes(readme)
        (args.license_dir / "UniMorph_spa.LICENSE.txt").write_text(
            LICENSE_NOTE.format(commit=COMMIT), encoding="utf-8"
        )
    paradigms = read_unimorph(path)
    split = defaultdict(dict)
    for lemma, cells in paradigms.items():
        split[lemma_split(lemma)][lemma] = cells
    start = time.time()
    model = InflectionModel.train(split["train"], epochs=args.epochs)
    seconds = round(time.time() - start, 1)
    temperature = model.fit_temperature(split["dev"])
    model.meta.update(
        {
            "source": SOURCE,
            "license": LICENSE,
            "data_sha256": sha256(Path(path).read_bytes()).hexdigest(),
            "temperature": temperature,
            "flag_below": FLAG_BELOW,
            "split": "lemma hash: 80% train, 10% dev, 10% test",
        }
    )
    model.save(args.output)
    report = {
        "task": "Spanish verb inflection: infinitive + UniMorph feature bundle -> form",
        "data": {
            "source": SOURCE,
            "license": LICENSE,
            "sha256": model.meta["data_sha256"],
            "lemmas": {name: len(rows) for name, rows in sorted(split.items())},
            "cells_per_lemma": len(TENSE_TAGS) * 6 + 5 + 2,
            "note": "First listed form per cell (tú, not vos). Clitic and negative-imperative "
            "forms are left out.",
        },
        "model": {
            "type": "averaged perceptron per cell over edit classes",
            "epochs": args.epochs,
            "training_seconds": seconds,
            "temperature": temperature,
            "edit_classes": sum(len(c.classes) for c in model.cells.values()),
        },
        "dev": evaluate(model, split["dev"]),
        "test": evaluate(model, split["test"], baseline=True),
        "verified_tables": compare_verified(model, paradigms, set(split["train"])),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "model": str(args.output),
        "report": str(args.report),
        "test_cell_accuracy": report["test"]["cell_accuracy"],
        "test_paradigm_accuracy": report["test"]["paradigm_accuracy"],
        "rule_baseline": report["test"]["rule_baseline"]["cell_accuracy"],
        "verified_agreement": report["verified_tables"]["model_agreement"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
