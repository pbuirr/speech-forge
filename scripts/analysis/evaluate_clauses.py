"""Evaluate the clause rules (tense/aspect/mood/voice and frames) for English.

Two checks:

1. UD English-EWT test. Clause labels are compared with labels read off the
   gold FEATS (finite tense, perfect/progressive, passive Voice=Pass,
   imperative), and frame subjects with the enhanced dependencies (DEPS),
   which add the subjects shared through control (xcomp), coordination and
   relative clauses.
2. A hand-checked set of English clauses (data/eval/clauses_en.*) covering
   each construction the rules handle, scored field by field.

Each runs on gold trees. With --resources and --syntax (a local lexicon and a
trained English parser), it also runs on predicted POS, features and trees.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from linguaforge.core.annotation import Sentence, Token, from_conllu
from linguaforge.linguistics.clauses import analyze_clauses

COMMIT = "4a4d77f599ea53cc405f85d0cec4b2f14f81d42b"
TEST = "en_ewt-ud-test.conllu"
TEST_URL = f"https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/{COMMIT}/{TEST}"
TEST_SHA256 = "fa024f43dc5da3c5ac02563bc9bd0e974f46cbb1560823976a8f342a37dc494a"
FIELDS = ["finiteness", "tense", "aspect", "voice", "mood", "modal", "negated", "question"]
CORE = {"agent-like", "patient-like", "recipient", "subject"}


def fetch_test(path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(TEST_URL, timeout=60) as response:
            path.write_bytes(response.read())
    if sha256(path.read_bytes()).hexdigest() != TEST_SHA256:
        raise ValueError(f"{path} does not match the pinned EWT test file")
    return path


def enhanced_subjects(text: str) -> list[set[tuple[int, int]]]:
    """Per sentence, the (head, dependent) subject edges in the DEPS column."""
    sentences, current, seen = [], set(), False
    for line in text.splitlines():
        if not line.strip():
            if seen:
                sentences.append(current)
            current, seen = set(), False
            continue
        if line.startswith("#"):
            continue
        columns = line.split("\t")
        if "-" in columns[0] or "." in columns[0]:
            continue
        seen = True
        for item in columns[8].split("|"):
            head, _, relation = item.partition(":")
            if "." in head or head == "_" or not relation.startswith(("nsubj", "csubj")):
                continue
            if relation.endswith(":outer"):
                continue
            current.add((int(head), int(columns[0])))
    if seen:
        sentences.append(current)
    return sentences


def strip_features(sentence: Sentence) -> Sentence:
    tokens = [
        Token(t.id, t.form, lemma=t.lemma, upos=t.upos, head=t.head, deprel=t.deprel)
        for t in sentence.tokens
    ]
    return Sentence(tuple(tokens), sentence.text, sentence.language, sentence.sent_id)


class Predictor:
    """The app's own tagger, lexicon and parser over gold tokens."""

    def __init__(self, resources, syntax):
        from linguaforge.linguistics.dependency import load_dependency_models
        from linguaforge.linguistics.morphology import MorphologyEngine

        self.engine = MorphologyEngine()
        self.engine.load_resources(resources)
        load_dependency_models(self.engine, syntax)
        self.parser = self.engine.dependency_parsers["en"]
        self.source = dict(self.parser.source)

    def __call__(self, sentence: Sentence) -> Sentence:
        analyses = [
            a.to_dict()
            for a in self.engine.analyze_tokens([t.form for t in sentence.tokens], "en").analyses
        ]
        arcs = self.parser.parse(analyses)
        tokens = []
        for index, (analysis, arc) in enumerate(zip(analyses, arcs), 1):
            head = arc["head_token_index"]
            token = Token(index, sentence.tokens[index - 1].form)
            token = token.with_field("lemma", analysis.get("root"), "model")
            token = token.with_field("upos", analysis.get("pos"), "model")
            token = token.with_field("feats", dict(analysis.get("ud_features") or {}), "model")
            token = token.with_field("head", 0 if head is None else head + 1, "model")
            token = token.with_field("deprel", arc["relation"], "model")
            tokens.append(token)
        return Sentence(tuple(tokens), sentence.text, "en", sentence.sent_id)

    def features_only(self, sentence: Sentence) -> Sentence:
        """Gold tree, predicted lemma/POS/features."""
        predicted = self(sentence)
        tokens = [
            Token(
                g.id,
                g.form,
                lemma=p.lemma,
                upos=p.upos,
                feats=p.feats,
                head=g.head,
                deprel=g.deprel,
            )
            for g, p in zip(sentence.tokens, predicted.tokens)
        ]
        return Sentence(tuple(tokens), sentence.text, "en", sentence.sent_id)


# 1. EWT


def reference_labels(sentence: Sentence, predicate: int) -> dict:
    """Labels read straight off gold FEATS and lemmas for one clause."""
    tokens = {t.id: t for t in sentence.tokens}
    head = tokens[predicate]
    chain = sorted(
        (
            t
            for t in sentence.tokens
            if t.head == predicate and t.deprel in ("aux", "aux:pass", "cop")
        ),
        key=lambda t: t.id,
    )
    cop = [t for t in chain if t.deprel == "cop"]
    group = [t for t in chain if not cop or t.id <= cop[-1].id]
    if not cop:
        group = [t for t in group if t.id < predicate] + [head]
    first = group[0]
    feats = first.feats
    if first.lemma in ("will", "shall") and first.upos == "AUX":
        tense = "future"
    elif feats.get("Mood") == "Imp":
        tense = "imperative"
    elif first.upos == "AUX" and first.feats.get("VerbForm") == "Fin" and "Tense" not in feats:
        tense = "modal"
    elif feats.get("VerbForm") in ("Inf", "Ger", "Part"):
        tense = "non-finite"
    elif feats.get("Tense") == "Pres":
        tense = "present"
    elif feats.get("Tense") == "Past":
        tense = "past"
    else:
        tense = None
    perfect = progressive = False
    for current, following in zip(group, group[1:]):
        if current.lemma == "have" and current.deprel == "aux":
            perfect = True
        if current.lemma == "be" and current.deprel == "aux":
            ffeats = following.feats
            if ffeats.get("VerbForm") == "Ger" or (
                ffeats.get("VerbForm") == "Part" and ffeats.get("Tense") == "Pres"
            ):
                progressive = True
    aspect = (
        "perfect progressive"
        if perfect and progressive
        else "perfect"
        if perfect
        else "progressive"
        if progressive
        else "simple"
    )
    voice = "passive" if head.feats.get("Voice") == "Pass" else "active"
    return {"tense": tense, "aspect": aspect, "voice": voice}


def system_key(clause) -> dict:
    if clause.mood == "imperative":
        tense = "imperative"
    elif clause.finiteness != "finite":
        tense = "non-finite"
    elif clause.mood == "conditional" or clause.modal:
        tense = "modal"
    else:
        tense = clause.tense
    return {"tense": tense, "aspect": clause.aspect, "voice": clause.voice}


def subject_edges(clauses) -> tuple[set, set]:
    edges, added = set(), set()
    for clause in clauses:
        for argument in clause.arguments:
            if argument.relation.split(":")[0] not in ("nsubj", "csubj"):
                continue
            for token in [argument.token, *argument.conjuncts]:
                edge = (clause.predicate, token)
                edges.add(edge)
                if argument.via or token != argument.token:
                    added.add(edge)
    return edges, added


def prf(correct, predicted, gold):
    precision = correct / predicted if predicted else None
    recall = correct / gold if gold else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else None
    return {
        "correct": correct,
        "predicted": predicted,
        "gold": gold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def evaluate_ewt(gold_sentences, enhanced, transform=None):
    agreement = {name: Counter() for name in ("tense", "aspect", "voice")}
    confusions = {name: Counter() for name in agreement}
    clause_heads = Counter()
    edge_counts = Counter()
    by_type = {}
    for sentence, gold_edges in zip(gold_sentences, enhanced):
        gold_clauses = {c.predicate for c in analyze_clauses(sentence)}
        source = transform(sentence) if transform else sentence
        clauses = analyze_clauses(source)
        predicates = {c.predicate for c in clauses}
        clause_heads.update(
            gold=len(gold_clauses),
            predicted=len(predicates),
            matched=len(gold_clauses & predicates),
        )
        for clause in clauses:
            if clause.predicate not in gold_clauses:
                continue
            if clause.kind == "predicative" or any(
                "going to" in c or "shares auxiliaries" in c for c in clause.constructions
            ):
                clause_heads["not_comparable"] += 1
                continue
            reference = reference_labels(sentence, clause.predicate)
            mine = system_key(clause)
            for name in agreement:
                if reference[name] is None:
                    continue
                agreement[name].update(total=1, agree=reference[name] == mine[name])
                if reference[name] != mine[name]:
                    confusions[name][f"{reference[name]} -> {mine[name]}"] += 1
        edges, added = subject_edges(clauses)
        basic = {
            (t.head, t.id)
            for t in sentence.tokens
            if (t.deprel or "").split(":")[0] in ("nsubj", "csubj")
            and not (t.deprel or "").endswith(":outer")
        }
        gold_added = gold_edges - basic
        edge_counts.update(
            correct=len(edges & gold_edges),
            predicted=len(edges),
            gold=len(gold_edges),
            added_correct=len(added & gold_added),
            added_predicted=len(added),
            added_gold=len(gold_added),
        )
        tokens = {t.id: t for t in sentence.tokens}
        for edge in gold_added | added:
            relation = tokens[edge[0]].deprel or "?"
            kind = relation if relation in ("xcomp", "conj", "acl:relcl") else "other"
            dependent = tokens[edge[1]]
            if dependent.deprel == "conj" and (edge[0], dependent.head) in basic:
                kind = "coordinated subject"
            count = by_type.setdefault(kind, Counter())
            count.update(
                correct=edge in added and edge in gold_added,
                predicted=edge in added,
                gold=edge in gold_added,
            )
    return {
        "clause_heads": dict(clause_heads),
        "label_agreement": {
            name: {
                "clauses": count["total"],
                "agreement": count["agree"] / count["total"] if count["total"] else None,
                "top_disagreements": dict(confusions[name].most_common(6)),
            }
            for name, count in agreement.items()
        },
        "subjects_all": prf(edge_counts["correct"], edge_counts["predicted"], edge_counts["gold"]),
        "subjects_added_by_enhanced": prf(
            edge_counts["added_correct"], edge_counts["added_predicted"], edge_counts["added_gold"]
        ),
        "subjects_added_by_type": {
            kind: prf(c["correct"], c["predicted"], c["gold"])
            for kind, c in sorted(by_type.items())
        },
    }


# 2. Hand-checked set


def read_gold_labels(path: Path) -> dict:
    rows = {}
    lines = [
        line for line in path.read_text(encoding="utf-8").splitlines() if not line.startswith("#")
    ]
    header = lines[0].split("\t")
    for line in lines[1:]:
        if not line.strip():
            continue
        row = dict(zip(header, line.split("\t")))
        rows[(row["sent_id"], int(row["predicate"]))] = row
    return rows


def frame_string(clause) -> str:
    items = sorted(f"{a.function}={a.token}" for a in clause.arguments if a.function in CORE)
    return ";".join(items) or "-"


def clause_values(clause) -> dict:
    return {
        "finiteness": clause.finiteness,
        "tense": clause.tense or "-",
        "aspect": clause.aspect,
        "voice": clause.voice,
        "mood": clause.mood or "-",
        "modal": clause.modal or "-",
        "negated": str(int(clause.negated)),
        "question": str(int(clause.question)),
        "frame": frame_string(clause),
    }


def evaluate_gold_set(sentences, rows, transform=None, keep_errors=False):
    by_id = {s.sent_id: s for s in sentences}
    fields = Counter()
    exact = found = 0
    errors = []
    for (sent_id, predicate), row in rows.items():
        sentence = by_id[sent_id]
        source = transform(sentence) if transform else sentence
        clause = next((c for c in analyze_clauses(source) if c.predicate == predicate), None)
        if clause is None:
            errors.append({"sent_id": sent_id, "predicate": predicate, "error": "no clause"})
            continue
        found += 1
        values = clause_values(clause)
        wrong = {}
        for name in FIELDS + ["frame"]:
            if values[name] == row[name]:
                fields[name] += 1
            else:
                wrong[name] = {"expected": row[name], "got": values[name]}
        exact += not wrong
        if wrong:
            errors.append(
                {"sent_id": sent_id, "predicate": predicate, "form": row["form"], **wrong}
            )
    total = len(rows)
    report = {
        "clauses": total,
        "clause_found": found / total,
        "field_accuracy": {name: fields[name] / total for name in FIELDS + ["frame"]},
        "tam_all_fields_and_frame_correct": exact / total,
    }
    if keep_errors:
        report["errors"] = errors
    else:
        report["error_count"] = len(errors)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ewt-test", type=Path, default=Path("data/corpora/ud-ewt") / TEST)
    parser.add_argument("--gold-trees", type=Path, default=Path("data/eval/clauses_en.conllu"))
    parser.add_argument("--gold-labels", type=Path, default=Path("data/eval/clauses_en.tsv"))
    parser.add_argument("--resources", help="Directory with the English lexicon (en.json)")
    parser.add_argument("--syntax", help="Directory with a trained English parser (en.json)")
    parser.add_argument("--output", type=Path, default=Path("results/clauses_en.json"))
    args = parser.parse_args()

    predictor = Predictor(args.resources, args.syntax) if args.resources and args.syntax else None
    text = fetch_test(args.ewt_test).read_text(encoding="utf-8")
    ewt = [
        Sentence(s.tokens, s.text, "en", s.sent_id)
        for s in from_conllu(text, default_source="gold")
    ]
    enhanced = enhanced_subjects(text)
    if len(enhanced) != len(ewt):
        raise ValueError("DEPS reader and sentence reader disagree on sentence count")
    hand = [
        Sentence(s.tokens, s.text, "en", s.sent_id)
        for s in from_conllu(args.gold_trees.read_text(encoding="utf-8"), default_source="gold")
    ]
    rows = read_gold_labels(args.gold_labels)

    report = {
        "ewt_test": {
            "source": TEST_URL,
            "sha256": TEST_SHA256,
            "sentences": len(ewt),
            "gold_trees_gold_features": evaluate_ewt(ewt, enhanced),
            "gold_trees_no_features": evaluate_ewt(ewt, enhanced, strip_features),
        },
        "hand_checked": {
            "trees": str(args.gold_trees),
            "labels": str(args.gold_labels),
            "gold_trees_gold_features": evaluate_gold_set(hand, rows, keep_errors=True),
            "gold_trees_no_features": evaluate_gold_set(
                hand, rows, strip_features, keep_errors=True
            ),
        },
        "parser": None,
        "notes": (
            "Gold tokens and sentence boundaries throughout. The FEATS reference re-reads gold "
            "features with a few lines of independent code, so agreement with gold features "
            "mostly checks the chain rules; the no-features and predicted runs are the real "
            "test. 'be going to' clauses are left out of the EWT tense comparison because "
            "FEATS has no future. Subject edges are scored against EWT enhanced dependencies "
            "(nsubj*, csubj*, without :outer). The hand-checked set was written by the author "
            "together with the rules, so it shows coverage, not accuracy on unseen text."
        ),
    }
    if predictor:
        report["parser"] = {
            "source": predictor.source,
            "note": "The project's own transition parser and tagger, trained on EWT train.",
        }
        report["ewt_test"]["gold_trees_predicted_features"] = evaluate_ewt(
            ewt, enhanced, predictor.features_only
        )
        report["ewt_test"]["predicted_trees_predicted_features"] = evaluate_ewt(
            ewt, enhanced, predictor
        )
        report["hand_checked"]["predicted_trees_predicted_features"] = evaluate_gold_set(
            hand, rows, predictor, keep_errors=True
        )
    else:
        report["parser"] = "No local English parser given; predicted-parse runs skipped."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    summary = {
        "ewt": {
            k: {
                "tense": v["label_agreement"]["tense"]["agreement"],
                "aspect": v["label_agreement"]["aspect"]["agreement"],
                "voice": v["label_agreement"]["voice"]["agreement"],
                "subjects_f1": v["subjects_all"]["f1"],
                "added_subjects_f1": v["subjects_added_by_enhanced"]["f1"],
            }
            for k, v in report["ewt_test"].items()
            if isinstance(v, dict)
        },
        "hand": {
            k: v["tam_all_fields_and_frame_correct"]
            for k, v in report["hand_checked"].items()
            if isinstance(v, dict)
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
