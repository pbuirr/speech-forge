"""Learned Spanish verb inflection from UniMorph paradigms.

Each inflected form is described as an edit of the infinitive: an optional
stem-vowel rewrite at the last vowel of the stem (e->ie, o->ue, e->i, ...),
then strip a string from the end and append a suffix. For example

    pensar -> pienso    rewrite e->ie, strip "ar", append "o"
    buscar -> busqué    no rewrite, strip "car", append "qué"
    tener  -> tuve      no rewrite, strip "ener", append "uve"

Spelling changes at the end of the stem fall out of the strip/append part.
Truly irregular forms become rare classes that only fit lemmas with the same
ending (tener, obtener, mantener share "ener" -> "uve").

For every paradigm cell (a UniMorph feature bundle such as V;IND;PRS;1;SG)
an averaged perceptron picks the edit class from character features of the
infinitive. Only classes that can apply to the lemma are scored. Scores are
turned into probabilities with a softmax whose temperature is fitted on
held-out lemmas, so each predicted cell carries a confidence.

Data: UniMorph Spanish (github.com/unimorph/spa), CC BY-SA 3.0. Lemmas are
split into train/dev/test by a hash of the lemma, so the test set measures
how the model does on verbs it has never seen.
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

PERSON_TAGS = ["1;SG", "2;SG;INFM", "3;SG", "1;PL", "2;PL", "3;PL"]

# Tense key (as used in conjugation.py) -> UniMorph prefix for the six persons.
TENSE_TAGS = {
    "present": "V;IND;PRS",
    "preterite": "V;IND;PST;PFV",
    "imperfect": "V;IND;PST;IPFV",
    "future": "V;IND;FUT",
    "conditional": "V;COND",
    "subjunctive": "V;SBJV;PRS",
    "imperfect_subjunctive": "V;SBJV;PST;LGSPEC1",
    "imperfect_subjunctive_se": "V;SBJV;PST;LGSPEC2",
}

# Affirmative imperative in the same six-person layout. There is no yo form.
IMPERATIVE_TAGS = [
    None,
    "V;POS;IMP;2;SG;INFM",
    "V;POS;IMP;2;SG;FORM",
    "V;POS;IMP;1;PL",
    "V;POS;IMP;2;PL;INFM",
    "V;POS;IMP;2;PL;FORM",
]
GERUND_TAG = "V;V.CVB;PRS"
PARTICIPLE_TAG = "V;V.PTCP;PST;MASC;SG"


def paradigm_slots() -> dict[str, list[str | None]]:
    """Tense key -> the six UniMorph tags in person order."""
    slots = {t: [f"{p};{person}" for person in PERSON_TAGS] for t, p in TENSE_TAGS.items()}
    slots["imperative"] = list(IMPERATIVE_TAGS)
    return slots


def all_tags() -> list[str]:
    tags = [t for forms in paradigm_slots().values() for t in forms if t]
    return tags + [GERUND_TAG, PARTICIPLE_TAG]


#  Data


def read_unimorph(path, tags=None) -> dict[str, dict[str, str]]:
    """Read a UniMorph file into {lemma: {tag: form}} for single-word verbs.

    Wiktionary lists the tú form before the vos form (hablas, hablás), so the
    first form for a tag is kept.
    """
    wanted = set(tags or all_tags())
    paradigms: dict[str, dict[str, str]] = defaultdict(dict)
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 3:
                continue
            lemma, form, tag = parts
            if tag not in wanted or " " in lemma or " " in form:
                continue
            paradigms[lemma].setdefault(tag, form)
    return dict(paradigms)


def lemma_split(lemma: str) -> str:
    """Deterministic 80/10/10 split by lemma."""
    bucket = int(sha256(lemma.encode("utf-8")).hexdigest()[:8], 16) % 10
    return "test" if bucket == 0 else "dev" if bucket == 1 else "train"


#  Edit classes

# Stem-vowel rewrites, applied at the last matching vowel of the stem.
REWRITES = [
    ("e", "ie"),  # pensar -> pienso
    ("o", "ue"),  # contar -> cuento
    ("e", "i"),  # pedir -> pido, sentir -> sintió
    ("o", "u"),  # dormir -> durmió
    ("u", "ue"),  # jugar -> juego
    ("i", "ie"),  # adquirir -> adquiero
    ("i", "í"),  # enviar -> envío
    ("u", "ú"),  # continuar -> continúo
]

EditClass = tuple[int, str, str]  # (rewrite index or -1, stripped end, appended suffix)


def _stem_end(lemma: str) -> int:
    return len(lemma) - 2


def apply_rewrite(lemma: str, rewrite: int) -> str | None:
    if rewrite < 0:
        return lemma
    old, new = REWRITES[rewrite]
    i = lemma.rfind(old, 0, _stem_end(lemma))
    return None if i < 0 else lemma[:i] + new + lemma[i + 1 :]


def edit_class(lemma: str, form: str) -> EditClass:
    """The cheapest edit class that turns lemma into form."""
    best = None
    for rewrite in range(-1, len(REWRITES)):
        base = apply_rewrite(lemma, rewrite)
        if base is None:
            continue
        n = 0
        while n < min(len(base), len(form)) and base[n] == form[n]:
            n += 1
        if rewrite >= 0:
            # The rewrite must sit inside the kept prefix, or it explains nothing.
            old, new = REWRITES[rewrite]
            pos = lemma.rfind(old, 0, _stem_end(lemma))
            if pos + len(new) > n:
                continue
        cost = (len(base) - n) + (len(form) - n)
        if best is None or cost < best[0]:
            best = (cost, (rewrite, base[n:], form[n:]))
    return best[1]


def apply_class(lemma: str, cls: EditClass) -> str | None:
    rewrite, strip, suffix = cls
    base = apply_rewrite(lemma, rewrite)
    if base is None or not base.endswith(strip):
        return None
    return base[: len(base) - len(strip)] + suffix


#  Features

_VOWELS = "aeiouáéíóúü"


def lemma_features(lemma: str) -> list[str]:
    feats = ["bias", "end=" + lemma[-2:]]
    for n in range(1, 8):
        if n <= len(lemma):
            feats.append(f"s{n}={lemma[-n:]}")
    stem = lemma[:-2]
    i = len(stem) - 1
    while i >= 0 and stem[i] not in _VOWELS:
        i -= 1
    if i >= 0:
        j = i
        while j > 0 and stem[j - 1] in _VOWELS:
            j -= 1
        feats.append("nuc=" + stem[j : i + 1])
        feats.append("rime=" + stem[j:] + "|" + lemma[-2:])
        feats.append("onset=" + stem[max(0, j - 2) : j] + "|" + stem[j : i + 1])
    else:
        feats.append("nuc=none")
    vowels = sum(ch in _VOWELS for ch in lemma)
    feats.append(f"syll={min(vowels, 5)}")
    feats.append("p2=" + lemma[:2])
    return feats


#  Averaged perceptron for one paradigm cell


class _CellModel:
    def __init__(self):
        self.classes: list[EditClass] = []
        self.index: dict[EditClass, int] = {}
        self.by_key: dict[tuple[int, str], list[int]] = defaultdict(list)
        self.weights: dict[str, dict[int, float]] = {}

    def class_id(self, cls: EditClass) -> int:
        if cls not in self.index:
            self.index[cls] = len(self.classes)
            self.classes.append(cls)
            self.by_key[(cls[0], cls[1])].append(self.index[cls])
        return self.index[cls]

    def candidates(self, lemma: str) -> list[int]:
        out = []
        for rewrite in range(-1, len(REWRITES)):
            base = apply_rewrite(lemma, rewrite)
            if base is None:
                continue
            for k in range(len(base) + 1):
                ids = self.by_key.get((rewrite, base[len(base) - k :]))
                if ids:
                    out.extend(ids)
        return out

    def scores(self, feats: list[str], candidates: list[int]) -> dict[int, float]:
        scores = dict.fromkeys(candidates, 0.0)
        for f in feats:
            row = self.weights.get(f)
            if row:
                for c, w in row.items():
                    if c in scores:
                        scores[c] += w
        return scores


MIN_SHARED = 3  # shortest shared ending that counts as an analogy


class SuffixIndex:
    """Find the training verbs that share the longest ending with a lemma.

    Spanish stem changes and irregular stems are mostly inherited through
    the root: recontar goes like descontar, obtener like mantener. The
    nearest neighbours by shared ending give the classifier that analogy.
    """

    def __init__(self, lemmas):
        self.lemmas = set(lemmas)
        self.by_suffix: dict[str, list[str]] = defaultdict(list)
        for lemma in sorted(self.lemmas):
            for k in range(MIN_SHARED, len(lemma) + 1):
                self.by_suffix[lemma[-k:]].append(lemma)

    def neighbours(self, lemma: str) -> tuple[list[str], int]:
        for k in range(len(lemma), MIN_SHARED - 1, -1):
            found = [x for x in self.by_suffix.get(lemma[-k:], ()) if x != lemma]
            if found:
                return found, k
        return [], 0


def _analogy(lemma: str, index: SuffixIndex, lexicon) -> dict:
    """Per cell: the most common class among the neighbours and how sure."""
    found, k = index.neighbours(lemma)
    if not found:
        return {}
    votes: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for other in found:
        for tag, cid in lexicon[other].items():
            votes[tag][cid] += 1
    whole = any(len(x) == k for x in found)
    out = {}
    for tag, counts in votes.items():
        cid = max(counts, key=lambda c: (counts[c], -c))
        share = counts[cid] / sum(counts.values())
        out[tag] = (cid, k, share, whole)
    return out


def _cell_features(lemma: str, tag: str, analogy: dict) -> list[str]:
    feats = lemma_features(lemma)
    hit = analogy.get(tag)
    if hit is not None:
        cid, k, share, whole = hit
        sure = "all" if share == 1 else "most" if share >= 0.5 else "some"
        feats.append(f"nn={cid}")
        feats.append(f"nn={cid}|k={min(k, 7)}")
        feats.append(f"nn={cid}|{sure}")
        if whole:
            feats.append(f"nn={cid}|base")
    return feats


def _train_cell(model: _CellModel, examples, epochs: int, seed: int) -> None:
    """examples: list of (features, gold class id). Averaged perceptron."""
    examples = [(f, g, model.candidates(lemma)) for f, g, lemma in examples]
    w: dict[str, dict[int, float]] = defaultdict(dict)
    total: dict[str, dict[int, float]] = defaultdict(dict)
    stamp: dict[str, dict[int, int]] = defaultdict(dict)
    t = 0
    rng = random.Random(seed)

    def bump(f, c, delta):
        row, tot, st = w[f], total[f], stamp[f]
        old = row.get(c, 0.0)
        tot[c] = tot.get(c, 0.0) + (t - st.get(c, 0)) * old
        st[c] = t
        row[c] = old + delta

    for _ in range(epochs):
        rng.shuffle(examples)
        for feats, gold, cands in examples:
            t += 1
            if len(cands) == 1:
                continue
            scores = dict.fromkeys(cands, 0.0)
            for f in feats:
                row = w.get(f)
                if row:
                    for c, v in row.items():
                        if c in scores:
                            scores[c] += v
            # A tie counts as a mistake, so classes never win by their id.
            guess = max((c for c in cands if c != gold), key=lambda c: (scores[c], -c))
            if scores[guess] >= scores[gold]:
                for f in feats:
                    bump(f, gold, 1.0)
                    bump(f, guess, -1.0)
    averaged = {}
    for f, row in w.items():
        out = {}
        for c, v in row.items():
            avg = (total[f].get(c, 0.0) + (t - stamp[f].get(c, 0)) * v) / max(t, 1)
            if abs(avg) > 1e-4:
                out[c] = round(avg, 4)
        if out:
            averaged[f] = out
    model.weights = averaged


_TEMPERATURES = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]


def _best_temperature(rows) -> float:
    if not rows:
        return 1.0
    best = (float("inf"), 1.0)
    for temperature in _TEMPERATURES:
        loss = 0.0
        for scores, gold in rows:
            top = max(scores)
            z = sum(math.exp((s - top) / temperature) for s in scores)
            p = sum(math.exp((s - top) / temperature) for s in gold) / z
            loss -= math.log(max(p, 1e-9))
        if loss < best[0]:
            best = (loss, temperature)
    return best[1]


class InflectionModel:
    """One perceptron per paradigm cell plus a softmax temperature.

    The model also keeps the edit class of every training lemma in every
    cell. A prefixed verb (recontar, mantener) gets its base verb's class as
    a feature, because prefixed verbs inflect like their base.
    """

    def __init__(self, cells, lexicon=None, temperature: float = 1.0, meta=None):
        self.cells: dict[str, _CellModel] = cells
        self.lexicon: dict[str, dict[str, int]] = lexicon or {}
        self.index = SuffixIndex(self.lexicon)
        self.temperature = temperature
        self.temperatures: dict[str, float] = {}
        self.meta = dict(meta or {})

    @classmethod
    def train(cls, paradigms: dict[str, dict[str, str]], epochs: int = 8, seed: int = 0):
        cells: dict[str, _CellModel] = defaultdict(_CellModel)
        lexicon: dict[str, dict[str, int]] = {}
        for lemma in sorted(paradigms):
            lexicon[lemma] = {
                tag: cells[tag].class_id(edit_class(lemma, form))
                for tag, form in sorted(paradigms[lemma].items())
            }
        index = SuffixIndex(lexicon)
        examples: dict[str, list] = defaultdict(list)
        for lemma in sorted(paradigms):
            analogy = _analogy(lemma, index, lexicon)
            for tag, gold in lexicon[lemma].items():
                examples[tag].append((_cell_features(lemma, tag, analogy), gold, lemma))
        for tag in sorted(examples):
            _train_cell(cells[tag], examples[tag], epochs, seed)
        meta = {"epochs": epochs, "training_lemmas": len(paradigms)}
        return cls(dict(cells), lexicon, meta=meta)

    def analogy(self, lemma: str) -> dict:
        return _analogy(lemma, self.index, self.lexicon)

    def _scores(self, lemma: str, tag: str, analogy: dict):
        cell = self.cells.get(tag)
        if cell is None:
            return None, {}
        cands = cell.candidates(lemma)
        if not cands:
            return cell, {}
        return cell, cell.scores(_cell_features(lemma, tag, analogy), cands)

    def predict_cell(self, lemma: str, tag: str, analogy=None) -> tuple[str | None, float]:
        """Most likely form for one cell and its probability."""
        if analogy is None:
            analogy = self.analogy(lemma)
        cell, scores = self._scores(lemma, tag, analogy)
        if not scores:
            return None, 0.0
        top = max(scores.values())
        temperature = self.temperatures.get(tag, self.temperature)
        expo = {c: math.exp((s - top) / temperature) for c, s in scores.items()}
        z = sum(expo.values())
        # Several classes can spell the same form; add up their probability.
        by_form: dict[str, float] = defaultdict(float)
        for c, e in expo.items():
            form = apply_class(lemma, cell.classes[c])
            if form is not None:
                by_form[form] += e / z
        form = max(by_form, key=by_form.get)
        return form, by_form[form]

    def predict(self, lemma: str, tags=None) -> dict[str, tuple[str | None, float]]:
        analogy = self.analogy(lemma)
        return {tag: self.predict_cell(lemma, tag, analogy) for tag in (tags or self.cells)}

    def fit_temperature(self, paradigms: dict[str, dict[str, str]]) -> float:
        """Fit softmax temperatures on held-out lemmas by log loss.

        Score margins differ a lot between cells (the imperfect is almost
        always regular, the present is not), so each cell gets its own
        temperature. The shared one is used for cells with no dev data.
        """
        rows: dict[str, list] = defaultdict(list)
        for lemma, cells in paradigms.items():
            analogy = self.analogy(lemma)
            for tag, form in cells.items():
                cell, scores = self._scores(lemma, tag, analogy)
                if not scores:
                    continue
                gold = [s for c, s in scores.items() if apply_class(lemma, cell.classes[c]) == form]
                rows[tag].append((list(scores.values()), gold))
        self.temperature = _best_temperature([r for tag_rows in rows.values() for r in tag_rows])
        self.temperatures = {tag: _best_temperature(tag_rows) for tag, tag_rows in rows.items()}
        return self.temperature

    def to_dict(self) -> dict:
        lemmas = sorted(self.lexicon)
        tags = sorted(self.cells)
        return {
            "format": "linguaforge-inflection-1",
            "temperature": self.temperature,
            "temperatures": self.temperatures,
            "meta": self.meta,
            "lemmas": lemmas,
            "cells": {
                tag: {
                    "classes": [list(c) for c in self.cells[tag].classes],
                    "weights": self.cells[tag].weights,
                    "lexicon": [self.lexicon[lemma].get(tag, -1) for lemma in lemmas],
                }
                for tag in tags
            },
        }

    @classmethod
    def from_dict(cls, data: dict) -> "InflectionModel":
        if data.get("format") != "linguaforge-inflection-1":
            raise ValueError("Not a LinguaForge inflection model")
        cells = {}
        lemmas = data.get("lemmas", [])
        lexicon: dict[str, dict[str, int]] = {lemma: {} for lemma in lemmas}
        for tag, raw in data["cells"].items():
            cell = _CellModel()
            for c in raw["classes"]:
                cell.class_id((int(c[0]), c[1], c[2]))
            cell.weights = {
                f: {int(c): w for c, w in row.items()} for f, row in raw["weights"].items()
            }
            cells[tag] = cell
            for lemma, cid in zip(lemmas, raw.get("lexicon", [])):
                if cid >= 0:
                    lexicon[lemma][tag] = cid
        model = cls(cells, lexicon, float(data.get("temperature", 1.0)), data.get("meta"))
        model.temperatures = {t: float(v) for t, v in data.get("temperatures", {}).items()}
        return model

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "InflectionModel":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def predicted_paradigm(model: InflectionModel, lemma: str) -> dict:
    """Six-person tables, gerund and participle with per-cell probabilities."""
    analogy = model.analogy(lemma)
    found, _ = model.index.neighbours(lemma)
    tenses, probs = {}, {}
    for tense, tags in paradigm_slots().items():
        forms, ps = [], []
        for tag in tags:
            if tag is None:
                forms.append("")
                ps.append(None)
                continue
            form, p = model.predict_cell(lemma, tag, analogy)
            forms.append(form or "")
            ps.append(round(p, 4))
        tenses[tense] = forms
        probs[tense] = ps
    return {
        "tenses": tenses,
        "probabilities": probs,
        "gerund": model.predict_cell(lemma, GERUND_TAG, analogy),
        "participle": model.predict_cell(lemma, PARTICIPLE_TAG, analogy),
        "neighbours": found[:5],
    }
