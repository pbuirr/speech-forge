"""Clause-level tense, aspect, mood and voice, and voice-normalised frames.

This is the first layer of meaning on top of a UD dependency tree. Each verbal
predicate (or nominal/adjectival predicate with a copula) heads a clause. The
auxiliary chain and the word features give tense, aspect, mood and voice. The
dependents give a frame: who is in subject position, what is in object
position, and which phrases are obliques or clausal complements.

The frames are grammatical relations normalised for voice, not semantic
roles. "agent-like" is the active subject or the by-phrase of a passive;
"patient-like" is the active object or the passive subject. An intransitive
subject also comes out as agent-like ("The ice melted"), because the tree
alone can't tell agents from undergoers.

Everything here is a hand-written rule. When the tree is a parser prediction,
the labels inherit the parser's errors, so each clause records the
provenance of the tree it was read from.

English and Spanish are covered. Spanish tense needs UD features (the
tagger or treebank must supply them); English falls back on word forms.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from linguaforge.core.annotation import Sentence, Token

NOTE = (
    "Rule-based reading of the sentence structure. Frames show grammatical relations "
    "normalised for voice (active subject or passive by-phrase = agent-like), not semantic "
    "roles. If the structure is a model prediction, these labels share its errors."
)

SUPPORTED = ("en", "es")

# Relations whose dependent can't head a clause even when it is a verb.
_NOT_CLAUSE = {
    "amod",
    "compound",
    "fixed",
    "flat",
    "case",
    "mark",
    "det",
    "goeswith",
    "reparandum",
    "cc",
    "discourse",
    "aux",
    "aux:pass",
    "cop",
    "punct",
}
_CHAIN = {"aux", "aux:pass", "cop"}
_SUBJECTS = {"nsubj", "nsubj:pass", "csubj", "csubj:pass"}
_ROOTISH = {"root", "parataxis"}

# Closed-class English auxiliary forms: form -> (lemma, tense, form class).
# Form class: fin (finite), base, ing, part.
_EN_AUX = {
    "am": ("be", "present", "fin"),
    "'m": ("be", "present", "fin"),
    "is": ("be", "present", "fin"),
    "are": ("be", "present", "fin"),
    "'re": ("be", "present", "fin"),
    "was": ("be", "past", "fin"),
    "were": ("be", "past", "fin"),
    "be": ("be", None, "base"),
    "been": ("be", None, "part"),
    "being": ("be", None, "ing"),
    "has": ("have", "present", "fin"),
    "have": ("have", "present", "fin"),
    "'ve": ("have", "present", "fin"),
    "had": ("have", "past", "fin"),
    "having": ("have", None, "ing"),
    "does": ("do", "present", "fin"),
    "do": ("do", "present", "fin"),
    "did": ("do", "past", "fin"),
    "will": ("will", None, "fin"),
    "'ll": ("will", None, "fin"),
    "wo": ("will", None, "fin"),
    "shall": ("shall", None, "fin"),
    "would": ("would", None, "fin"),
    "can": ("can", None, "fin"),
    "ca": ("can", None, "fin"),
    "could": ("could", None, "fin"),
    "may": ("may", None, "fin"),
    "might": ("might", None, "fin"),
    "must": ("must", None, "fin"),
    "should": ("should", None, "fin"),
    "ought": ("ought", None, "fin"),
    "get": ("get", "present", "fin"),
    "gets": ("get", "present", "fin"),
    "got": ("get", "past", "fin"),
}
EN_MODALS = {
    "will": "future",
    "shall": "future or a suggestion",
    "would": "conditional, polite request or past habit",
    "can": "ability or permission",
    "could": "possibility, or past ability",
    "may": "possibility or permission",
    "might": "weak possibility",
    "must": "obligation or strong deduction",
    "should": "advice or expectation",
    "ought": "advice or duty",
}
_EN_NEGATION = {"not", "n't", "never", "nt"}

ES_MODALS = {
    "poder": "ability or possibility",
    "deber": "obligation or probability",
    "soler": "habit",
}
_ES_NEGATION = {"no", "nunca", "jamás", "tampoco"}

# Explanations for learners: (tense, aspect) -> meaning.
_EN_MEANING = {
    ("present", "simple"): "a habit, a general truth or a present state",
    ("past", "simple"): "a finished action or state in the past",
    ("future", "simple"): "an action or state expected in the future",
    (
        "present",
        "perfect",
    ): "a past action linked to now (a result, an experience, or time up to now)",
    ("past", "perfect"): "an action complete before another past time",
    ("future", "perfect"): "an action complete before a future time",
    ("present", "progressive"): "an action in progress now, or an arranged future plan",
    ("past", "progressive"): "an action in progress at a past time",
    ("future", "progressive"): "an action in progress at a future time",
    ("present", "perfect progressive"): "an action that started in the past and is still going on",
    ("past", "perfect progressive"): "an action in progress up to a past time",
    ("future", "perfect progressive"): "an action in progress up to a future time",
}
_ES_NAMES = {
    ("present", "simple", "indicative"): "presente",
    ("past", "perfective", "indicative"): "pretérito indefinido",
    ("past", "imperfective", "indicative"): "pretérito imperfecto",
    ("future", "simple", "indicative"): "futuro simple",
    (None, "simple", "conditional"): "condicional",
    ("present", "perfect", "indicative"): "pretérito perfecto compuesto",
    ("past", "perfect", "indicative"): "pretérito pluscuamperfecto",
    ("future", "perfect", "indicative"): "futuro compuesto",
    (None, "perfect", "conditional"): "condicional compuesto",
    ("present", "simple", "subjunctive"): "presente de subjuntivo",
    ("past", "imperfective", "subjunctive"): "imperfecto de subjuntivo",
    ("present", "perfect", "subjunctive"): "pretérito perfecto de subjuntivo",
    ("past", "perfect", "subjunctive"): "pluscuamperfecto de subjuntivo",
}
_ES_MEANING = {
    ("present", "simple"): "a present action, habit or general truth",
    ("past", "perfective"): "a completed action at a past time",
    ("past", "imperfective"): "a past habit, background or ongoing past state",
    ("future", "simple"): "a future action, or a guess about the present",
    ("present", "perfect"): "a past action linked to now",
    ("past", "perfect"): "an action complete before another past time",
    ("future", "perfect"): "an action complete before a future time",
    ("present", "progressive"): "an action in progress now",
    ("past", "progressive"): "an action in progress at a past time",
}


@dataclass
class Argument:
    """One dependent in a frame. ``token`` is the head of the phrase."""

    function: str
    relation: str
    token: int
    text: str
    preposition: str | None = None
    via: str | None = None
    via_clause: int | None = None
    conjuncts: list[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "function": self.function,
            "relation": self.relation,
            "token": self.token,
            "text": self.text,
            "preposition": self.preposition,
            "via": self.via,
            "via_clause": self.via_clause,
            "conjuncts": list(self.conjuncts),
        }


@dataclass
class Clause:
    """Tense, aspect, mood, voice and frame of one predicate."""

    predicate: int
    relation: str | None
    parent: int | None
    kind: str
    verb_group: list[int]
    form: str
    finiteness: str
    tense: str | None
    aspect: str
    voice: str
    mood: str | None
    modal: str | None
    negated: bool
    question: bool
    constructions: list[str]
    label: str
    explanation: str
    evidence: str
    arguments: list[Argument] = field(default_factory=list)
    input_source: str | None = None
    source: str = "rule"

    def to_dict(self) -> dict:
        return {
            "predicate": self.predicate,
            "relation": self.relation,
            "parent": self.parent,
            "kind": self.kind,
            "verb_group": list(self.verb_group),
            "form": self.form,
            "finiteness": self.finiteness,
            "tense": self.tense,
            "aspect": self.aspect,
            "voice": self.voice,
            "mood": self.mood,
            "modal": self.modal,
            "negated": self.negated,
            "question": self.question,
            "constructions": list(self.constructions),
            "label": self.label,
            "explanation": self.explanation,
            "evidence": self.evidence,
            "arguments": [a.to_dict() for a in self.arguments],
            "source": self.source,
            "input_source": self.input_source,
        }


class _Tree:
    def __init__(self, sentence: Sentence):
        self.sentence = sentence
        self.tokens = {t.id: t for t in sentence.tokens}
        self.children: dict[int, list[Token]] = {t.id: [] for t in sentence.tokens}
        self.children[0] = []
        for token in sentence.tokens:
            if token.head is not None and token.head in self.children and token.head != token.id:
                self.children[token.head].append(token)

    def kids(self, token_id: int, *relations: str) -> list[Token]:
        found = self.children.get(token_id, [])
        if not relations:
            return list(found)
        return [t for t in found if _base(t.deprel) in relations or t.deprel in relations]

    def phrase(self, token_id: int) -> str:
        """Surface text of a phrase, without its clauses, conjuncts and punctuation."""
        skip = {"acl", "acl:relcl", "advcl", "appos", "conj", "cc", "punct", "parataxis", "dep"}
        ids = []
        stack = [token_id]
        while stack:
            current = stack.pop()
            ids.append(current)
            for child in self.children.get(current, []):
                if child.deprel not in skip and _base(child.deprel) not in skip:
                    stack.append(child.id)
        ids.sort()
        return " ".join(self.tokens[i].form for i in ids)


def _base(relation: str | None) -> str:
    return (relation or "").split(":")[0]


def _lower(token: Token) -> str:
    return token.form.lower().replace("\u2019", "'")


def _lemma(token: Token, language: str) -> str:
    form = _lower(token)
    lemma = (token.lemma or "").lower()
    if language == "en":
        if form in ("'s", "s") or form == "'d":
            if lemma in ("be", "have", "would"):
                return lemma
            return "be" if form != "'d" else "would"
        if form in _EN_AUX and token.deprel in _CHAIN:
            return _EN_AUX[form][0]
    return lemma or form


def _is_ing(token: Token) -> bool:
    feats = token.feats
    if feats.get("VerbForm") == "Ger":
        return True
    if feats.get("VerbForm") == "Part" and feats.get("Tense") == "Pres":
        return True
    if feats.get("VerbForm"):
        return False
    return _lower(token).endswith("ing") or _lower(token) in ("gon", "gonna")


def _is_past_participle(token: Token) -> bool:
    feats = token.feats
    if feats.get("VerbForm") == "Part":
        return feats.get("Tense") != "Pres"
    if feats.get("Voice") == "Pass":
        return True
    if feats.get("VerbForm"):
        return False
    form = _lower(token)
    return form.endswith(("ed", "en", "wn", "ne")) or form in {"done", "made", "said", "put"}


def _clause_heads(tree: _Tree) -> list[Token]:
    heads = []
    for token in tree.sentence.tokens:
        relation = token.deprel
        if relation in _NOT_CLAUSE or _base(relation) in _NOT_CLAUSE:
            continue
        if token.upos == "VERB":
            heads.append(token)
        elif tree.kids(token.id, "cop"):
            heads.append(token)
        elif token.upos == "AUX" and relation not in _CHAIN:
            heads.append(token)  # "Yes, I can." or existential "be"
        elif relation == "xcomp" and token.upos != "PUNCT":
            heads.append(token)  # "She seems happy": a predicative complement
        elif relation == "conj" and token.head and tree.kids(token.head, "cop"):
            heads.append(token)  # "not militant or violent" shares the copula
    return heads


def _parent_clause(tree: _Tree, token: Token, heads: set[int]) -> int | None:
    seen = set()
    current = token.head
    while current and current not in seen:
        seen.add(current)
        if current in heads:
            return current
        current = tree.tokens[current].head
    return None


def _shared_chain(tree: _Tree, token: Token, language: str) -> list[Token]:
    """Auxiliaries of the first conjunct, for "has eaten and drunk"."""
    if token.deprel != "conj" or not token.head:
        return []
    if tree.kids(token.id, "nsubj", "csubj", "expl", "mark") or tree.kids(token.id, *_CHAIN):
        return []
    if token.feats.get("VerbForm") == "Fin" or token.feats.get("Mood"):
        return []
    first = tree.tokens[token.head]
    chain = [t for t in tree.kids(first.id, *_CHAIN) if t.id < first.id]
    if not chain:
        return []
    if token.upos not in ("VERB", "AUX"):
        return chain if any(t.deprel == "cop" for t in chain) else []
    if language == "en" and not (_is_past_participle(token) or _is_ing(token)):
        return [t for t in chain if _lemma(t, language) in EN_MODALS or _lemma(t, language) == "do"]
    return [t for t in chain if t.deprel != "cop"]


def analyze_clauses(sentence: Sentence) -> list[Clause]:
    """Read every clause in one parsed sentence.

    Returns an empty list when the sentence has no heads and relations, or
    when its language (``sentence.language``, English if unset) has no rules.
    """
    if not sentence.tokens or any(t.head is None for t in sentence.tokens):
        return []
    language = (sentence.language or "en").split("-")[0].lower()
    if language not in SUPPORTED:
        return []
    tree = _Tree(sentence)
    heads = _clause_heads(tree)
    head_ids = {t.id for t in heads}
    sources = {t.source_of("head") for t in sentence.tokens} - {None}
    input_source = (
        "model" if "model" in sources else next(iter(sources)) if len(sources) == 1 else None
    )
    final = [t for t in sentence.tokens if t.upos == "PUNCT" or t.form in "?!."]
    asks = any(t.form in ("?", "¿") for t in final) or any(
        t.form.endswith("?") for t in sentence.tokens[-1:]
    )
    clauses = {}
    for token in heads:
        clause = _read_clause(tree, token, language, asks)
        clause.parent = _parent_clause(tree, token, head_ids)
        clause.input_source = input_source
        clauses[token.id] = clause
    _semi_modals(tree, clauses, language)
    for clause in clauses.values():
        _describe(clause, language)
    _frames(tree, clauses, language)
    return [clauses[t.id] for t in heads]


def _read_clause(tree: _Tree, token: Token, language: str, asks: bool) -> Clause:
    own_chain = sorted(tree.kids(token.id, *_CHAIN), key=lambda t: t.id)
    shared = _shared_chain(tree, token, language) if not own_chain else []
    chain = sorted(shared + own_chain, key=lambda t: t.id)
    if not chain and token.upos not in ("VERB", "AUX"):
        return _predicative(token)
    copula = [t for t in chain if t.deprel == "cop"]
    if copula:
        kind = "copular"
        group = [t for t in chain if t.id <= copula[-1].id]
        main = copula[-1]
    else:
        kind = "elliptical" if token.upos == "AUX" else "verbal"
        group = [t for t in chain if t.id < token.id] if token.upos != "AUX" else chain
        main = token
    group = [t for t in group if t.id != main.id] + [main]
    negators = _ES_NEGATION if language == "es" else _EN_NEGATION
    negation = [
        t
        for t in tree.kids(token.id, "advmod", "neg")
        + [t for g in group for t in tree.kids(g.id, "advmod")]
        if _lower(t) in negators or t.feats.get("Polarity") == "Neg" and t.upos != "INTJ"
    ]
    marks = tree.kids(token.id, "mark")
    subjects = tree.kids(token.id, *_SUBJECTS) + tree.kids(token.id, "expl")
    if language == "es":
        info = _spanish(tree, token, group, main, chain, marks)
    else:
        info = _english(tree, token, group, main, chain, marks, subjects)
    shown = {t.id for t in group} | {t.id for t in negation}
    shown |= {m.id for m in marks if _lower(m) in ("to", "a") and m.id < token.id}
    if kind == "copular":
        shown.add(token.id)
    passive_subject = bool(tree.kids(token.id, "nsubj:pass", "csubj:pass"))
    if passive_subject or any(t.deprel == "aux:pass" for t in chain):
        info["voice"] = "passive"
    question = False
    if _rootish(tree, token) and info["finiteness"] == "finite":
        first = group[0]
        inverted = language == "en" and any(
            first.id < s.id for s in subjects if _base(s.deprel) == "nsubj"
        )
        inverted = inverted and (len(group) > 1 or kind == "copular" or main.upos == "AUX")
        question = asks or inverted
    if info["mood"] == "imperative":
        question = False
    return Clause(
        predicate=token.id,
        relation=token.deprel,
        parent=None,
        kind=kind,
        verb_group=[t.id for t in group],
        form=" ".join(tree.tokens[i].form for i in sorted(shown)),
        finiteness=info["finiteness"],
        tense=info["tense"],
        aspect=info["aspect"],
        voice=info["voice"],
        mood=info["mood"],
        modal=info["modal"],
        negated=bool(negation),
        question=question,
        constructions=info["constructions"] + (["shares auxiliaries"] if shared else []),
        label="",
        explanation="",
        evidence=info["evidence"],
    )


def _predicative(token: Token) -> Clause:
    return Clause(
        predicate=token.id,
        relation=token.deprel,
        parent=None,
        kind="predicative",
        verb_group=[],
        form=token.form,
        finiteness="predicative complement",
        tense=None,
        aspect="simple",
        voice="active",
        mood=None,
        modal=None,
        negated=False,
        question=False,
        constructions=[],
        label="",
        explanation="",
        evidence="structure",
    )


def _rootish(tree: _Tree, token: Token) -> bool:
    seen = set()
    while token.deprel in ("conj", "parataxis") and token.head and token.id not in seen:
        seen.add(token.id)
        token = tree.tokens[token.head]
    return token.deprel in _ROOTISH or token.head == 0


def _english(tree, token, group, main, chain, marks, subjects):
    constructions = []
    aspect_parts = set()
    voice = "active"
    modal = None
    evidence = "features" if any(t.feats for t in group) else "word forms"
    for current, following in zip(group, group[1:]):
        lemma = _lemma(current, "en")
        if lemma == "have" and current.deprel == "aux":
            aspect_parts.add("perfect")
        elif lemma == "be" and current.deprel == "aux:pass":
            voice = "passive"
        elif lemma == "get" and current.deprel == "aux:pass":
            voice = "passive"
            constructions.append("get-passive")
        elif lemma == "be" and current.deprel == "aux":
            if _is_ing(following):
                aspect_parts.add("progressive")
            elif _is_past_participle(following) and following.deprel != "cop":
                voice = "passive"
        elif lemma in EN_MODALS and modal is None:
            modal = lemma
        elif lemma == "do":
            constructions.append("do-support")
    if main.feats.get("Voice") == "Pass" and "perfect" not in aspect_parts:
        voice = "passive"
    first = group[0]
    first_lemma = _lemma(first, "en")
    form = _lower(first)
    feats = first.feats
    to_mark = any(_lower(m) == "to" for m in marks)
    has_subject = any(_base(s.deprel) in ("nsubj", "csubj", "expl") for s in subjects)
    has_subject = has_subject or _inherits_subject(tree, token)
    bare_command = not has_subject and not to_mark and _rootish(tree, token)
    tense = None
    mood = "indicative"
    finiteness = "finite"
    if first_lemma in EN_MODALS and (first.id != main.id or main.upos == "AUX"):
        modal = first_lemma
    if modal is not None and first_lemma == modal:
        if modal in ("will", "shall"):
            tense = "future"
        elif modal == "would":
            mood = "conditional"
    elif feats.get("Mood") == "Imp":
        mood = "imperative"
    elif feats.get("VerbForm") in ("Inf", "Ger", "Part"):
        active_subject = any(s.deprel == "nsubj" for s in subjects)
        past_participle = feats["VerbForm"] == "Part" and feats.get("Tense") == "Past"
        if past_participle and len(group) == 1 and active_subject:
            tense = "past"  # "The dog chased the cat": -ed form read as a participle
            if feats.get("Voice") == "Pass":
                voice = "active"
        elif feats["VerbForm"] == "Inf" and bare_command:
            mood = "imperative"
        elif feats["VerbForm"] == "Inf" and has_subject and not to_mark:
            tense = "present"  # a predicted feature that missed a finite reading
        else:
            finiteness = _non_finite(first, to_mark)
            mood = None
    elif feats.get("Tense") in ("Pres", "Past"):
        tense = "present" if feats["Tense"] == "Pres" else "past"
        if feats.get("Mood") == "Sub":
            mood = "subjunctive"
    elif form in _EN_AUX and (first.id != main.id or first.upos == "AUX"):
        _, tense, form_class = _EN_AUX[form]
        if form in ("do", "be") and bare_command:
            mood, tense = "imperative", None
        elif form_class != "fin":
            finiteness = _non_finite(first, to_mark)
            mood = None
    else:
        tense, mood, finiteness = _english_main_verb(tree, first, marks, subjects, to_mark)
    if finiteness == "past participle" and len(group) == 1 and not main.feats:
        voice = "passive"  # "the book written by Orwell"
    if form == "were" and not feats and tense == "past":
        subject = next((s for s in subjects if _base(s.deprel) == "nsubj"), None)
        if subject is not None and _lower(subject) in ("i", "he", "she", "it"):
            mood = "subjunctive"  # "if I were you"
    if finiteness == "finite" and tense is None and mood == "indicative" and modal is None:
        tense = "present"
    if voice == "passive" and finiteness == "past participle" and len(group) == 1:
        constructions.append("reduced passive")
    if finiteness != "finite":
        tense = None
    aspect = _aspect(aspect_parts)
    return {
        "finiteness": finiteness,
        "tense": tense,
        "aspect": aspect,
        "voice": voice,
        "mood": mood,
        "modal": modal if modal not in ("will", "shall", "would") else None,
        "constructions": constructions,
        "evidence": evidence,
    }


def _non_finite(token: Token, to_mark: bool) -> str:
    verb_form = token.feats.get("VerbForm")
    if verb_form == "Inf" or (not verb_form and _lower(token) in ("be", "have")):
        return "to-infinitive" if to_mark else "bare infinitive"
    if verb_form == "Ger" or _is_ing(token):
        return "-ing form"
    if verb_form == "Part" or _is_past_participle(token):
        return "past participle"
    return "to-infinitive" if to_mark else "bare infinitive"


def _english_main_verb(tree, token, marks, subjects, to_mark):
    """Tense, mood and finiteness of a lone main verb without features."""
    form = _lower(token)
    lemma = (token.lemma or "").lower()
    if to_mark:
        return None, None, "to-infinitive"
    has_subject = any(_base(s.deprel) in ("nsubj", "csubj", "expl") for s in subjects)
    if not has_subject and not _inherits_subject(tree, token):
        if form.endswith("ing"):
            return None, None, "-ing form"
        if (
            _rootish(tree, token)
            and (not lemma or form == lemma)
            and not form.endswith(("ed", "s"))
        ):
            return None, "imperative", "finite"
        if form.endswith("ed") or lemma and form != lemma and not form.endswith("s"):
            return None, None, "past participle"
        return None, None, "bare infinitive"
    if form.endswith("ed") or (lemma and form != lemma and not form.endswith("s")):
        return "past", "indicative", "finite"
    return "present", "indicative", "finite"


def _inherits_subject(tree: _Tree, token: Token) -> bool:
    """A finite-looking conjunct shares the subject of the first conjunct."""
    seen = set()
    while token.deprel == "conj" and token.head and token.id not in seen:
        seen.add(token.id)
        token = tree.tokens[token.head]
        if tree.kids(token.id, *_SUBJECTS, "expl"):
            return True
    return False


def _aspect(parts: set[str]) -> str:
    if parts == {"perfect", "progressive"}:
        return "perfect progressive"
    return next(iter(parts)) if parts else "simple"


def _spanish(tree, token, group, main, chain, marks):
    constructions = []
    aspect_parts = set()
    voice = "active"
    modal = None
    evidence = "features" if any(t.feats for t in group) else "unavailable"
    for current, following in zip(group, group[1:]):
        lemma = _lemma(current, "es")
        verb_form = following.feats.get("VerbForm")
        if lemma == "haber" and current.deprel == "aux":
            aspect_parts.add("perfect")
        elif lemma == "ser" and current.deprel == "aux:pass":
            voice = "passive"
        elif lemma == "estar" and verb_form == "Ger":
            aspect_parts.add("progressive")
        elif lemma == "estar" and (verb_form == "Part" or current.deprel == "aux:pass"):
            constructions.append("estar + participle: resulting state")
        elif lemma == "ir" and verb_form == "Inf":
            constructions.append("ir a + infinitive")
        elif lemma in ES_MODALS and modal is None:
            modal = lemma
        elif lemma == "ser" and verb_form == "Part":
            voice = "passive"
    for clitic in tree.kids(token.id, "expl", "obj", "iobj"):
        if _lower(clitic) != "se":
            continue
        if clitic.deprel in ("expl:pass",):
            voice = "passive"
            constructions.append("se-passive")
        elif clitic.deprel == "expl:impers":
            constructions.append("impersonal se")
        else:
            constructions.append("pronominal se")
    first = group[0]
    feats = first.feats
    tense = None
    mood = "indicative"
    finiteness = "finite"
    aspect = _aspect(aspect_parts)
    if feats.get("VerbForm") in ("Inf", "Ger", "Part"):
        finiteness = {"Inf": "infinitive", "Ger": "gerund", "Part": "past participle"}[
            feats["VerbForm"]
        ]
        mood = None
    elif feats.get("Mood") == "Imp":
        mood = "imperative"
    elif feats.get("Mood") == "Cnd" or feats.get("Tense") == "Cnd":
        mood = "conditional"
    else:
        tense = {"Pres": "present", "Past": "past", "Imp": "past", "Fut": "future"}.get(
            feats.get("Tense")
        )
        if feats.get("Mood") == "Sub":
            mood = "subjunctive"
        if tense == "past" and aspect == "simple":
            aspect = "imperfective" if feats.get("Tense") == "Imp" else "perfective"
        if tense is None and not feats:
            mood = None
    if "ir a + infinitive" in constructions and mood == "indicative":
        tense = "future" if tense == "present" else "future in the past"
        aspect = "simple"
    if (
        finiteness == "finite"
        and mood != "imperative"
        and not tree.kids(token.id, *_SUBJECTS)
        and feats.get("Person")
    ):
        number = {"Sing": "singular", "Plur": "plural"}.get(feats.get("Number"), "")
        person = {"1": "1st", "2": "2nd", "3": "3rd"}.get(feats["Person"], feats["Person"])
        constructions.append(f"subject left out; the ending shows {person} person {number}".strip())
    return {
        "finiteness": finiteness,
        "tense": tense,
        "aspect": aspect,
        "voice": voice,
        "mood": mood,
        "modal": modal,
        "constructions": constructions,
        "evidence": evidence,
    }


def _semi_modals(tree: _Tree, clauses: dict[int, Clause], language: str):
    """be going to, have to, used to (English); ir a + infinitive as a main verb (Spanish)."""
    for head_id, clause in clauses.items():
        head = tree.tokens[head_id]
        lemma = _lemma(head, language)
        for child in tree.kids(head_id, "xcomp"):
            target = clauses.get(child.id)
            if target is None:
                continue
            mark = [_lower(m) for m in tree.kids(child.id, "mark")]
            missing = [
                m.form
                for m in tree.kids(child.id, "mark")
                if not target.form.lower().startswith(m.form.lower() + " ")
            ]
            joined = " ".join([clause.form, *missing, target.form])
            if language == "en" and ("to" in mark or _lower(head) in ("gon", "gonna")):
                if lemma == "go" and clause.aspect == "progressive" and clause.modal is None:
                    target.constructions.append("be going to")
                    target.form = joined
                    target.tense = "future" if clause.tense != "past" else "future in the past"
                    target.finiteness = "finite"
                    target.mood = "indicative"
                    target.negated = target.negated or clause.negated
                    target.question = target.question or clause.question
                    clause.constructions.append("future marker (be going to)")
                elif lemma == "have" and clause.kind == "verbal" and _lower(head) != "having":
                    target.constructions.append("have to: obligation")
                    target.form = joined
                elif lemma == "use" and _lower(head) == "used" and clause.voice == "active":
                    target.constructions.append("used to: past habit")
                    target.form = joined
            if language == "es" and lemma == "ir" and "a" in mark:
                if child.feats.get("VerbForm", "Inf") == "Inf":
                    target.constructions.append("ir a + infinitive")
                    target.form = joined
                    target.tense = "future" if clause.tense == "present" else "future in the past"
                    target.finiteness = "finite"
                    target.mood = "indicative"
                    clause.constructions.append("future marker (ir a)")


def _describe(clause: Clause, language: str):
    label, meaning = (_spanish_label if language == "es" else _english_label)(clause)
    if clause.voice == "passive" and "passive" not in label:
        label += ", passive"
        meaning += "; passive: the subject is what the action happens to"
    if clause.negated:
        label = "negative " + label
    if clause.question:
        label += ", question"
    clause.label = label
    clause.explanation = f"{clause.form}: {label}. {meaning[0].upper()}{meaning[1:]}."


def _english_label(clause: Clause) -> tuple[str, str]:
    constructions = clause.constructions
    if "future marker (be going to)" in constructions:
        return (
            "be going to (future marker)",
            "part of 'be going to', which marks the next verb as future",
        )
    if "be going to" in constructions:
        if clause.tense == "future in the past":
            return (
                "future in the past (was going to)",
                "a plan or expectation seen from a past time",
            )
        return "future with 'be going to'", "a plan, or a prediction from present evidence"
    if clause.kind == "predicative":
        return (
            "predicative complement",
            "describes the subject or object; it has no verb of its own",
        )
    if clause.mood == "imperative":
        return "imperative", "a command, request or piece of advice"
    if clause.finiteness != "finite":
        prefix = {
            "perfect": "perfect ",
            "progressive": "progressive ",
            "perfect progressive": "perfect progressive ",
        }.get(clause.aspect, "")
        text = {
            "to-infinitive": "a non-finite verb; its time comes from the main clause",
            "bare infinitive": "the plain verb form after words like let, make or help",
            "-ing form": "a non-finite verb used as a noun or a modifier; its time comes from the main clause",
            "past participle": "a non-finite verb, usually with passive meaning",
        }[clause.finiteness]
        if "have to: obligation" in constructions:
            text = "'have to' + verb: obligation"
        if "used to: past habit" in constructions:
            text = "'used to' + verb: a past habit or state that is no longer true"
        if clause.aspect == "perfect":
            text += "; perfect: the action is complete before that time"
        return prefix + clause.finiteness, text
    aspect = clause.aspect
    if clause.mood == "conditional":
        name = "conditional" if aspect == "simple" else f"conditional {aspect}"
        meaning = {
            "simple": "what would happen under a condition, a polite request, or a past habit",
            "perfect": "what would have happened in an unreal past situation",
        }.get(aspect, "an action that would be in progress under a condition")
        return name, meaning
    if clause.modal:
        name = f"modal '{clause.modal}'" + ("" if aspect == "simple" else f" + {aspect}")
        meaning = EN_MODALS[clause.modal]
        if aspect == "perfect":
            meaning += ", looking back at the past"
        elif aspect == "progressive":
            meaning += ", about an action in progress"
        return name, meaning
    tense = clause.tense or "present"
    name = f"{tense} {aspect}" if aspect != "simple" else f"{tense} simple"
    if clause.mood == "subjunctive":
        return f"{tense} subjunctive", "an unreal or wished-for situation, or a demand"
    meaning = _EN_MEANING.get((tense, aspect), "")
    if "have to: obligation" in constructions:
        meaning = "'have to' + verb: obligation"
    if "used to: past habit" in constructions:
        meaning = "'used to' + verb: a past habit or state that is no longer true"
    if "do-support" in constructions and not clause.negated and not clause.question:
        meaning += " ('do' adds emphasis)"
    return name, meaning


def _spanish_label(clause: Clause) -> tuple[str, str]:
    constructions = clause.constructions
    if "future marker (ir a)" in constructions:
        return (
            "ir a (future marker)",
            "part of 'ir a' + infinitive, which marks the next verb as future",
        )
    if "ir a + infinitive" in constructions:
        return "near future (ir a + infinitivo)", "a plan or an action about to happen"
    if clause.kind == "predicative":
        return (
            "predicative complement",
            "describes the subject or object; it has no verb of its own",
        )
    if clause.mood == "imperative":
        return "imperative (imperativo)", "a command or request"
    if clause.finiteness != "finite":
        names = {"infinitive": "infinitivo", "gerund": "gerundio", "past participle": "participio"}
        return f"{clause.finiteness} ({names.get(clause.finiteness, '')})", (
            "a non-finite verb; its time comes from the main clause"
        )
    aspect = clause.aspect
    if clause.tense is None and clause.mood is None:
        return "verb (tense unknown)", "tense needs word features, which are missing here"
    if aspect == "progressive":
        return (
            f"{clause.tense or ''} progressive (estar + gerundio)".strip(),
            _ES_MEANING.get((clause.tense, aspect), "an action in progress"),
        )
    key_aspect = "simple" if aspect in ("simple",) else aspect
    spanish = _ES_NAMES.get((clause.tense, key_aspect, clause.mood))
    if clause.mood == "conditional":
        english = "conditional" if aspect == "simple" else f"conditional {aspect}"
        meaning = (
            "what would happen under a condition, or a polite request"
            if aspect == "simple"
            else "what would have happened in an unreal past situation"
        )
    elif clause.mood == "subjunctive":
        english = f"{clause.tense} {'' if aspect in ('simple', 'imperfective') else aspect + ' '}subjunctive"
        meaning = "a wish, doubt, emotion or unreal situation, usually after que"
    else:
        english = {
            ("past", "perfective"): "preterite",
            ("past", "imperfective"): "imperfect",
        }.get(
            (clause.tense, aspect),
            f"{clause.tense} {aspect}" if aspect != "simple" else f"{clause.tense} simple",
        )
        meaning = _ES_MEANING.get((clause.tense, aspect), "")
    name = f"{english} ({spanish})" if spanish else english
    if clause.modal:
        name += f", with '{clause.modal}'"
        meaning += f"; '{clause.modal}' adds {ES_MODALS[clause.modal]}"
    if "se-passive" in constructions:
        meaning += "; se-passive: the thing acted on is the grammatical subject"
    return name, meaning or "a finite verb"


def _frames(tree: _Tree, clauses: dict[int, Clause], language: str):
    agent_prepositions = {"by"} if language == "en" else {"por"}
    relative = {"who", "whom", "which", "that", "what", "que", "quien", "quienes", "cual"}

    def conjuncts(token_id):
        return [t.id for t in tree.kids(token_id, "conj")]

    for head_id, clause in clauses.items():
        passive = clause.voice == "passive"
        copular = clause.kind in ("copular", "predicative")
        for child in tree.kids(head_id):
            relation = child.deprel or ""
            base = _base(relation)
            preposition = None
            if relation in ("nsubj", "csubj") and passive:
                function = "patient-like"  # the parser missed the :pass subtype
            elif relation in ("nsubj", "csubj"):
                function = "subject" if copular else "agent-like"
            elif relation in ("nsubj:pass", "csubj:pass"):
                function = "patient-like"
            elif base == "obj":
                if language == "es" and _lower(child) == "se":
                    continue
                function = "patient-like"
            elif base == "iobj":
                if language == "es" and _lower(child) == "se":
                    continue
                function = "recipient"
            elif base == "obl":
                case = [c for c in tree.kids(child.id, "case")]
                preposition = " ".join(c.form for c in case) or None
                if relation == "obl:agent" or (
                    passive and preposition and preposition.lower() in agent_prepositions
                ):
                    function = "agent-like"
                else:
                    function = "oblique"
            elif base in ("ccomp", "xcomp"):
                function = "clausal complement"
            else:
                continue
            clause.arguments.append(
                Argument(
                    function,
                    relation,
                    child.id,
                    tree.phrase(child.id),
                    preposition,
                    None,
                    None,
                    conjuncts(child.id) if base in ("nsubj", "obj", "iobj", "csubj") else [],
                )
            )
    # Relative clauses: the antecedent replaces the relative pronoun.
    for head_id, clause in clauses.items():
        if clause.relation not in ("acl:relcl", "advcl:relcl"):
            continue
        antecedent = tree.tokens.get(tree.tokens[head_id].head)
        if antecedent is None:
            continue
        replaced = False
        for argument in clause.arguments:
            pronoun = tree.tokens[argument.token]
            if pronoun.feats.get("PronType") == "Rel" or (
                _lower(pronoun) in relative and pronoun.upos in ("PRON", "DET", "SCONJ")
            ):
                argument.token = antecedent.id
                argument.text = tree.phrase(antecedent.id)
                argument.via = "relative clause"
                argument.via_clause = None
                replaced = True
        if not replaced and not _has_subject(clause):
            _add_subject(
                clause, antecedent.id, tree, "relative clause", None, conjuncts(antecedent.id)
            )
    # Control and coordination, top-down so chains like "want to try to go" work.
    order = sorted(clauses, key=lambda i: _depth(tree, i))
    for head_id in order:
        clause = clauses[head_id]
        if _has_subject(clause) or clause.mood == "imperative":
            continue
        token = tree.tokens[head_id]
        governor = clauses.get(token.head)
        if governor is None:
            continue
        if token.deprel == "xcomp":
            controller = _first(governor, "obj") or _first(governor, "iobj") or _subject(governor)
            if controller is not None:
                _add_subject(
                    clause,
                    controller.token,
                    tree,
                    "xcomp",
                    governor.predicate,
                    controller.conjuncts,
                )
        elif token.deprel == "conj":
            subject = _subject(governor)
            if subject is not None:
                _add_subject(
                    clause, subject.token, tree, "conj", governor.predicate, subject.conjuncts
                )


def _depth(tree: _Tree, token_id: int) -> int:
    depth, seen = 0, set()
    while token_id and token_id not in seen:
        seen.add(token_id)
        token_id = tree.tokens[token_id].head or 0
        depth += 1
    return depth


def _has_subject(clause: Clause) -> bool:
    return any(_base(a.relation) in ("nsubj", "csubj") for a in clause.arguments)


def _subject(clause: Clause) -> Argument | None:
    for argument in clause.arguments:
        if _base(argument.relation) in ("nsubj", "csubj"):
            return argument
    return None


def _first(clause: Clause, relation: str) -> Argument | None:
    return next((a for a in clause.arguments if _base(a.relation) == relation), None)


def _add_subject(clause, token_id, tree, via, via_clause, conjunct_ids):
    passive = clause.voice == "passive"
    relation = "nsubj:pass" if passive else "nsubj"
    nominal = clause.kind in ("copular", "predicative")
    function = "patient-like" if passive else "subject" if nominal else "agent-like"
    clause.arguments.insert(
        0,
        Argument(
            function,
            relation,
            token_id,
            tree.phrase(token_id),
            None,
            via,
            via_clause,
            list(conjunct_ids),
        ),
    )


def clauses_payload(sentences: list[Sentence], offsets: list[int] | None = None) -> dict:
    """Clauses for several sentences as plain dicts.

    ``offsets`` shifts token ids (1-based within a sentence) to 0-based
    indices into a longer token list, the way the analysis payload counts.
    """
    language = (sentences[0].language or "en").split("-")[0].lower() if sentences else None
    if language not in SUPPORTED or not any(
        t.head is not None for s in sentences for t in s.tokens
    ):
        return {
            "status": "unavailable",
            "method": None,
            "note": "Clause analysis needs a dependency parse in English or Spanish.",
            "sentences": [],
        }
    result = []
    for index, sentence in enumerate(sentences):
        shift = offsets[index] if offsets else None
        clauses = []
        for clause in analyze_clauses(sentence):
            data = clause.to_dict()
            if shift is not None:
                data["token_index"] = clause.predicate - 1 + shift
                data["verb_group_indices"] = [i - 1 + shift for i in clause.verb_group]
                for argument in data["arguments"]:
                    argument["token_index"] = argument["token"] - 1 + shift
            clauses.append(data)
        result.append({"sentence_index": index, "clauses": clauses})
    sources = {c["input_source"] for s in result for c in s["clauses"]}
    status = "rule_over_predicted_parse" if "model" in sources else "rule"
    return {"status": status, "method": "ud_clause_rules", "note": NOTE, "sentences": result}
