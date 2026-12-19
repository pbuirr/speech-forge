"""One shared record of analysed text: sentences of tokens with UD-style fields.

Each component fills the fields it knows (lemma, UPOS, features, head,
relation) and records where each value came from, so a model prediction is
never mistaken for a treebank fact. The record converts to plain dicts (for
JSON) and to CoNLL-U (for treebank tools and evaluation).

Provenance sources:
    gold       hand-annotated data, e.g. a treebank test file
    corpus     looked up in a lexicon compiled from a treebank
    model      predicted by a trained model (HMM tagger, parser, ...)
    rule       a hand-written rule that is exact for its case (punctuation, digits)
    heuristic  a fallback guess (suffix rules, surface form as lemma)

Character offsets are Unicode code points into the original text, end
exclusive, the same as the ``span`` values in the analysis payload.

This module imports nothing from the rest of the package. The adapter reads
the plain dict from ``UnderstandingResult.to_dict(engine, checker)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

SOURCES = ("gold", "corpus", "model", "rule", "heuristic")
FIELDS = ("lemma", "upos", "feats", "head", "deprel")


@dataclass(frozen=True)
class Provenance:
    """Where one field value came from, with an optional confidence in [0, 1]."""

    source: str
    confidence: float | None = None

    def __post_init__(self):
        if self.source not in SOURCES:
            raise ValueError(f"Unknown provenance source: {self.source!r}")
        if self.confidence is not None and not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confidence must be in [0, 1]: {self.confidence!r}")

    def to_dict(self) -> dict:
        return {"source": self.source, "confidence": self.confidence}

    @classmethod
    def from_dict(cls, data: dict) -> Provenance:
        return cls(data["source"], data.get("confidence"))


@dataclass(frozen=True)
class Token:
    """One word. ``id`` is 1-based within its sentence; ``head`` 0 means root.

    The dataclass is frozen; ``feats``, ``misc`` and ``provenance`` are dicts
    by convention and should not be changed in place. Use ``with_field`` to
    get an extended copy.
    """

    id: int
    form: str
    start: int | None = None
    end: int | None = None
    lemma: str | None = None
    upos: str | None = None
    feats: dict[str, str] = field(default_factory=dict)
    head: int | None = None
    deprel: str | None = None
    misc: dict[str, str] = field(default_factory=dict)
    provenance: dict[str, Provenance] = field(default_factory=dict)

    def __post_init__(self):
        unknown = set(self.provenance) - set(FIELDS)
        if unknown:
            raise ValueError(f"Provenance for unknown fields: {sorted(unknown)}")

    def with_field(self, name: str, value, source: str, confidence: float | None = None) -> Token:
        """Return a copy with one field set and its provenance recorded."""
        if name not in FIELDS:
            raise ValueError(f"Not an annotation field: {name!r}")
        provenance = {**self.provenance, name: Provenance(source, confidence)}
        return replace(self, **{name: value, "provenance": provenance})

    def source_of(self, name: str) -> str | None:
        """The provenance source of a field, or None if nobody recorded one."""
        entry = self.provenance.get(name)
        return entry.source if entry else None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "form": self.form,
            "start": self.start,
            "end": self.end,
            "lemma": self.lemma,
            "upos": self.upos,
            "feats": dict(self.feats),
            "head": self.head,
            "deprel": self.deprel,
            "misc": dict(self.misc),
            "provenance": {k: v.to_dict() for k, v in self.provenance.items()},
        }

    @classmethod
    def from_dict(cls, data: dict) -> Token:
        return cls(
            id=data["id"],
            form=data["form"],
            start=data.get("start"),
            end=data.get("end"),
            lemma=data.get("lemma"),
            upos=data.get("upos"),
            feats=dict(data.get("feats") or {}),
            head=data.get("head"),
            deprel=data.get("deprel"),
            misc=dict(data.get("misc") or {}),
            provenance={
                k: Provenance.from_dict(v) for k, v in (data.get("provenance") or {}).items()
            },
        )


@dataclass(frozen=True)
class Sentence:
    """A sentence: its tokens, its text (if known) and its language code."""

    tokens: tuple[Token, ...]
    text: str | None = None
    language: str | None = None
    sent_id: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "tokens", tuple(self.tokens))
        for expected, token in enumerate(self.tokens, 1):
            if token.id != expected:
                raise ValueError("Token ids must run 1, 2, 3, ... within a sentence")
        for token in self.tokens:
            if token.head is not None and not 0 <= token.head <= len(self.tokens):
                raise ValueError(f"Head {token.head} is outside the sentence")

    def to_dict(self) -> dict:
        return {
            "sent_id": self.sent_id,
            "text": self.text,
            "language": self.language,
            "tokens": [t.to_dict() for t in self.tokens],
        }

    @classmethod
    def from_dict(cls, data: dict) -> Sentence:
        return cls(
            tokens=tuple(Token.from_dict(t) for t in data["tokens"]),
            text=data.get("text"),
            language=data.get("language"),
            sent_id=data.get("sent_id"),
        )


# Adapter from the understanding payload

_STATUS_SOURCE = {
    "corpus_attested": "corpus",
    "predicted": "model",
    "structural": "rule",
    "ambiguous": "heuristic",
    "heuristic": "heuristic",
    "surface": "heuristic",
}
# Rule-based features use lowercase names; the UD names are capitalised.
_RULE_FEATURES = (
    "number",
    "gender",
    "case",
    "tense",
    "person",
    "mood",
    "voice",
    "aspect",
    "degree",
)


def sentences_from_understanding(payload: dict) -> list[Sentence]:
    """Build sentences from ``UnderstandingResult.to_dict(engine, checker)``.

    Lemma and UPOS provenance follow the payload's ``root_status`` and
    ``pos_status``. Treebank features (``ud_features``) count as corpus
    evidence, or model evidence when the tagger chose between candidates;
    rule-based features count as heuristic. Heads and relations come from the
    parser, if one ran, and are model predictions. The UPOS confidence is the
    payload's ``confidence`` value, which is uncalibrated.
    """
    morphology = payload["morphology"]
    tokens = morphology["tokens"]
    language = payload.get("lang")
    arcs = {}
    for arc in (payload.get("syntax") or {}).get("arcs", []):
        arcs[arc["token_index"]] = arc
    ranges = [s["token_range"] for s in morphology.get("sentences") or []]
    texts = [s.get("text") for s in morphology.get("sentences") or []]
    if not ranges and tokens:
        ranges, texts = [[0, len(tokens)]], [payload.get("text")]
    sentences = []
    for (left, right), text in zip(ranges, texts):
        built = []
        for offset, raw in enumerate(tokens[left:right]):
            span = raw.get("span")
            token = Token(
                id=offset + 1,
                form=raw["surface"],
                start=span[0] if span else None,
                end=span[1] if span else None,
            )
            token = token.with_field(
                "lemma", raw.get("root"), _STATUS_SOURCE.get(raw.get("root_status"), "heuristic")
            )
            token = token.with_field(
                "upos",
                raw.get("pos"),
                _STATUS_SOURCE.get(raw.get("pos_status"), "heuristic"),
                raw.get("confidence"),
            )
            if raw.get("ud_features"):
                source = "model" if raw.get("method") == "corpus_context" else "corpus"
                token = token.with_field("feats", dict(raw["ud_features"]), source)
            else:
                rule_features = {
                    name.capitalize(): value
                    for name, value in (raw.get("features") or {}).items()
                    if name in _RULE_FEATURES
                }
                if rule_features:
                    token = token.with_field("feats", rule_features, "heuristic")
            arc = arcs.get(left + offset)
            if arc is not None:
                head = arc["head_token_index"]
                if head is None:
                    head = 0
                elif left <= head < right:
                    head = head - left + 1
                else:
                    head = None  # Arcs never cross sentences; ignore one that does.
                if head is not None:
                    confidence = arc.get("confidence")
                    token = token.with_field("head", head, "model", confidence)
                    token = token.with_field("deprel", arc.get("relation"), "model", confidence)
            built.append(token)
        sentences.append(Sentence(tuple(built), text, language))
    return sentences


# CoNLL-U


def _misc_items(token: Token) -> list[str]:
    items = []
    if token.start is not None and token.end is not None:
        items.append(f"TokenRange={token.start}:{token.end}")
    for key, value in token.misc.items():
        items.append(f"{key}={value}" if value is not None else key)
    if token.provenance:
        parts = []
        for name in FIELDS:
            entry = token.provenance.get(name)
            if entry is not None:
                part = f"{name}:{entry.source}"
                if entry.confidence is not None:
                    part += f":{entry.confidence!r}"
                parts.append(part)
        items.append("Provenance=" + ",".join(parts))
    return items


def to_conllu(sentences: list[Sentence]) -> str:
    """Write sentences as CoNLL-U.

    Offsets go in MISC as ``TokenRange=start:end`` and provenance as
    ``Provenance=field:source[:confidence],...``. XPOS and DEPS are written
    as ``_``.
    """

    def column(value):
        return "_" if value is None or value == "" else str(value)

    blocks = []
    for sentence in sentences:
        lines = []
        if sentence.sent_id is not None:
            lines.append(f"# sent_id = {sentence.sent_id}")
        if sentence.text is not None:
            lines.append(f"# text = {sentence.text}")
        if sentence.language is not None:
            lines.append(f"# language = {sentence.language}")
        for token in sentence.tokens:
            feats = "|".join(f"{k}={v}" for k, v in sorted(token.feats.items())) or "_"
            misc = "|".join(_misc_items(token)) or "_"
            lines.append(
                "\t".join(
                    [
                        str(token.id),
                        token.form,
                        column(token.lemma),
                        column(token.upos),
                        "_",
                        feats,
                        column(token.head),
                        column(token.deprel),
                        "_",
                        misc,
                    ]
                )
            )
        blocks.append("\n".join(lines) + "\n")
    return "\n".join(blocks)


def _parse_provenance(raw: str) -> dict[str, Provenance]:
    provenance = {}
    for part in raw.split(","):
        name, _, rest = part.partition(":")
        source, _, confidence = rest.partition(":")
        provenance[name] = Provenance(source, float(confidence) if confidence else None)
    return provenance


def from_conllu(text: str, default_source: str | None = None) -> list[Sentence]:
    """Read CoNLL-U into sentences.

    Multiword-token rows (``1-2``) and empty nodes (``1.1``) are skipped, as
    in ``linguistics.resources.read_conllu``. ``default_source`` (for example
    ``"gold"`` for a treebank file) is recorded for every filled field that
    has no ``Provenance`` entry in MISC.
    """
    if default_source is not None and default_source not in SOURCES:
        raise ValueError(f"Unknown provenance source: {default_source!r}")
    sentences = []
    comments: dict[str, str] = {}
    tokens: list[Token] = []

    def finish():
        if tokens:
            sentences.append(
                Sentence(
                    tuple(tokens),
                    comments.get("text"),
                    comments.get("language"),
                    comments.get("sent_id"),
                )
            )
        tokens.clear()
        comments.clear()

    for number, line in enumerate(text.lstrip("\ufeff").splitlines(), 1):
        if not line.strip():
            finish()
            continue
        if line.startswith("#"):
            key, sep, value = line[1:].partition("=")
            if sep:
                comments[key.strip()] = value.strip()
            continue
        columns = line.split("\t")
        if len(columns) != 10:
            raise ValueError(f"Line {number}: expected 10 tab-separated fields")
        token_id, form, lemma, upos, _, feats, head, deprel, _, misc = columns
        if "-" in token_id or "." in token_id:
            continue

        def value(raw):
            return None if raw == "_" else raw

        features = {}
        if feats != "_":
            for item in feats.split("|"):
                key, _, val = item.partition("=")
                features[key] = val
        extra, start, end, provenance = {}, None, None, {}
        if misc != "_":
            for item in misc.split("|"):
                key, sep, val = item.partition("=")
                if key == "TokenRange" and sep:
                    left, _, right = val.partition(":")
                    start, end = int(left), int(right)
                elif key == "Provenance" and sep:
                    provenance = _parse_provenance(val)
                else:
                    extra[key] = val if sep else None
        fields = {
            "lemma": value(lemma),
            "upos": value(upos),
            "feats": features,
            "head": None if head == "_" else int(head),
            "deprel": value(deprel),
        }
        if default_source is not None:
            for name, filled in fields.items():
                if filled not in (None, {}) and name not in provenance:
                    provenance[name] = Provenance(default_source)
        try:
            tokens.append(
                Token(
                    id=int(token_id),
                    form=form,
                    start=start,
                    end=end,
                    misc=extra,
                    provenance=provenance,
                    **fields,
                )
            )
        except ValueError as error:
            raise ValueError(f"Line {number}: {error}") from error
    finish()
    return sentences
