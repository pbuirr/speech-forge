"""Clause tense/aspect/mood/voice and frames over hand-built UD trees."""

from pathlib import Path

import pytest

from linguaforge.core.annotation import Sentence, Token, from_conllu
from linguaforge.linguistics.clauses import analyze_clauses, clauses_payload
from linguaforge.linguistics.understanding import clause_analysis

ROOT = Path(__file__).resolve().parents[1]

PRES3 = "Mood=Ind|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin"
PAST = "Mood=Ind|Tense=Past|VerbForm=Fin"
PART = "Tense=Past|VerbForm=Part"
PASS = "Tense=Past|VerbForm=Part|Voice=Pass"


def build(spec, language="en", features=True, source=None):
    """Tokens as form/lemma/UPOS/head/relation[/Feat=Val|...]."""
    tokens = []
    for index, item in enumerate(spec.split(), 1):
        form, lemma, upos, head, relation, *rest = item.split("/")
        feats = {}
        if features and rest and rest[0]:
            feats = dict(pair.split("=") for pair in rest[0].split("|"))
        token = Token(index, form, lemma=lemma, upos=upos, feats=feats)
        if source:
            token = token.with_field("head", int(head), source).with_field(
                "deprel", relation, source
            )
        else:
            token = Token(
                index, form, lemma=lemma, upos=upos, feats=feats, head=int(head), deprel=relation
            )
        tokens.append(token)
    return Sentence(tuple(tokens), language=language)


def clause(spec, predicate, **kwargs):
    found = {c.predicate: c for c in analyze_clauses(build(spec, **kwargs))}
    return found[predicate]


def frame(c):
    return sorted((a.function, a.text, a.via) for a in c.arguments)


@pytest.mark.parametrize("features", [True, False])
def test_future_perfect_and_learner_explanation(features):
    c = clause(
        "She/she/PRON/4/nsubj will/will/AUX/4/aux/VerbForm=Fin have/have/AUX/4/aux/VerbForm=Inf "
        f"gone/go/VERB/0/root/{PART} ././PUNCT/4/punct",
        4,
        features=features,
    )
    assert (c.tense, c.aspect, c.voice, c.mood) == ("future", "perfect", "active", "indicative")
    assert (
        c.explanation == "will have gone: future perfect. An action complete before a future time."
    )
    assert c.source == "rule"


@pytest.mark.parametrize("features", [True, False])
def test_negated_passive_maps_by_phrase_to_agent(features):
    c = clause(
        "The/the/DET/2/det letter/letter/NOUN/5/nsubj:pass was/be/AUX/5/aux:pass/"
        + PAST
        + " not/not/PART/5/advmod/Polarity=Neg written/write/VERB/0/root/"
        + PASS
        + " by/by/ADP/7/case Ann/Ann/PROPN/5/obl:agent",
        5,
        features=features,
    )
    assert (c.tense, c.voice, c.negated) == ("past", "passive", True)
    assert c.label == "negative past simple, passive"
    assert frame(c) == [("agent-like", "by Ann", None), ("patient-like", "The letter", None)]


def test_passive_subject_without_subtype_is_still_patient_like():
    c = clause(
        "He/he/PRON/3/nsubj was/be/AUX/3/aux:pass/" + PAST + " invited/invite/VERB/0/root/" + PASS,
        3,
    )
    assert frame(c) == [("patient-like", "He", None)]


def test_perfect_progressive_question_and_modal():
    c = clause(
        "Have/have/AUX/4/aux you/you/PRON/4/nsubj been/be/AUX/4/aux waiting/wait/VERB/0/root "
        "?/?/PUNCT/4/punct",
        4,
        features=False,
    )
    assert (c.tense, c.aspect, c.question) == ("present", "perfect progressive", True)
    c = clause(
        "She/she/PRON/4/nsubj should/should/AUX/4/aux have/have/AUX/4/aux told/tell/VERB/0/root "
        "me/I/PRON/4/obj",
        4,
        features=False,
    )
    assert (c.modal, c.aspect, c.tense) == ("should", "perfect", None)
    assert c.label == "modal 'should' + perfect"
    c = clause(
        "They/they/PRON/4/nsubj would/would/AUX/4/aux have/have/AUX/4/aux won/win/VERB/0/root",
        4,
        features=False,
    )
    assert (c.mood, c.label) == ("conditional", "conditional perfect")


def test_imperative_with_and_without_features():
    spec = "Do/do/AUX/3/aux/Mood=Imp|VerbForm=Fin n't/not/PART/3/advmod touch/touch/VERB/0/root that/that/PRON/3/obj"
    for features in (True, False):
        c = clause(spec, 3, features=features)
        assert (c.mood, c.negated, c.question) == ("imperative", True, False)
        assert frame(c) == [("patient-like", "that", None)]


def test_be_going_to_marks_the_infinitive_as_future():
    clauses = analyze_clauses(
        build(
            "We/we/PRON/3/nsubj were/be/AUX/3/aux going/go/VERB/0/root to/to/PART/5/mark "
            "call/call/VERB/3/xcomp",
            features=False,
        )
    )
    going, call = clauses
    assert "future marker (be going to)" in going.constructions
    assert call.tense == "future in the past"
    assert call.form == "were going to call"
    assert frame(call) == [("agent-like", "We", "xcomp")]


def test_control_coordination_and_relative_clauses():
    # Students who are caught cheating will be expelled.
    clauses = {
        c.predicate: c
        for c in analyze_clauses(
            build(
                "Students/student/NOUN/8/nsubj:pass who/who/PRON/4/nsubj:pass/PronType=Rel "
                f"are/be/AUX/4/aux:pass caught/catch/VERB/1/acl:relcl/{PASS} "
                "cheating/cheat/VERB/4/xcomp/VerbForm=Ger will/will/AUX/8/aux "
                f"be/be/AUX/8/aux:pass expelled/expel/VERB/0/root/{PASS}"
            )
        )
    }
    assert frame(clauses[4]) == [
        ("clausal complement", "cheating", None),
        ("patient-like", "Students", "relative clause"),
    ]
    assert frame(clauses[5]) == [("agent-like", "Students", "xcomp")]
    assert clauses[5].finiteness == "-ing form"
    assert frame(clauses[8]) == [("patient-like", "Students", None)]
    # They asked him to help: object control.
    c = clause(
        "They/they/PRON/2/nsubj asked/ask/VERB/0/root him/he/PRON/2/obj to/to/PART/5/mark "
        "help/help/VERB/2/xcomp/VerbForm=Inf",
        5,
    )
    assert frame(c) == [("agent-like", "him", "xcomp")]
    assert c.form == "to help"
    # She has cooked and cleaned: the conjunct shares the subject and the auxiliary.
    c = clause(
        f"She/she/PRON/3/nsubj has/have/AUX/3/aux cooked/cook/VERB/0/root/{PART} "
        f"and/and/CCONJ/5/cc cleaned/clean/VERB/3/conj/{PART}",
        5,
    )
    assert (c.tense, c.aspect) == ("present", "perfect")
    assert "shares auxiliaries" in c.constructions
    assert frame(c) == [("agent-like", "She", "conj")]


def test_copular_and_predicative_clauses():
    c = clause(
        "Is/be/AUX/4/cop she/she/PRON/4/nsubj a/a/DET/4/det doctor/doctor/NOUN/0/root ?/?/PUNCT/4/punct",
        4,
    )
    assert (c.kind, c.question, c.form) == ("copular", True, "Is doctor")
    assert frame(c) == [("subject", "she", None)]
    c = clause("She/she/PRON/2/nsubj seems/seem/VERB/0/root happy/happy/ADJ/2/xcomp", 3)
    assert c.kind == "predicative"
    assert frame(c) == [("subject", "She", "xcomp")]


def test_recipient_and_oblique():
    c = clause(
        "He/he/PRON/2/nsubj gave/give/VERB/0/root her/she/PRON/2/iobj a/a/DET/5/det "
        "book/book/NOUN/2/obj in/in/ADP/7/case Rome/Rome/PROPN/2/obl",
        2,
    )
    assert frame(c) == [
        ("agent-like", "He", None),
        ("oblique", "in Rome", None),
        ("patient-like", "a book", None),
        ("recipient", "her", None),
    ]
    assert next(a for a in c.arguments if a.function == "oblique").preposition == "in"


ES_PRES1 = "Mood=Ind|Number=Sing|Person=1|Tense=Pres|VerbForm=Fin"


def test_spanish_periphrases():
    c = clause(
        f"He/haber/AUX/2/aux/{ES_PRES1} comido/comer/VERB/0/root/{PART} pan/pan/NOUN/2/obj",
        2,
        language="es",
    )
    assert c.label == "present perfect (pretérito perfecto compuesto)"
    assert "subject left out; the ending shows 1st person singular" in c.constructions
    c = clause(
        "Estamos/estar/AUX/2/aux/Mood=Ind|Number=Plur|Person=1|Tense=Pres|VerbForm=Fin "
        "cantando/cantar/VERB/0/root/VerbForm=Ger",
        2,
        language="es",
    )
    assert (c.tense, c.aspect) == ("present", "progressive")
    c = clause(
        f"Voy/ir/AUX/3/aux/{ES_PRES1} a/a/ADP/3/mark comer/comer/VERB/0/root/VerbForm=Inf",
        3,
        language="es",
    )
    assert (c.tense, c.form) == ("future", "Voy a comer")
    assert c.label.startswith("near future")
    c = clause(
        "Habíamos/haber/AUX/2/aux/Mood=Ind|Number=Plur|Person=1|Tense=Imp|VerbForm=Fin "
        f"terminado/terminar/VERB/0/root/{PART}",
        2,
        language="es",
    )
    assert c.label == "past perfect (pretérito pluscuamperfecto)"


def test_spanish_tenses_moods_and_voice():
    c = clause(
        "jugaba/jugar/VERB/0/root/Mood=Ind|Number=Sing|Person=1|Tense=Imp|VerbForm=Fin "
        "mucho/mucho/ADV/1/advmod",
        1,
        language="es",
    )
    assert (c.tense, c.aspect, c.label) == (
        "past",
        "imperfective",
        "imperfect (pretérito imperfecto)",
    )
    c = clause(
        "Quiero/querer/VERB/0/root/" + ES_PRES1 + " que/que/SCONJ/3/mark "
        "vengas/venir/VERB/1/ccomp/Mood=Sub|Number=Sing|Person=2|Tense=Pres|VerbForm=Fin",
        3,
        language="es",
    )
    assert (c.mood, c.tense) == ("subjunctive", "present")
    assert "presente de subjuntivo" in c.label
    c = clause(
        "comería/comer/VERB/0/root/Mood=Cnd|Number=Sing|Person=1|VerbForm=Fin",
        1,
        language="es",
    )
    assert c.mood == "conditional"
    c = clause(
        "La/el/DET/2/det carta/carta/NOUN/4/nsubj:pass "
        "fue/ser/AUX/4/aux:pass/Mood=Ind|Number=Sing|Person=3|Tense=Past|VerbForm=Fin "
        "escrita/escribir/VERB/0/root/Tense=Past|VerbForm=Part|Voice=Pass "
        "por/por/ADP/6/case Ana/Ana/PROPN/4/obl:agent",
        4,
        language="es",
    )
    assert (c.voice, c.aspect) == ("passive", "perfective")
    assert frame(c) == [("agent-like", "por Ana", None), ("patient-like", "La carta", None)]
    c = clause(
        "Se/se/PRON/2/expl:pass venden/vender/VERB/0/root/Mood=Ind|Number=Plur|Person=3|Tense=Pres|VerbForm=Fin "
        "casas/casa/NOUN/2/nsubj",
        2,
        language="es",
    )
    assert c.voice == "passive" and "se-passive" in c.constructions
    assert frame(c) == [("patient-like", "casas", None)]
    c = clause(
        "No/no/ADV/2/advmod/Polarity=Neg sé/saber/VERB/0/root", 2, language="es", features=False
    )
    assert c.negated and c.label.startswith("negative verb (tense unknown)")


def test_provenance_unsupported_languages_and_missing_parse():
    sentence = build("Dogs/dog/NOUN/2/nsubj bark/bark/VERB/0/root", source="model")
    (c,) = analyze_clauses(sentence)
    assert (c.source, c.input_source) == ("rule", "model")
    assert (
        analyze_clauses(build("Kedi/kedi/NOUN/2/nsubj uyudu/uyu/VERB/0/root", language="tr")) == []
    )
    unparsed = Sentence((Token(1, "Dogs"), Token(2, "bark")), language="en")
    assert analyze_clauses(unparsed) == []
    assert clauses_payload([unparsed])["status"] == "unavailable"
    payload = clauses_payload([sentence], [5])
    assert payload["status"] == "rule_over_predicted_parse"
    data = payload["sentences"][0]["clauses"][0]
    assert data["token_index"] == 6 and data["arguments"][0]["token_index"] == 5


def test_understanding_payload_gets_clauses_from_the_parse():
    tokens = [
        {
            "surface": "Dogs",
            "root": "dog",
            "root_status": "corpus_attested",
            "pos": "NOUN",
            "pos_status": "corpus_attested",
            "span": [0, 4],
            "ud_features": {"Number": "Plur"},
        },
        {
            "surface": "barked",
            "root": "bark",
            "root_status": "corpus_attested",
            "pos": "VERB",
            "pos_status": "corpus_attested",
            "span": [5, 11],
            "ud_features": {"Tense": "Past", "VerbForm": "Fin", "Mood": "Ind"},
        },
    ]
    payload = {
        "lang": "en",
        "text": "Dogs barked",
        "morphology": {
            "tokens": tokens,
            "sentences": [{"token_range": [0, 2], "text": "Dogs barked"}],
        },
        "syntax": {
            "arcs": [
                {"token_index": 0, "head_token_index": 1, "relation": "nsubj"},
                {"token_index": 1, "head_token_index": None, "relation": "root"},
            ]
        },
    }
    result = clause_analysis(payload)
    (only,) = result["sentences"][0]["clauses"]
    assert only["label"] == "past simple" and only["token_index"] == 1
    assert only["arguments"][0]["function"] == "agent-like"
    assert clause_analysis({**payload, "syntax": None})["status"] == "unavailable"


def test_hand_checked_set_stays_accurate():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "evaluate_clauses", ROOT / "scripts" / "analysis" / "evaluate_clauses.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sentences = [
        Sentence(s.tokens, s.text, "en", s.sent_id)
        for s in from_conllu((ROOT / "data/eval/clauses_en.conllu").read_text(encoding="utf-8"))
    ]
    rows = module.read_gold_labels(ROOT / "data/eval/clauses_en.tsv")
    assert len(rows) >= 60
    for transform in (None, module.strip_features):
        report = module.evaluate_gold_set(sentences, rows, transform)
        assert report["clause_found"] == 1.0
        assert report["tam_all_fields_and_frame_correct"] >= 0.95
