import pytest

from linguaforge.linguistics.grammar import GrammarChecker, PassiveVoiceRule
from linguaforge.linguistics.register import register_notes
from test_morphology_integration import http_json


def passives(text, parse=None):
    return [e.span for e in PassiveVoiceRule().check(text, parse=parse)]


@pytest.mark.parametrize(
    "text",
    ["I was tired after work.", "She is interested in music.", "They were married in May."],
)
def test_fallback_skips_adjectival_participles(text):
    assert passives(text) == []


def test_fallback_keeps_real_passives_and_agent_phrases():
    assert passives("The cake was eaten quickly.") == [(9, 18)]
    assert passives("I was surprised by the result.") == [(2, 15)]


def arcs(text, labelled):
    """Parse dict from (word, head_index, relation, pos) tuples."""
    out, tokens, position = [], [], 0
    for index, (word, head, relation, pos) in enumerate(labelled):
        start = text.index(word, position)
        position = start + len(word)
        out.append(
            {
                "token_index": index,
                "head_token_index": head,
                "relation": relation,
                "span": [start, position],
            }
        )
        tokens.append({"surface": word, "pos": pos})
    return {"arcs": out, "tokens": tokens}


def test_parse_decides_over_the_regex():
    text = "The door was closed."
    copula = arcs(
        text,
        [
            ("The", 1, "det", "DET"),
            ("door", 3, "nsubj", "NOUN"),
            ("was", 3, "cop", "AUX"),
            ("closed", None, "root", "ADJ"),
        ],
    )
    assert passives(text, copula) == []
    passive = arcs(
        text,
        [
            ("The", 1, "det", "DET"),
            ("door", 3, "nsubj:pass", "NOUN"),
            ("was", 3, "aux:pass", "AUX"),
            ("closed", None, "root", "VERB"),
        ],
    )
    assert passives(text, passive) == [(9, 19)]
    # A parse can confirm a passive even for a word on the adjective list.
    text = "He was tired by the long climb."
    labelled = arcs(
        text,
        [
            ("He", 2, "nsubj:pass", "PRON"),
            ("was", 2, "aux:pass", "AUX"),
            ("tired", None, "root", "VERB"),
        ],
    )
    assert passives(text, labelled) == [(3, 12)]


def test_parse_finds_passive_the_regex_misses():
    text = "The results got published."
    labelled = arcs(
        text,
        [
            ("The", 1, "det", "DET"),
            ("results", 3, "nsubj:pass", "NOUN"),
            ("got", 3, "aux:pass", "AUX"),
            ("published", None, "root", "VERB"),
        ],
    )
    assert passives(text, labelled) == [(12, 25)]


def test_checker_passes_parse_only_to_rules_that_use_it():
    text = "The door was closed."
    copula = arcs(
        text,
        [
            ("The", 1, "det", "DET"),
            ("door", 3, "nsubj", "NOUN"),
            ("was", 3, "cop", "AUX"),
            ("closed", None, "root", "ADJ"),
        ],
    )
    result = GrammarChecker().check(text, "en", parse=copula)
    assert not result.failed_rules
    assert "EN_PASSIVE" not in {e.rule_id for e in result.errors}
    assert "EN_PASSIVE" in {e.rule_id for e in GrammarChecker().check(text, "en").errors}


def tokens(text):
    return [{"surface": w} for w in text.replace("?", " ?").replace(".", " .").split()]


@pytest.mark.parametrize(
    "lang,text,forms",
    [
        ("es", "Usted habla y tú hablas .", {"usted", "tú"}),
        ("es", "¿ Vosotros habláis ? Ustedes hablan .", {"vosotros", "ustedes"}),
        ("es", "Vos sos de acá .", {"vos"}),
        ("fr", "Tu parles et vous parlez .", {"tu", "vous"}),
        ("de", "Du bist nett . Können Sie mir helfen ?", {"du", "Sie"}),
        ("pt", "Você fala e tu falas . O senhor quer café ?", {"você", "tu", "o senhor"}),
        ("es", "La casa es grande .", set()),
    ],
)
def test_register_notes_by_pronoun(lang, text, forms):
    notes = register_notes(tokens(text), lang)["notes"]
    assert {n["form"] for n in notes} == forms
    assert all(n["provenance"] == "rule" for n in notes)


def test_usted_note_mentions_third_person_agreement():
    note = register_notes(tokens("Usted habla ."), "es")["notes"][0]["note"]
    assert "third-person" in note and "usted habla" in note


def test_vos_note_is_not_argentina_only():
    note = register_notes(tokens("Vos sos ."), "es")["notes"][0]["note"]
    assert "Uruguay" in note and "Central America" in note


def test_ud_features_take_priority_and_vosotros_ending_counts():
    toks = [
        {"surface": "habla", "ud_features": {"Person": "2", "Polite": "Form", "Number": "Sing"}},
        {"surface": "comisteis"},
        {"surface": "habláis"},
    ]
    notes = {n["form"]: n for n in register_notes(toks, "es")["notes"]}
    assert notes["usted"]["evidence"] == ["ud_features"]
    assert notes["vosotros"]["surfaces"] == ["habláis"]


def test_lowercase_german_sie_is_not_formal():
    assert register_notes(tokens("Ich glaube , dass sie kommt ."), "de")["notes"] == []


def test_english_you_note_when_translating():
    notes = register_notes(tokens("Can you help me ?"), "en", "es-MX")["notes"]
    assert notes[0]["target_language"] == "es" and "usted" in notes[0]["note"]
    assert register_notes(tokens("Can you help me ?"), "en", "tr")["notes"] == []
    assert register_notes(tokens("Can you help me ?"), "en")["notes"] == []


def test_analyze_endpoint_returns_register_field():
    payload = http_json("/api/analyze", {"text": "¿Usted habla inglés?", "lang": "es"})
    assert [n["form"] for n in payload["register"]["notes"]] == ["usted"]
    payload = http_json("/api/analyze", {"text": "Can you help?", "lang": "en", "target": "fr"})
    assert payload["register"]["notes"][0]["form"] == "you"
    payload = http_json("/api/analyze", {"text": "Can you help?", "lang": "en", "target": 5})
    assert payload["register"]["notes"] == []


def test_detect_endpoint_reports_regional_cues():
    payload = http_json("/api/detect", {"text": "¿Vosotros habláis español? Tenéis que venir."})
    assert payload["regional_cues"]["strength"] == "moderate"
    assert payload["regional_cues"]["method"] == "rule"
