import pytest

from linguaforge.linguistics.morphology import (
    AGGLUTINATIVE,
    FUSIONAL,
    ISOLATING,
    POS,
    SUFFIX_RULES,
    MorphologyEngine,
    POSTagger,
    morphological_typology,
    typology_note,
)


def fallback_tag(word, lang):
    return POSTagger().tag([word], lang)[0][1]


@pytest.mark.parametrize(
    "word, lang, expected",
    [
        ("hablar", "es", "VERB"),
        ("comer", "es", "VERB"),
        ("rápidamente", "es", "ADV"),
        ("famoso", "es", "ADJ"),
        ("popular", "es", "ADJ"),
        ("similar", "es", "ADJ"),
        ("rapidement", "fr", "ADV"),
        ("lentement", "fr", "ADV"),
        ("vraiment", "fr", "ADV"),
        ("gouvernement", "fr", "NOUN"),
        ("changement", "fr", "NOUN"),
    ],
)
def test_fallback_suffix_order(word, lang, expected):
    assert fallback_tag(word, lang) == expected


def test_fallback_uses_ud_tags_for_function_words():
    assert fallback_tag("in", "en") == "ADP"
    assert fallback_tag("and", "en") == "CCONJ"
    assert fallback_tag("de", "es") == "ADP"
    assert POS.PREP == "ADP" and POS.CONJ == "CCONJ"


def test_suffix_rule_features_do_not_make_known_false_claims():
    for pattern, _, feats, lang in SUFFIX_RULES:
        if lang == "ru":
            assert not pattern.search("quickly")
        if lang == "de" and pattern.search("ergebnis"):
            assert "gender" not in feats
        if feats.get("mood") == "Cnd":
            assert "tense" not in feats
    finnish = [p.pattern for p, _, _, lang in SUFFIX_RULES if lang == "fi"]
    assert "nen$|nen$" not in finnish


@pytest.mark.parametrize(
    "code, expected",
    [
        ("lo", "isolating"),
        ("km", "isolating"),
        ("yo", "isolating"),
        ("my", "isolating"),
        ("lv", "fusional"),
        ("lt", "fusional"),
        ("ja", "agglutinative"),
        ("tl", "agglutinative"),
        ("am", "templatic"),
        ("ar", "templatic"),
        ("tr", "agglutinative"),
        ("es", "fusional"),
    ],
)
def test_typology_labels(code, expected):
    assert morphological_typology(code) == expected


def test_typology_sets_do_not_overlap():
    assert not (AGGLUTINATIVE & ISOLATING)
    assert not (AGGLUTINATIVE & FUSIONAL)
    assert not (FUSIONAL & ISOLATING)


def test_typology_note_is_a_tendency():
    note = typology_note("ja-JP")
    assert note.startswith("Mostly agglutinative")
    assert "tendency" in note
    assert typology_note("xx") is None


@pytest.mark.parametrize("word", ["corner", "reality", "ready", "older", "uncle"])
def test_no_affix_guesses_without_corpus_resource(word):
    analysis = MorphologyEngine().analyze_word(word, "en")
    assert analysis.morphemes == []
    assert analysis.root == word
    assert analysis.method == "unavailable"
