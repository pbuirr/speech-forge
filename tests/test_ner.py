"""Entity masking used before translation."""

from linguaforge.translation.ner import EntityProtector


def test_docstring_example():
    ep = EntityProtector(src_lang="en")
    masked, entities = ep.mask("I met Anna in Berlin in 2003.")
    assert masked == "I met NE_0 in NE_1 in NE_2."
    assert entities == ["Anna", "Berlin", "2003"]
    restored = ep.restore("Conocí a NE_0 en NE_1 en NE_2.", entities)
    assert restored == "Conocí a Anna en Berlin en 2003."


def test_german_nouns_are_not_masked_by_capitalisation():
    ep = EntityProtector(src_lang="de")
    assert ep.mask("Tesla verkauft Autos in Berlin") == ("Tesla verkauft Autos in Berlin", [])
    masked, entities = ep.mask("Ich habe 2003 bei BMW in München gearbeitet")
    assert masked == "Ich habe NE_0 bei NE_1 in München gearbeitet"
    assert entities == ["2003", "BMW"]


def test_mixed_case_names_are_masked_in_any_language():
    assert EntityProtector(src_lang="de").mask("Ich kaufe ein iPhone")[1] == ["iPhone"]


def test_word_after_sentence_end_is_not_masked():
    masked, entities = EntityProtector(src_lang="en").mask("We met in May. The weather was nice!")
    assert masked == "We met in NE_0. The weather was nice!"
    assert entities == ["May"]
    masked, _ = EntityProtector(src_lang="en").mask('He said "Stop!" Then he left.')
    assert "Then" in masked


def test_abbreviation_does_not_start_a_sentence():
    _, entities = EntityProtector(src_lang="en").mask("Then Mr. Smith arrived.")
    assert "Smith" in entities
