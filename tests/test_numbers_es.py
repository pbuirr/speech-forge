import pytest

from linguaforge.speech.numbers_es import number_to_words, spell_numbers


@pytest.mark.parametrize(
    "n, words",
    [
        (0, "cero"),
        (16, "dieciséis"),
        (22, "veintidós"),
        (35, "treinta y cinco"),
        (100, "cien"),
        (101, "ciento uno"),
        (115, "ciento quince"),
        (500, "quinientos"),
        (1000, "mil"),
        (1990, "mil novecientos noventa"),
        (2024, "dos mil veinticuatro"),
        (21000, "veintiún mil"),
        (1_000_000, "un millón"),
        (3_500_000, "tres millones quinientos mil"),
        (21_000_000, "veintiún millones"),
    ],
)
def test_number_to_words(n, words):
    assert number_to_words(n) == words


def test_spells_only_certain_readings():
    assert spell_numbers("Tengo 3 gatos y 15 perros") == "Tengo tres gatos y quince perros"
    assert spell_numbers("subió un 40 % este año") == "subió un cuarenta por ciento este año"
    assert spell_numbers("nació en 1990.") == "nació en mil novecientos noventa."
    assert spell_numbers("el año 2021 fue duro") == "el año dos mil veintiuno fue duro"
    # Gender depends on the noun: veintiuna/veintiún, doscientas/doscientos.
    assert spell_numbers("hay 21 casas") is None
    assert spell_numbers("vinieron 200 personas") is None
    assert spell_numbers("unas 1990 personas") is None  # not after a year word
    # Separators, decimals, ordinals, times, codes and leading zeros: unclear.
    for text in ("1.500 euros", "3,5 kilos", "el 2º piso", "a las 10:30", "A4", "007"):
        assert spell_numbers(text) is None
    assert spell_numbers("sin números") == "sin números"


def test_spanish_alphabet_keeps_accents_and_drops_punctuation_and_digits():
    from linguaforge.speech.corpus import lexical_normalization_loss
    from linguaforge.speech.tokenizer import CharTokenizer, normalize_text

    assert normalize_text("¿Qué pasó, Muñoz? ¡Pingüino!", "spanish") == "qué pasó muñoz pingüino"
    # Decomposed accents (e + combining acute) become the composed letter.
    assert normalize_text("cafe\u0301", "spanish") == "café"
    tok = CharTokenizer("spanish")
    assert tok.decode(tok.encode("Él habló")) == "él habló"
    assert len(tok._char_to_id) == len(CharTokenizer()._char_to_id) + 7
    # English tokenizers are unchanged; a digit is a lossy Spanish transcript.
    assert CharTokenizer().decode(CharTokenizer().encode("él")) == "l"
    assert lexical_normalization_loss("tengo 3 gatos", tok)
    assert not lexical_normalization_loss("¿Tengo tres gatos?", tok)
