import pytest

from linguaforge.speech.itn import to_spoken, to_written

ENGLISH = [
    (
        "the meeting is on december twenty second at three thirty",
        "the meeting is on december 22nd at 3:30",
    ),
    ("it costs forty nine dollars and ninety nine cents", "it costs $49.99"),
    ("my flight leaves at seven fifteen from gate twelve", "my flight leaves at 7:15 from gate 12"),
    (
        "there were about two thousand five hundred people there",
        "there were about 2,500 people there",
    ),
    ("on tuesday october fifteen twenty twenty four", "on tuesday october 15, 2024"),
    ("it recorded ninety eight point six percent accuracy", "it recorded 98.6% accuracy"),
    ("version two point one", "version 2.1"),
    ("i was born in nineteen ninety nine", "i was born in 1999"),
    ("in two thousand five", "in 2005"),
    ("the twenty first century", "the 21st century"),
    ("we meet at nine oh five a m", "we meet at 9:05 a.m."),
    ("three million people", "3 million people"),
    # Left as words: small numbers, "a hundred", bare hours, ordinary words.
    ("one of the three of us", "one of the three of us"),
    ("a hundred people came", "a hundred people came"),
    ("call me at seven", "call me at seven"),
    ("may i come in", "may i come in"),
    ("the second time", "the second time"),
]

SPANISH = [
    ("nos vemos a las tres y media", "nos vemos a las 3:30"),
    ("a las ocho menos cuarto", "a las 7:45"),
    ("el veintidós de diciembre de dos mil veinticuatro", "el 22 de diciembre de 2024"),
    ("hay doscientos cincuenta y tres alumnos", "hay 253 alumnos"),
    ("el cincuenta por ciento", "el 50 %"),
    ("tres coma cinco metros", "3,5 metros"),
    ("en mil novecientos noventa y nueve", "en 1999"),
    ("tengo dos perros y once gatos", "tengo dos perros y 11 gatos"),
    ("un millón de personas", "un millón de personas"),
]


@pytest.mark.parametrize("spoken,written", ENGLISH)
def test_english_numbers_are_written_as_digits(spoken, written):
    assert to_written(spoken, "en") == written


@pytest.mark.parametrize("spoken,written", SPANISH)
def test_spanish_numbers_are_written_as_digits(spoken, written):
    assert to_written(spoken, "es") == written


@pytest.mark.parametrize("spoken,written", ENGLISH + [("one hundred and five", "105")])
def test_written_english_reads_back_as_the_same_number(spoken, written):
    # The reading can differ ("one hundred five"), but it must write back the same way.
    assert to_written(to_spoken(written, "en"), "en") == written


@pytest.mark.parametrize("spoken,written", SPANISH)
def test_written_spanish_reads_back(spoken, written):
    assert to_written(to_spoken(written, "es"), "es") == written


def test_numbers_that_cannot_be_read_out_are_refused():
    assert to_spoken("covid-19 cases", "en") is None
    assert to_spoken("the 1.000.000 mark", "es") is None


def test_to_spoken_reads_every_ordinal():
    from linguaforge.speech.itn import to_spoken

    assert to_spoken("the 20th time", "en") == "the twentieth time"
    assert to_spoken("on the 90th day", "en") == "on the ninetieth day"
    assert to_spoken("the 21st time", "en") == "the twenty first time"
    assert to_spoken("our 100th show", "en") is None  # left out of training text
