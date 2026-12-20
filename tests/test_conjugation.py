import pytest

from linguaforge.linguistics import conjugation
from linguaforge.linguistics.conjugation import (
    PERSON_NOTES,
    PERSONS,
    PREDICTED_LABEL,
    TENSE_NAMES,
    conjugate,
    known_verbs,
    lookup_form,
)


@pytest.fixture
def rule_predictions():
    """Predicted tables from the regular-pattern rules, whatever model is on disk."""
    conjugation.set_inflection_model(None)
    yield
    conjugation.set_inflection_model(path=conjugation.DEFAULT_MODEL_PATH)


def forms(verb, tense):
    return conjugate(verb).tenses[tense]


@pytest.mark.parametrize(
    "verb, tense, expected",
    [
        ("sentir", "present", ["siento", "sientes", "siente", "sentimos", "sentís", "sienten"]),
        ("sentir", "preterite", ["sentí", "sentiste", "sintió", "sentimos", "sentisteis", "sintieron"]),
        ("contar", "present", ["cuento", "cuentas", "cuenta", "contamos", "contáis", "cuentan"]),
        ("jugar", "present", ["juego", "juegas", "juega", "jugamos", "jugáis", "juegan"]),
        ("jugar", "preterite", ["jugué", "jugaste", "jugó", "jugamos", "jugasteis", "jugaron"]),
        ("servir", "subjunctive", ["sirva", "sirvas", "sirva", "sirvamos", "sirváis", "sirvan"]),
        ("leer", "preterite", ["leí", "leíste", "leyó", "leímos", "leísteis", "leyeron"]),
        ("huir", "present", ["huyo", "huyes", "huye", "huimos", "huis", "huyen"]),
        ("buscar", "preterite", ["busqué", "buscaste", "buscó", "buscamos", "buscasteis", "buscaron"]),
        ("llegar", "subjunctive", ["llegue", "llegues", "llegue", "lleguemos", "lleguéis", "lleguen"]),
        ("empezar", "present", ["empiezo", "empiezas", "empieza", "empezamos", "empezáis", "empiezan"]),
        ("empezar", "preterite", ["empecé", "empezaste", "empezó", "empezamos", "empezasteis", "empezaron"]),
        ("conocer", "present", ["conozco", "conoces", "conoce", "conocemos", "conocéis", "conocen"]),
        ("coger", "subjunctive", ["coja", "cojas", "coja", "cojamos", "cojáis", "cojan"]),
        ("construir", "subjunctive", ["construya", "construyas", "construya", "construyamos", "construyáis", "construyan"]),
        ("averiguar", "preterite", ["averigüé", "averiguaste", "averiguó", "averiguamos", "averiguasteis", "averiguaron"]),
        ("elegir", "present", ["elijo", "eliges", "elige", "elegimos", "elegís", "eligen"]),
        ("enviar", "present", ["envío", "envías", "envía", "enviamos", "enviáis", "envían"]),
        ("conducir", "preterite", ["conduje", "condujiste", "condujo", "condujimos", "condujisteis", "condujeron"]),
        ("dormir", "preterite", ["dormí", "dormiste", "durmió", "dormimos", "dormisteis", "durmieron"]),
        ("llevar", "subjunctive", ["lleve", "lleves", "lleve", "llevemos", "llevéis", "lleven"]),
        ("traer", "present", ["traigo", "traes", "trae", "traemos", "traéis", "traen"]),
        ("necesitar", "present", ["necesito", "necesitas", "necesita", "necesitamos", "necesitáis", "necesitan"]),
        ("preguntar", "present", ["pregunto", "preguntas", "pregunta", "preguntamos", "preguntáis", "preguntan"]),
        ("recordar", "present", ["recuerdo", "recuerdas", "recuerda", "recordamos", "recordáis", "recuerdan"]),
        ("entender", "present", ["entiendo", "entiendes", "entiende", "entendemos", "entendéis", "entienden"]),
    ],
)  # fmt: skip
def test_tables(verb, tense, expected):
    assert forms(verb, tense) == expected


@pytest.mark.parametrize(
    "verb, gerund, participle",
    [
        ("leer", "leyendo", "leído"),
        ("huir", "huyendo", "huido"),
        ("sentir", "sintiendo", "sentido"),
        ("servir", "sirviendo", "servido"),
        ("morir", "muriendo", "muerto"),
        ("escribir", "escribiendo", "escrito"),
    ],
)
def test_nonfinite_forms(verb, gerund, participle):
    table = conjugate(verb)
    assert (table.gerund_es, table.participle_es) == (gerund, participle)


def test_builtin_verbs_are_not_predicted():
    for verb in ["sentir", "contar", "jugar", "leer", "buscar", "conocer", "hablar"]:
        table = conjugate(verb)
        assert not table.predicted
        assert "predicted" not in table.verb_class


def test_stem_changers_are_labelled():
    assert conjugate("contar").verb_class == "stem-changing (o→ue)"
    assert not conjugate("contar").is_regular
    assert conjugate("hablar").verb_class == "-ar"
    assert conjugate("hablar").is_regular


def test_predicted_table_is_marked_and_has_no_fake_gloss(rule_predictions):
    table = conjugate("tropezar")
    assert table.predicted
    assert PREDICTED_LABEL in table.verb_class
    assert "stem changes" in table.notes[0]
    assert table.english == "no translation in the verb list"
    assert "ing" not in table.gerund_en and "ed" not in table.participle_en
    # Spelling rules still apply to predicted tables
    assert table.tenses["preterite"][0] == "tropecé"
    assert conjugate("recoger").tenses["present"][0] == "recojo"
    assert conjugate("poseer").gerund_es == "poseyendo"
    assert conjugate("distinguir").tenses["present"][0] == "distingo"


@pytest.mark.parametrize("word", ["mujer", "lugar", "azúcar", "cáncer", "líder", "ar", "casa"])
def test_non_verbs_get_no_table(word):
    assert conjugate(word) is None


def test_every_builtin_table_is_complete():
    verbs = known_verbs()
    assert len(verbs) > 100
    for verb in verbs:
        table = conjugate(verb)
        assert set(table.tenses) == set(TENSE_NAMES)
        assert all(len(f) == 6 for f in table.tenses.values())
        assert table.tenses["imperative"][0] == ""
        assert all(table.tenses["imperative"][1:])


def test_lookup_form_finds_spelling_changed_forms():
    assert {"infinitive": "buscar", "tense": "preterite"}.items() <= lookup_form("busqué")[
        0
    ].items()
    assert any(m["infinitive"] == "jugar" for m in lookup_form("juego"))


def test_original_tense_keys_are_kept():
    keys = list(conjugate("hablar").tenses)
    assert keys[:6] == ["present", "preterite", "imperfect", "future", "conditional", "subjunctive"]


def test_person_labels_include_usted_and_mark_vosotros():
    assert PERSONS[2] == "él/ella/usted"
    assert PERSONS[5] == "ellos/ellas/ustedes"
    assert "Spain" in PERSON_NOTES["vosotros"] and "ustedes" in PERSON_NOTES["vosotros"]
    assert "third-person" in PERSON_NOTES["usted"]
    assert "perfecto simple" in TENSE_NAMES["preterite"]
    assert "indefinido" in TENSE_NAMES["preterite"]


@pytest.mark.parametrize(
    "verb, expected",
    [
        ("hablar", ["", "habla", "hable", "hablemos", "hablad", "hablen"]),
        ("tener", ["", "ten", "tenga", "tengamos", "tened", "tengan"]),
        ("ir", ["", "ve", "vaya", "vamos", "id", "vayan"]),
        ("ser", ["", "sé", "sea", "seamos", "sed", "sean"]),
        ("pensar", ["", "piensa", "piense", "pensemos", "pensad", "piensen"]),
        ("decir", ["", "di", "diga", "digamos", "decid", "digan"]),
    ],
)
def test_affirmative_imperative(verb, expected):
    assert forms(verb, "imperative") == expected


@pytest.mark.parametrize(
    "verb, ra, se",
    [
        ("hablar", "habláramos", "hablásemos"),
        ("ser", "fuéramos", "fuésemos"),
        ("tener", "tuviéramos", "tuviésemos"),
        ("dormir", "durmiéramos", "durmiésemos"),
        ("leer", "leyéramos", "leyésemos"),
    ],
)
def test_imperfect_subjunctive(verb, ra, se):
    assert forms(verb, "imperfect_subjunctive")[3] == ra
    assert forms(verb, "imperfect_subjunctive_se")[3] == se
    assert forms(verb, "imperfect_subjunctive")[0] == ra.replace("ramos", "ra").translate(
        str.maketrans("áé", "ae")
    )


@pytest.mark.parametrize(
    "verb, participle",
    [
        ("comer", "comido"),
        ("hacer", "hecho"),
        ("decir", "dicho"),
        ("escribir", "escrito"),
        ("ver", "visto"),
        ("poner", "puesto"),
        ("volver", "vuelto"),
        ("romper", "roto"),
        ("abrir", "abierto"),
        ("morir", "muerto"),
        ("cubrir", "cubierto"),
    ],
)
def test_compound_tenses_use_haber_and_the_participle(verb, participle):
    assert forms(verb, "present_perfect")[0] == f"he {participle}"
    assert forms(verb, "pluperfect")[3] == f"habíamos {participle}"
    assert forms(verb, "future_perfect")[5] == f"habrán {participle}"


def test_predicted_rule_table_has_new_tenses(rule_predictions):
    table = conjugate("tropezar")
    assert table.tenses["present_perfect"][0] == "he tropezado"
    assert table.tenses["imperative"][1] == "tropeza"  # rules miss the stem change
    assert table.confidence is None


def test_lookup_form_finds_derived_tenses():
    assert any(m["tense"] == "imperfect_subjunctive" for m in lookup_form("fuéramos"))
    assert lookup_form("") == []
