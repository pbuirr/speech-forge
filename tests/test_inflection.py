import json
from pathlib import Path
import subprocess
import sys

import pytest

from linguaforge.linguistics import conjugation
from linguaforge.linguistics.inflection import (
    InflectionModel,
    apply_class,
    edit_class,
    lemma_split,
    predicted_paradigm,
    read_unimorph,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "lemma, form, rewrite",
    [
        ("pensar", "pienso", "ie"),
        ("contar", "cuento", "ue"),
        ("pedir", "pido", "i"),
        ("enviar", "envío", "í"),
        ("buscar", "busqué", None),
        ("tener", "tuve", None),
        ("hablar", "hablamos", None),
    ],
)
def test_edit_class_round_trip(lemma, form, rewrite):
    cls = edit_class(lemma, form)
    assert apply_class(lemma, cls) == form
    if rewrite is None:
        assert cls[0] == -1
    else:
        from linguaforge.linguistics.inflection import REWRITES

        assert REWRITES[cls[0]][1] == rewrite


def test_edit_class_generalises_to_compounds():
    assert apply_class("obtener", edit_class("tener", "tuve")) == "obtuve"
    assert apply_class("practicar", edit_class("buscar", "busqué")) == "practiqué"
    assert apply_class("hablar", edit_class("buscar", "busqué")) is None


def test_read_unimorph_keeps_tu_form_and_skips_clitics(tmp_path):
    path = tmp_path / "spa"
    path.write_text(
        "hablar\thablas\tV;IND;PRS;2;SG;INFM\n"
        "hablar\thablás\tV;IND;PRS;2;SG;INFM\n"
        "hablar\thablarlo\tV;ACC;PRO;3;SG\n"
        "hablar\tno hables\tV;NEG;IMP;2;SG;INFM\n"
        "hablar\thablo\tV;IND;PRS;1;SG\n",
        encoding="utf-8",
    )
    assert read_unimorph(path) == {
        "hablar": {"V;IND;PRS;2;SG;INFM": "hablas", "V;IND;PRS;1;SG": "hablo"}
    }


def test_lemma_split_is_deterministic():
    lemmas = [f"verbo{i}ar" for i in range(2000)]
    splits = [lemma_split(x) for x in lemmas]
    assert splits == [lemma_split(x) for x in lemmas]
    assert 0.05 < splits.count("test") / len(splits) < 0.15
    assert 0.7 < splits.count("train") / len(splits) < 0.9


def _rule_rows(verb):
    """Paradigm in UniMorph tags from the verified tables (a tiny fixture)."""
    sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
    from train_inflection import verified_tags

    return verified_tags(verb)


TRAIN = [
    "hablar", "cantar", "llamar", "comprar", "buscar", "tocar", "sacar", "explicar",
    "contar", "mostrar", "costar", "probar", "recordar", "soñar", "volar",
    "comer", "vender", "correr", "vivir", "subir", "recibir", "tener",
]  # fmt: skip


@pytest.fixture(scope="module")
def tiny_model():
    paradigms = {verb: _rule_rows(verb) for verb in TRAIN}
    model = InflectionModel.train(paradigms, epochs=10)
    model.fit_temperature({"decidir": _rule_rows("decidir"), "pagar": _rule_rows("pagar")})
    return model


def test_tiny_model_learns_spelling_and_stem_changes(tiny_model):
    present = "V;IND;PRS;1;SG"
    assert tiny_model.predict_cell("practicar", "V;IND;PST;PFV;1;SG")[0] == "practiqué"
    assert tiny_model.predict_cell("descontar", present)[0] == "descuento"
    assert tiny_model.predict_cell("mantener", "V;IND;PST;PFV;1;SG")[0] == "mantuve"
    assert tiny_model.predict_cell("aprender", present)[0] == "aprendo"
    form, p = tiny_model.predict_cell("descontar", present)
    assert 0 < p <= 1


def test_model_save_and_load_give_same_predictions(tiny_model, tmp_path):
    path = tmp_path / "es.json"
    tiny_model.save(path)
    loaded = InflectionModel.load(path)
    for verb in ["descontar", "practicar", "partir"]:
        assert predicted_paradigm(loaded, verb) == predicted_paradigm(tiny_model, verb)


def test_conjugate_uses_model_but_verified_list_wins(tiny_model):
    conjugation.set_inflection_model(tiny_model)
    try:
        table = conjugation.conjugate("descontar")
        assert table.predicted
        assert table.tenses["present"][0] == "descuento"
        assert table.tenses["present_perfect"][0] == "he descontado"
        assert 0 < table.confidence <= 1
        assert table.cell_confidence["present"][0] is not None
        assert table.cell_confidence["imperative"][0] is None
        assert all(
            table.cell_confidence[t][i] < table.confidence_threshold
            for t, i in table.low_confidence
        )
        assert "UniMorph" in table.notes[0]
        verified = conjugation.conjugate("contar")
        assert not verified.predicted and verified.confidence is None
        assert conjugation.conjugate("mujer") is None
    finally:
        conjugation.set_inflection_model(path=conjugation.DEFAULT_MODEL_PATH)


def test_training_script_on_fixture(tmp_path):
    lines = []
    verbs = conjugation.known_verbs()
    for verb in verbs:
        for tag, form in _rule_rows(verb).items():
            lines.append(f"{verb}\t{form}\t{tag}")
    data = tmp_path / "spa"
    data.write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = tmp_path / "report.json"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "analysis" / "train_inflection.py"),
            "--input", str(data),
            "--output", str(tmp_path / "model.json"),
            "--report", str(report),
            "--epochs", "2",
        ],
        check=True,
        capture_output=True,
    )  # fmt: skip
    result = json.loads(report.read_text(encoding="utf-8"))
    assert result["verified_tables"]["unimorph_agreement"] == 1.0
    assert 0 <= result["test"]["cell_accuracy"] <= 1
    assert (tmp_path / "model.json").exists()
