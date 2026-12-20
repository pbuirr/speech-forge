import importlib.util
from pathlib import Path
import re

import pytest

from linguaforge.linguistics.language_detector import (
    LANG_DB,
    REGIONAL_CUES,
    LanguageDetector,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def detector():
    return LanguageDetector()


def test_language_counts_match_the_comment():
    source = (ROOT / "linguaforge/linguistics/language_detector.py").read_text(encoding="utf-8")
    base = sum(d.dialect_of is None for d in LANG_DB.values())
    variants = len(LANG_DB) - base
    assert f"{base} languages plus {variants} regional or script variants" in source
    assert "170+" not in source


VULGAR = {
    "pendejo",
    "gonorrea",
    "boludo",
    "weon",
    "weón",
    "huevón",
    "joder",
    "hostia",
    "hostias",
    "ostias",
    "coño",
    "cabrón",
    "chimba",
    "putain",
    "tabernac",
    "ostie",
    "câlice",
    "crisse",
    "arsehole",
    "bloody",
    "bogan",
    "yobbo",
    "arrechos",
    "poto",
}


def test_regional_cues_contain_no_vulgar_words():
    for cues in REGIONAL_CUES.values():
        for pattern, _, _ in cues:
            words = set(re.findall(r"\w+", pattern.lower()))
            assert not words & VULGAR, pattern


@pytest.mark.parametrize(
    "text",
    [
        "Vos tenés razón, mirá esto.",
        "Che, vos sos muy copado, ¿querés venir?",
    ],
)
def test_voseo_is_not_treated_as_argentina_only(detector, text):
    cues = detector.regional_cues(text, "es")
    assert cues["variety"] is None
    assert "es-AR" in cues["scores"]
    voseo_regions = {"es-PY", "es-CR", "es-NI", "es-HN", "es-SV", "es-GT"}
    assert voseo_regions <= set(cues["scores"])


def test_pan_hispanic_words_are_not_spain_cues(detector):
    cues = detector.regional_cues("El piso es grande, vale, voy a conducir y coger el bus.", "es")
    assert cues["cues"] == []
    assert cues["strength"] == "none"


def test_vosotros_points_to_spain_with_moderate_strength(detector):
    result = detector.detect("¿Vosotros habláis español? Tenéis que venir mañana con nosotros.")
    assert result.language == "es"
    assert result.dialect == "es-ES"
    assert result.name == "Spanish"
    assert result.regional_cues["strength"] == "moderate"


def test_one_cue_is_weak_and_names_no_variety(detector):
    cues = detector.regional_cues("I like the color of this house.", "en")
    assert cues["strength"] == "weak"
    assert cues["variety"] is None


def test_commonwealth_spelling_is_shared_not_british_only(detector):
    cues = detector.regional_cues(
        "The colour of the theatre in the centre was lovely, whilst it rained.", "en"
    )
    assert cues["variety"] is None
    assert {"English (UK)", "English (Australia)", "English (India)"} <= set(cues["points_to"])


def test_portuguese_progressive_forms(detector):
    assert detector.regional_cues("Estou a fazer o jantar no comboio.", "pt")["variety"] == "pt-PT"
    assert (
        detector.regional_cues("Estou fazendo o jantar no ônibus, sem celular.", "pt")["variety"]
        == "pt-BR"
    )


def test_arabic_cues_need_whole_words(detector):
    # "رح" appears inside ordinary words; it must not count on its own.
    assert detector.regional_cues("الرحلة طويلة والفرح كبير", "ar")["cues"] == []


def test_evaluation_snippets_follow_length_buckets(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "evaluate_language_id", ROOT / "scripts/analysis/evaluate_language_id.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    conllu = tmp_path / "x.conllu"
    rows = [
        "1\tVamos\tir\tVERB\t_\t_\t0\troot\t_\t_",
        "2-3\tdel\t_\t_\t_\t_\t_\t_\t_\t_",
        "2\tde\tde\tADP\t_\t_\t4\tcase\t_\t_",
        "3\tel\tel\tDET\t_\t_\t4\tdet\t_\t_",
    ]
    rows += [f"{i}\tcasa\tcasa\tNOUN\t_\t_\t1\tobl\t_\t_" for i in range(4, 16)]
    rows.append("16\t.\t.\tPUNCT\t_\t_\t1\tpunct\t_\t_")
    conllu.write_text("# text = x\n" + "\n".join(rows) + "\n\n", encoding="utf-8")
    sentences = module.read_sentences(conllu)
    assert [form for form, _, _ in sentences[0][:3]] == ["Vamos", "del", "casa"]
    samples = module.build_samples({"es": sentences}, per_bucket=1)
    lengths = {s["bucket"]: len(s["text"].split()) for s in samples}
    assert 1 <= lengths["1-3 words"] <= 3
    assert 4 <= lengths["4-10 words"] <= 10
    assert lengths["11+ words"] >= 11
    report = module.evaluate(samples, LanguageDetector())
    assert set(report["by_length"]) == set(module.BUCKETS)


def test_results_file_reports_each_length_bucket():
    import json

    report = json.loads((ROOT / "results/language_id.json").read_text(encoding="utf-8"))
    assert set(report["by_length"]) == {"1-3 words", "4-10 words", "11+ words"}
    assert report["languages"] == 20
