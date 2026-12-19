import json

import pytest

from linguaforge.core.annotation import (
    Provenance,
    Sentence,
    Token,
    from_conllu,
    sentences_from_understanding,
    to_conllu,
)

UD_EXAMPLE = """# sent_id = es-1
# text = Vive cerca del río.
1\tVive\tvivir\tVERB\t_\tMood=Ind|Number=Sing|Person=3|Tense=Pres\t0\troot\t_\t_
2\tcerca\tcerca\tADV\t_\t_\t1\tadvmod\t_\t_
3-4\tdel\t_\t_\t_\t_\t_\t_\t_\t_
3\tde\tde\tADP\t_\t_\t5\tcase\t_\t_
4\tel\tel\tDET\t_\tDefinite=Def|Gender=Masc|Number=Sing|PronType=Art\t5\tdet\t_\t_
5\trío\trío\tNOUN\t_\tGender=Masc|Number=Sing\t2\tobl\t_\tSpaceAfter=No
6\t.\t.\tPUNCT\t_\t_\t1\tpunct\t_\t_

# sent_id = es-2
# text = Llueve.
1\tLlueve\tllover\tVERB\t_\t_\t0\troot\t_\tSpaceAfter=No
2\t.\t.\tPUNCT\t_\t_\t1\tpunct\t_\t_
"""


def test_reads_ud_example_and_skips_multiword_rows():
    sentences = from_conllu(UD_EXAMPLE, default_source="gold")
    assert [s.sent_id for s in sentences] == ["es-1", "es-2"]
    first = sentences[0]
    assert first.text == "Vive cerca del río."
    assert [t.form for t in first.tokens] == ["Vive", "cerca", "de", "el", "río", "."]
    rio = first.tokens[4]
    assert (rio.lemma, rio.upos, rio.head, rio.deprel) == ("río", "NOUN", 2, "obl")
    assert rio.feats == {"Gender": "Masc", "Number": "Sing"}
    assert rio.misc == {"SpaceAfter": "No"}
    assert rio.source_of("upos") == "gold"
    # Empty fields get no provenance.
    assert first.tokens[1].source_of("feats") is None


def test_conllu_round_trip_keeps_fields_offsets_and_provenance():
    sentences = from_conllu(UD_EXAMPLE, default_source="gold")
    tagged = sentences[0].tokens[0].with_field("upos", "AUX", "model", 0.25)
    tagged = Token.from_dict({**tagged.to_dict(), "start": 0, "end": 4})
    changed = Sentence((tagged,) + sentences[0].tokens[1:], "Vive cerca del río.", "es", "es-1")
    text = to_conllu([changed, sentences[1]])
    again = from_conllu(text)
    assert again == [changed, sentences[1]]
    assert "TokenRange=0:4" in text
    assert again[0].tokens[0].provenance["upos"] == Provenance("model", 0.25)
    assert again[0].language == "es"
    # Writing the re-read sentences gives the same text.
    assert to_conllu(again) == text


def test_dict_round_trip_is_plain_json():
    sentences = from_conllu(UD_EXAMPLE, default_source="corpus")
    data = json.loads(json.dumps([s.to_dict() for s in sentences]))
    assert [Sentence.from_dict(d) for d in data] == sentences


def test_with_field_returns_copy_and_validates():
    token = Token(1, "dogs")
    lemma = token.with_field("lemma", "dog", "heuristic")
    assert token.lemma is None and lemma.lemma == "dog"
    assert lemma.provenance == {"lemma": Provenance("heuristic")}
    with pytest.raises(ValueError):
        token.with_field("gloss", "x", "model")
    with pytest.raises(ValueError):
        token.with_field("lemma", "dog", "guess")
    with pytest.raises(ValueError):
        Provenance("model", 1.5)
    with pytest.raises(ValueError):
        Token(1, "x", provenance={"meaning": Provenance("model")})


def test_sentence_checks_ids_and_heads():
    with pytest.raises(ValueError):
        Sentence((Token(2, "a"),))
    with pytest.raises(ValueError):
        Sentence((Token(1, "a", head=3),))
    with pytest.raises(ValueError):
        from_conllu("1\ta\ta\tX\t_\t_\t0\troot\t_\t_\n3\tb\tb\tX\t_\t_\t1\tdep\t_\t_\n")


def test_adapter_reads_real_understanding_output(tmp_path):
    from linguaforge.linguistics.dependency import DependencyParser, read_dependencies
    from linguaforge.linguistics.grammar import GrammarChecker
    from linguaforge.linguistics.language_detector import LanguageDetector
    from linguaforge.linguistics.morphology import MorphologyEngine
    from linguaforge.linguistics.understanding import LinguisticPipeline

    path = tmp_path / "train.conllu"
    path.write_text(
        "1\tCats\tcat\tNOUN\t_\tNumber=Plur\t2\tnsubj\t_\t_\n"
        "2\tsleep\tsleep\tVERB\t_\tTense=Pres\t0\troot\t_\t_\n"
    )
    parser = DependencyParser("en")
    parser.fit(list(read_dependencies(path)) * 5, epochs=3)
    engine = MorphologyEngine()
    engine.dependency_parsers["en"] = parser
    checker = GrammarChecker()
    text = "Cats sleep. Dogs were running!"
    result = LinguisticPipeline(engine, checker, LanguageDetector()).analyze(text, "en")
    payload = result.to_dict(engine, checker)

    sentences = sentences_from_understanding(payload)
    assert len(sentences) == len(payload["sentences"]) == 2
    assert [s.text for s in sentences] == ["Cats sleep.", "Dogs were running!"]
    assert all(s.language == "en" for s in sentences)
    raw_tokens = payload["morphology"]["tokens"]
    flat = [t for s in sentences for t in s.tokens]
    assert len(flat) == len(raw_tokens)
    for token, raw in zip(flat, raw_tokens):
        assert text[token.start : token.end] == token.form == raw["surface"]
        assert token.upos == raw["pos"] and token.lemma == raw["root"]
        assert token.source_of("upos") in {"corpus", "model", "rule", "heuristic"}
        assert token.source_of("lemma") in {"corpus", "model", "heuristic"}
        assert token.source_of("head") == "model" and token.source_of("deprel") == "model"
    for sentence in sentences:
        assert sum(t.head == 0 for t in sentence.tokens) == 1
    # The adapted sentences survive CoNLL-U.
    assert from_conllu(to_conllu(sentences)) == sentences


def test_adapter_without_parser_leaves_syntax_empty():
    from linguaforge.linguistics.grammar import GrammarChecker
    from linguaforge.linguistics.language_detector import LanguageDetector
    from linguaforge.linguistics.morphology import MorphologyEngine
    from linguaforge.linguistics.understanding import LinguisticPipeline

    engine, checker = MorphologyEngine(), GrammarChecker()
    engine.dependency_parsers.clear()
    result = LinguisticPipeline(engine, checker, LanguageDetector()).analyze("The cats", "en")
    (sentence,) = sentences_from_understanding(result.to_dict(engine, checker))
    assert [t.form for t in sentence.tokens] == ["The", "cats"]
    assert all(t.head is None and "head" not in t.provenance for t in sentence.tokens)


def test_adapter_maps_status_fields_to_sources():
    def raw(surface, span, root_status, pos_status, method, **extra):
        return {
            "surface": surface,
            "root": surface.lower(),
            "pos": "NOUN",
            "span": span,
            "root_status": root_status,
            "pos_status": pos_status,
            "method": method,
            "confidence": extra.pop("confidence", None),
            "features": extra.pop("features", {}),
            "ud_features": extra.pop("ud_features", {}),
        }

    payload = {
        "text": "Casas rojas",
        "lang": "es",
        "morphology": {
            "tokens": [
                raw(
                    "Casas",
                    [0, 5],
                    "corpus_attested",
                    "corpus_attested",
                    "corpus_exact",
                    ud_features={"Number": "Plur"},
                ),
                raw(
                    "rojas",
                    [6, 11],
                    "predicted",
                    "predicted",
                    "corpus_context",
                    confidence=0.8,
                    ud_features={"Gender": "Fem"},
                ),
            ],
            "sentences": [{"token_range": [0, 2], "text": "Casas rojas"}],
        },
        "syntax": None,
    }
    (sentence,) = sentences_from_understanding(payload)
    casas, rojas = sentence.tokens
    assert casas.provenance["lemma"] == Provenance("corpus")
    assert casas.provenance["feats"] == Provenance("corpus")
    assert rojas.provenance["upos"] == Provenance("model", 0.8)
    assert rojas.provenance["feats"] == Provenance("model")
    rule = raw(
        "perros",
        [0, 6],
        "surface",
        "heuristic",
        "rules",
        features={"number": "Plur", "derivation": "x"},
    )
    payload["morphology"] = {"tokens": [rule], "sentences": []}
    payload["text"] = "perros"
    (sentence,) = sentences_from_understanding(payload)
    assert sentence.tokens[0].feats == {"Number": "Plur"}
    assert sentence.tokens[0].source_of("feats") == "heuristic"
    assert sentence.text == "perros"
