import json

import pytest

from linguaforge.speech.bias import BiasList, corrected_words
from linguaforge.speech.decode import prefix_beam_search, prefix_beam_search_nbest
from linguaforge.speech.tokenizer import CharTokenizer
from tests.test_speech_word_lm import sound_alike


def test_bias_list_normalises_lines_and_ignores_comments():
    bias = BiasList.from_lines(["# my names", "Stella", "New York  # city", ""])
    assert bias.words == {"stella", "new", "york"}
    assert {"s", "st", "stella", "ne"} <= bias.prefixes
    assert len(bias) == 3


def test_listed_word_wins_a_close_call_without_a_word_model():
    tok = CharTokenizer()
    logits = sound_alike(tok)
    assert prefix_beam_search(logits, tok, beam_width=10) == "the acts"
    bias = BiasList.from_lines(["axe"])
    assert prefix_beam_search(logits, tok, beam_width=10, bias=bias, bias_boost=0.5) == "the axe"
    # Zero boost changes nothing.
    assert prefix_beam_search(logits, tok, beam_width=10, bias=bias) == "the acts"


def test_unspoken_or_left_list_words_change_nothing():
    tok = CharTokenizer()
    logits = sound_alike(tok)
    plain = prefix_beam_search_nbest(logits, tok, beam_width=10)
    # A decoy name, and a listed word whose spelling the audio leaves
    # ("act..." -> "actor" never completes): same text and same score.
    for words in (["zebra"], ["actor"]):
        biased = prefix_beam_search_nbest(
            logits, tok, beam_width=10, bias=BiasList.from_lines(words), bias_boost=0.5
        )
        assert biased[0][0] == plain[0][0]
        assert biased[0][1] == pytest.approx(plain[0][1])


def test_listed_word_skips_the_oov_penalty():
    from linguaforge.core.lm import NgramLM

    tok = CharTokenizer()
    logits = sound_alike(tok)
    lm = NgramLM(min_count=1, order=3)
    lm.train([["the", "axe"], ["have", "the", "axe"]] * 5)  # never "acts"
    lm.finalize()
    kwargs = dict(
        beam_width=10, word_lm=lm, word_weight=1.0, word_lookahead=True, word_oov_penalty=3.0
    )
    plain = dict(prefix_beam_search_nbest(logits, tok, **kwargs))
    boost = 0.25
    biased = dict(
        prefix_beam_search_nbest(
            logits, tok, bias=BiasList.from_lines(["acts"]), bias_boost=boost, **kwargs
        )
    )
    # Listed: per-character bonus plus the penalty it no longer pays.
    assert biased["the acts"] - plain["the acts"] == pytest.approx(boost * 4 + 3.0)
    assert biased["the axe"] == pytest.approx(plain["the axe"])
    with pytest.raises(ValueError):
        prefix_beam_search(logits, tok, bias=BiasList.from_lines(["a"]), bias_boost=-1)


def test_corrected_words_harvests_what_the_model_missed(tmp_path):
    metadata = tmp_path / "metadata.jsonl"
    records = [
        {"text": "Please call Stella", "model_transcript": "please call tell a", "language": "en"},
        {"text": "Stella is here", "model_transcript": "teller is here", "language": "en"},
        {"text": "Hola Marta", "model_transcript": "ola marta", "language": "es"},
        {"text": "the dog ran", "model_transcript": "the dog ran", "language": "en-US"},
    ]
    metadata.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    assert corrected_words(metadata, "en") == {"stella": 2}
    assert corrected_words(metadata, "es") == {"hola": 1}
    assert corrected_words(metadata, "en", known={"stella"}) == {}
    assert corrected_words(tmp_path / "missing.jsonl") == {}


def test_app_recognizer_merges_names_file_and_corrections_and_rereads(tmp_path):
    import os

    from linguaforge.speech.local_asr import LocalCTCRecognizer

    names = tmp_path / "speech_names.txt"
    names.write_text("# family\nStella\n", encoding="utf-8")
    corrections = tmp_path / "corrections"
    corrections.mkdir()
    (corrections / "metadata.jsonl").write_text(
        json.dumps({"text": "call Bob now", "model_transcript": "call bop now", "language": "en"})
        + "\n",
        encoding="utf-8",
    )
    asr = LocalCTCRecognizer(tmp_path / "x.pt", tmp_path / "x.json", "en", names, corrections)
    tok = CharTokenizer()

    class WordModel:
        index = {"call", "now"}

    bias = asr._bias_list(tok, WordModel())
    assert bias.words == {"stella", "bob"}
    assert asr._bias_list(tok, WordModel()) is bias  # unchanged files: cached
    names.write_text("Stella\nMarta\n", encoding="utf-8")
    os.utime(names, ns=(1, 2))  # force a different modification time
    assert asr._bias_list(tok, WordModel()).words == {"stella", "marta", "bob"}
    assert (
        LocalCTCRecognizer(tmp_path / "x.pt", tmp_path / "x.json", "en")._bias_list(tok, None)
        is None
    )
