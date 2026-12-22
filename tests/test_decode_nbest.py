import numpy as np
import pytest

from linguaforge.speech.decode import beam_decode, prefix_beam_search, prefix_beam_search_nbest
from linguaforge.speech.tokenizer import CharTokenizer
from tests.test_speech_word_lm import sound_alike, word_model


def test_nbest_lists_distinct_texts_best_first():
    tok = CharTokenizer()
    ranked = prefix_beam_search_nbest(sound_alike(tok), tok, beam_width=10)
    texts = [text for text, _ in ranked]
    scores = [score for _, score in ranked]
    assert texts[0] == prefix_beam_search(sound_alike(tok), tok, beam_width=10) == "the acts"
    assert "the axe" in texts
    assert len(set(texts)) == len(texts)
    assert scores == sorted(scores, reverse=True)
    assert all(type(score) is float for score in scores)  # JSON-safe


def test_nbest_top_matches_single_best_with_word_model():
    tok = CharTokenizer()
    kwargs = dict(beam_width=10, word_lm=word_model(), word_weight=1.0)
    ranked = prefix_beam_search_nbest(sound_alike(tok), tok, **kwargs)
    assert ranked[0][0] == prefix_beam_search(sound_alike(tok), tok, **kwargs) == "the axe"


def test_prune_margin_keeps_result_and_drops_unlikely_characters():
    tok = CharTokenizer()
    logits = sound_alike(tok)
    wide = prefix_beam_search_nbest(logits, tok, beam_width=10)
    pruned = prefix_beam_search_nbest(logits, tok, beam_width=10, prune_margin=0.5)
    assert pruned[0][0] == wide[0][0]
    # 0.44 vs 0.55 is within the margin, so the sound-alike survives too.
    assert "the axe" in [text for text, _ in pruned]
    tight = prefix_beam_search_nbest(logits, tok, beam_width=10, prune_margin=0.1)
    assert "the axe" not in [text for text, _ in tight]
    with pytest.raises(ValueError):
        prefix_beam_search_nbest(logits, tok, prune_margin=0)


def test_beam_decode_nbest_per_batch_element():
    import torch

    tok = CharTokenizer()
    logits = torch.from_numpy(np.stack([sound_alike(tok)] * 2, axis=1))
    plain = beam_decode(logits, tok, beam_width=10)
    lists = beam_decode(logits, tok, beam_width=10, nbest=True)
    assert plain == ["the acts", "the acts"]
    assert [ranked[0][0] for ranked in lists] == plain
