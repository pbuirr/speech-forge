import random

import numpy as np
import pytest

from linguaforge.core.compact_lm import CompactNgramLM, count_chunk, merge_counts, sentence_ids
from linguaforge.core.lm import NgramLM


def corpus(seed=0, n=400):
    rng = random.Random(seed)
    vocab = "the a cat dog sat on mat ran far near big small red blue".split()
    return [[rng.choice(vocab) for _ in range(rng.randint(1, 9))] for _ in range(n)]


@pytest.mark.parametrize("min_count", [1, 2, 3])
def test_scores_match_the_dict_model(min_count):
    sentences = corpus()
    reference = NgramLM(min_count=min_count, order=3)
    reference.train(sentences)
    reference.finalize()
    compact = CompactNgramLM.from_sentences(sentences, min_count=min_count)
    rng = random.Random(1)
    words = "the a cat dog sat on mat ran far near big small red blue zebra".split()
    for _ in range(2000):
        context = [rng.choice(words + ["<s>"]) for _ in range(rng.randint(0, 3))]
        word = rng.choice(words)
        assert compact.score(word, context) == pytest.approx(reference.score(word, context))


def test_chunked_counts_merge_to_the_whole(tmp_path):
    sentences = corpus(n=300)
    vocab = ["<s>"] + sorted({w for s in sentences for w in s})
    index = {w: i for i, w in enumerate(vocab)}
    whole = count_chunk(sentence_ids(sentences, index), len(vocab))
    parts = [
        count_chunk(sentence_ids(sentences[i : i + 70], index), len(vocab))
        for i in range(0, 300, 70)
    ]
    for name in ("uni", "bi", "tri"):
        keys, counts = merge_counts([p[name] for p in parts])
        assert np.array_equal(keys, whole[name][0]) and np.array_equal(counts, whole[name][1])
    model = CompactNgramLM.from_counts(vocab, whole, 1, info={"source": "test"})
    model.save(tmp_path / "lm.npz")
    loaded = CompactNgramLM.load(tmp_path / "lm.npz")
    assert loaded.info == {"source": "test"} and loaded.words == model.words
    assert loaded.score("cat", ["the"]) == model.score("cat", ["the"])


def test_unknown_words_get_the_floor_and_break_context():
    model = CompactNgramLM.from_sentences([["the", "cat", "sat"]] * 3)
    floor = model.score("zebra", ["the"])
    assert floor < model.score("sat", ["zebra"])  # unknown context backs off to the unigram
    assert model.score("sat", ["the", "cat"]) == pytest.approx(0.0)  # log(3/3)
    sentence = sentence_ids([["the", "zebra", "sat"]], model.index)
    assert sentence.tolist() == [0, 0, model.index["the"], -1, model.index["sat"]]


def test_build_script_filters_evaluation_text_and_feeds_the_decoder(tmp_path, monkeypatch):
    import gzip
    import json
    import sys

    from scripts.speech import build_word_lm as script
    from linguaforge.speech.decode import prefix_beam_search
    from linguaforge.speech.tokenizer import CharTokenizer

    corpus = tmp_path / "lm.txt.gz"
    with gzip.open(corpus, "wt") as f:
        f.write("THE CAT SAT ON THE MAT\n" * 5)
        f.write("ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE\n")  # shares 8 words below
        f.write("THE AXE FELL\n" * 3)
    train = tmp_path / "train.tsv"
    train.write_text("a.wav\tthe dog ran\n", encoding="utf-8")
    held = tmp_path / "test.tsv"
    held.write_text("b.wav\tone two three four five six seven eight\n", encoding="utf-8")
    out = tmp_path / "word.npz"
    argv = ["x", "--corpus", str(corpus), "--transcripts", str(train), "--exclude", str(held)]
    monkeypatch.setattr(sys, "argv", argv + ["--min-count", "1", "--output", str(out)])
    script.main()
    info = json.loads(out.with_suffix(".json").read_text())
    assert info["corpus_sentences_dropped_for_overlap"] == 1
    model = CompactNgramLM.load(out)
    assert "eight" not in model.index and "dog" in model.index and "axe" in model.index
    assert model.score("sat", ["the", "cat"]) == pytest.approx(0.0)
    # The decoder accepts it, lookahead included.
    from tests.test_speech_word_lm import frames

    tok = CharTokenizer()
    logits = frames(tok, [{c: 0.99} for c in "the"] + [{" ": 0.6}] + [{c: 0.99} for c in "axe"])
    text = prefix_beam_search(
        logits, tok, beam_width=4, word_lm=model, word_weight=0.5, word_lookahead=True
    )
    assert text == "the axe"
