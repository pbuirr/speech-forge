import numpy as np

from linguaforge.speech.decode import prefix_beam_search
from linguaforge.core.lm import NgramLM
from linguaforge.speech.tokenizer import CharTokenizer


def frames(tokenizer, spec):
    """One frame per entry: {character: probability}, the rest goes to blank."""
    logits = np.full((len(spec), tokenizer.vocab_size), -np.inf)
    for t, probabilities in enumerate(spec):
        for char, probability in probabilities.items():
            logits[t, tokenizer.encode(char, normalize=False)[0]] = np.log(probability)
        logits[t, tokenizer.blank_id] = np.log(1 - sum(probabilities.values()))
    return logits


def sound_alike(tokenizer):
    # "the axe" vs "the acts": the audio slightly prefers "acts".
    return frames(
        tokenizer,
        [
            {"t": 0.99},
            {"h": 0.99},
            {"e": 0.99},
            {" ": 0.99},
            {"a": 0.99},
            {"c": 0.55, "x": 0.44},
            {"t": 0.55, "e": 0.44},
            {"s": 0.55},
        ],
    )


def word_model():
    lm = NgramLM(min_count=1, order=3)
    lm.train([["have", "the", "axe"], ["the", "axe", "fell"], ["the", "axe"]] * 5)
    lm.train([["his", "acts"]])
    lm.finalize()
    return lm


def test_word_score_can_overrule_a_slight_acoustic_preference():
    tok = CharTokenizer()
    logits = sound_alike(tok)
    assert prefix_beam_search(logits, tok, beam_width=10) == "the acts"
    fused = prefix_beam_search(
        logits, tok, beam_width=10, word_lm=word_model(), word_weight=1.0, word_bonus=0.0
    )
    assert fused == "the axe"


def test_zero_word_weight_changes_nothing():
    tok = CharTokenizer()
    logits = sound_alike(tok)
    plain = prefix_beam_search(logits, tok, beam_width=10)
    assert prefix_beam_search(logits, tok, beam_width=10, word_lm=word_model()) == plain


def test_last_word_is_scored_without_a_trailing_space():
    tok = CharTokenizer()

    class Counter:
        context_size = 2

        def __init__(self):
            self.words = []

        def score(self, word, context):
            self.words.append((word, tuple(context)))
            return 0.0

    counter = Counter()
    logits = frames(tok, [{"h": 0.99}, {"i": 0.99}, {" ": 0.99}, {"y": 0.99}, {"o": 0.99}])
    out = prefix_beam_search(logits, tok, beam_width=4, word_lm=counter, word_weight=1.0)
    assert out == "hi yo"
    assert ("hi", ("<s>", "<s>")) in counter.words
    assert ("yo", ("<s>", "hi")) in counter.words


def test_lookahead_scores_known_prefixes_by_their_best_word():
    from linguaforge.speech.decode import word_prefix_scores

    lm = word_model()
    table = word_prefix_scores(lm)
    the = lm.score("the", ("zzz", "zzz"))  # no context: falls back to the unigram score
    assert table["best"]["th"] == the and table["best"]["the"] == the
    assert table["best"]["a"] == max(table["best"]["axe"], table["best"]["acts"])
    assert "xa" not in table["best"] and table["floor"] < min(table["best"].values())
    assert word_prefix_scores(lm) is table  # cached on the model


def test_lookahead_keeps_the_word_choice_and_spaces():
    tok = CharTokenizer()
    logits = sound_alike(tok)
    for penalty in (0.0, 3.0):
        fused = prefix_beam_search(
            logits,
            tok,
            beam_width=10,
            word_lm=word_model(),
            word_weight=1.0,
            word_lookahead=True,
            word_oov_penalty=penalty,
        )
        assert fused == "the axe"


def test_oov_penalty_only_applies_with_lookahead():
    tok = CharTokenizer()
    logits = frames(tok, [{"z": 0.99}, {"q": 0.99}])

    def decode(lookahead, penalty):
        return prefix_beam_search(
            logits,
            tok,
            beam_width=4,
            word_lm=word_model(),
            word_weight=1.0,
            word_lookahead=lookahead,
            word_oov_penalty=penalty,
        )

    assert decode(False, 0.0) == decode(False, 5.0) == "zq"
    assert decode(True, 0.0) == "zq"
    # A large penalty can outweigh clear audio and drop an unknown word,
    # which is why the penalty is chosen on dev, where deletions count.
    assert decode(True, 5.0) == ""
