"""CTC decoding: greedy and prefix beam search.

Greedy decoding takes the best token per frame, then removes repeats and
blanks. Prefix beam search keeps the k best prefixes in log space and can add
a character n-gram language model score (shallow fusion) with a per-token
reward, and a word n-gram score each time a word is completed.
"""

from __future__ import annotations

import math

import torch
import numpy as np


# Greedy CTC decode


def word_prefix_scores(word_lm) -> dict:
    """Best unigram backoff score of any known word starting with each prefix.

    Cached on the model. Uses the same stupid-backoff unigram score that
    ``NgramLM.score`` falls back to, so the estimate and the final score are
    on one scale.
    """
    cached = getattr(word_lm, "_prefix_scores", None)
    if cached is not None:
        return cached
    if not word_lm._finalized:
        word_lm.finalize()
    total = max(word_lm._total, 1)
    best: dict[str, float] = {}
    for word, count in word_lm._uni.items():
        score = word_lm._log_alpha2 + math.log(count / total)
        for end in range(1, len(word) + 1):
            prefix = word[:end]
            if score > best.get(prefix, float("-inf")):
                best[prefix] = score
    cached = {
        "best": best,
        "words": set(word_lm._uni),
        "floor": word_lm._log_alpha2 + math.log(1 / (total + 1)),
    }
    word_lm._prefix_scores = cached
    return cached


def greedy_decode(
    log_probs: torch.Tensor,
    tokenizer,
) -> list[str]:
    """Greedy CTC decoding: argmax per frame, then collapse.

    Args:
        log_probs: (T, B, vocab_size) model output, time-first
        tokenizer: CharTokenizer

    Returns:
        one decoded string per batch element, or with ``nbest`` one list of
        (text, score) pairs per element, best first
    """
    if log_probs.ndim == 2:
        log_probs = log_probs.unsqueeze(1)  # (T, 1, V) — single example

    # argmax over vocab at each time step: best token per frame
    pred_ids = log_probs.argmax(dim=-1)  # (T, B)

    results = []
    B = pred_ids.shape[1]
    for b in range(B):
        ids = pred_ids[:, b].tolist()
        text = tokenizer.ctc_collapse(ids)
        results.append(text)

    return results


# CTC prefix beam search


def _logsumexp(a: float, b: float) -> float:
    """Stable log(exp(a) + exp(b))."""
    if a == float("-inf"):
        return b
    if b == float("-inf"):
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def prefix_beam_search(
    log_probs_1d: np.ndarray,
    tokenizer,
    beam_width: int = 10,
    lm=None,
    lm_weight: float = 0.0,
    token_reward: float = 0.0,
    word_lm=None,
    word_weight: float = 0.0,
    word_bonus: float = 0.0,
    word_lookahead: bool = False,
    word_oov_penalty: float = 0.0,
    prune_margin: float | None = None,
    bias=None,
    bias_boost: float = 0.0,
) -> str:
    """CTC prefix beam search for a single sequence; returns the best text.

    Same arguments as ``prefix_beam_search_nbest``, which keeps the whole
    final beam.
    """
    return prefix_beam_search_nbest(
        log_probs_1d,
        tokenizer,
        beam_width,
        lm=lm,
        lm_weight=lm_weight,
        token_reward=token_reward,
        word_lm=word_lm,
        word_weight=word_weight,
        word_bonus=word_bonus,
        word_lookahead=word_lookahead,
        word_oov_penalty=word_oov_penalty,
        prune_margin=prune_margin,
        bias=bias,
        bias_boost=bias_boost,
    )[0][0]


def prefix_beam_search_nbest(
    log_probs_1d: np.ndarray,
    tokenizer,
    beam_width: int = 10,
    lm=None,
    lm_weight: float = 0.0,
    token_reward: float = 0.0,
    word_lm=None,
    word_weight: float = 0.0,
    word_bonus: float = 0.0,
    word_lookahead: bool = False,
    word_oov_penalty: float = 0.0,
    prune_margin: float | None = None,
    bias=None,
    bias_boost: float = 0.0,
) -> list[tuple[str, float]]:
    """CTC prefix beam search for a single sequence.

    Args:
        log_probs_1d: (T, vocab_size) log-probabilities for one example
        tokenizer:    CharTokenizer
        beam_width:   number of active hypotheses to maintain
        word_lm:      optional word n-gram model (``score(word, context)``); its
                      score is added when a space completes a word, and for
                      the last word at the end
        word_weight:  scale for the word score
        word_bonus:   reward per completed word, so the word score doesn't
                      simply favour fewer, longer words
        word_lookahead: also score the word being spelled, with the best
                      unigram score of any known word it could still become.
                      Without it, a prefix that never adds a space escapes
                      the word score and long glued strings win.
        word_oov_penalty: with lookahead, subtracted once for a word, or a
                      partial word, that no known word starts with
        prune_margin: if set, skip characters whose log-probability at a frame
                      is more than this far below that frame's best, so wide
                      beams stay fast; None tries every character
        bias:         optional ``BiasList`` of words to favour (names, places)
        bias_boost:   bonus per character while the word being spelled is on
                      the way to a listed word, kept when it is completed and
                      taken back if the spelling leaves the list; listed words
                      also skip the OOV penalty

    Returns:
        the final beam as (text, score) pairs, best first, one per distinct text

    Algorithm (Graves et al. 2012, "Sequence Transduction with RNNs"):
    ─────────────────────────────────────────────────────────────────
    We track, for each active prefix l:
        log_Pb(l)  — log-probability of all CTC paths that produce l
                     and end with a BLANK at the current time step
        log_Pn(l)  — log-probability of all CTC paths that produce l
                     and end with a NON-BLANK at the current time step

    At each time step t, for each beam (l, last_c, log_Pb, log_Pn):

    1. Output BLANK:
        → prefix unchanged, prob adds to log_Pb
        log_Pb(l)  += log(Pb + Pn) + log_p(blank, t)

    2. Output c == last_c  (same char as last non-blank in l):
        → "holding" the current char (not extending prefix):
        log_Pn(l)  += log_Pn + log_p(c, t)
        → "new occurrence" after blank (extending prefix with repeated char):
        log_Pn(l+c) += log_Pb + log_p(c, t)

    3. Output c != last_c  (different char):
        → always extends prefix:
        log_Pn(l+c) += log(Pb + Pn) + log_p(c, t)

    After each time step, prune beam to top beam_width by log(Pb + Pn).
    """
    if beam_width < 1 or lm_weight < 0 or word_weight < 0 or word_oov_penalty < 0:
        raise ValueError("Beam width must be positive and LM weights nonnegative")
    if prune_margin is not None and prune_margin <= 0:
        raise ValueError("Prune margin must be positive")
    if bias_boost < 0:
        raise ValueError("Bias boost must be nonnegative")
    # Optional training-only character n-gram shallow fusion. Backoff scores
    # are ranking scores, not calibrated probabilities or verified corrections.
    lm_scores = {(): 0.0}
    use_lm_words = word_lm is not None and word_weight > 0
    use_bias = bias is not None and bias_boost > 0 and len(bias) > 0
    use_words = use_lm_words or use_bias
    space = tokenizer._char_to_id.get(" ")
    # prefix -> (word score so far, completed words, current partial word)
    word_state = {(): (0.0, (), "")}

    def word_context(words):
        size = getattr(word_lm, "context_size", 2)
        return ["<s>"] * max(0, size - len(words)) + list(words[-size:])

    prefixes = word_prefix_scores(word_lm) if use_lm_words and word_lookahead else None

    def word_score(word, words):
        listed = use_bias and word in bias.words
        score = bias_boost * len(word) if listed else 0.0
        if use_lm_words:
            score += word_weight * word_lm.score(word, word_context(words)) + word_bonus
            if prefixes is not None and word not in prefixes["words"] and not listed:
                score -= word_oov_penalty
        return score

    def partial_score(partial):
        # Estimate for the word still being spelled; replaced by word_score
        # once a space (or the end) completes it, so a bias bonus for a
        # spelling that leaves the list disappears again.
        if not partial:
            return 0.0
        on_list = use_bias and partial in bias.prefixes
        score = bias_boost * len(partial) if on_list else 0.0
        if prefixes is None:
            return score
        best = prefixes["best"].get(partial)
        if best is None:
            return score + word_weight * prefixes["floor"] - (0.0 if on_list else word_oov_penalty)
        return score + word_weight * best

    def words_for(prefix):
        if prefix not in word_state:
            total, words, partial = words_for(prefix[:-1])
            if prefix[-1] == space:
                if partial:
                    total += word_score(partial, words)
                    words = words + (partial,)
                partial = ""
            else:
                partial += tokenizer._id_to_char.get(prefix[-1], "")
            word_state[prefix] = (total, words, partial)
        return word_state[prefix]

    def rank(key, probabilities):
        prefix = key[0]
        if lm is not None and lm_weight:
            if prefix not in lm_scores:
                parent = prefix[:-1]
                context_size = getattr(lm, "context_size", 2)
                context = [tokenizer._id_to_char.get(i, "<unk>") for i in parent[-context_size:]]
                context = ["<s>"] * (context_size - len(context)) + context
                lm_scores[prefix] = lm_scores[parent] + lm.score(
                    tokenizer._id_to_char.get(prefix[-1], "<unk>"), context
                )
            bonus = lm_weight * lm_scores[prefix]
        else:
            bonus = 0.0
        if use_words:
            total, _, partial = words_for(prefix)
            bonus += total + partial_score(partial)
        return _logsumexp(*probabilities) + bonus + token_reward * len(prefix)

    def final_rank(key, probabilities):
        score = rank(key, probabilities)
        if use_words:
            _, words, partial = words_for(key[0])
            if partial:
                score += word_score(partial, words) - partial_score(partial)
        return score

    BLANK = tokenizer.blank_id
    # Skip tokens that should never appear in CTC output
    SKIP = {tokenizer.pad_id, tokenizer.bos_id, tokenizer.eos_id}
    NEG_INF = float("-inf")

    V = log_probs_1d.shape[1]

    # beam: dict mapping (prefix_tuple, last_char_id_or_None) → (log_Pb, log_Pn)
    # Initial state: empty prefix, no last char, all probability is "blank"
    # (log_Pb=0 means Pb=1.0; log_Pn=-inf means Pn=0.0)
    beam: dict[tuple, tuple[float, float]] = {((), None): (0.0, NEG_INF)}

    for t in range(log_probs_1d.shape[0]):
        lp = log_probs_1d[t]  # (V,) log-probabilities at frame t
        if prune_margin is None:
            candidates = range(V)
        else:
            floor = float(lp.max()) - prune_margin
            candidates = np.flatnonzero(lp >= floor).tolist()
        new_beam: dict[tuple, tuple[float, float]] = {}

        def _update(key: tuple, add_log_pb: float, add_log_pn: float) -> None:
            old_pb, old_pn = new_beam.get(key, (NEG_INF, NEG_INF))
            new_beam[key] = (
                _logsumexp(old_pb, add_log_pb),
                _logsumexp(old_pn, add_log_pn),
            )

        for (prefix, last_c), (log_pb, log_pn) in beam.items():
            log_p_total = _logsumexp(log_pb, log_pn)

            # Case 1: output blank
            _update((prefix, last_c), log_p_total + lp[BLANK], NEG_INF)

            # Case 2 & 3: output non-blank character
            for c in candidates:
                if c == BLANK or c in SKIP:
                    continue
                log_pc = float(lp[c])
                if log_pc == NEG_INF:
                    continue

                if c == last_c:
                    # Same char as the last non-blank in prefix:
                    # Either "hold" (doesn't extend prefix, uses Pn path)
                    _update((prefix, last_c), NEG_INF, log_pn + log_pc)
                    # Or "new occurrence after blank" (extends prefix, uses Pb path)
                    _update((prefix + (c,), c), NEG_INF, log_pb + log_pc)
                else:
                    # Different char: always extends the prefix
                    _update((prefix + (c,), c), NEG_INF, log_p_total + log_pc)

        # Prune to top beam_width hypotheses by total log-probability
        beam = dict(
            sorted(
                new_beam.items(),
                key=lambda kv: rank(kv[0], kv[1]),
                reverse=True,
            )[:beam_width]
        )
        if lm is not None and lm_weight:
            # Only surviving prefixes can become parents on the next frame.
            lm_scores = {key[0]: lm_scores[key[0]] for key in beam}
        if use_words:
            word_state = {key[0]: word_state[key[0]] for key in beam}

    # Rank the final beam, completing the last word; the key's last
    # character is fixed by its prefix, so each prefix appears once.
    # Stable sort: ties keep beam order, as the single-best search always did.
    ranked = sorted(
        ((final_rank(k, v), k[0]) for k, v in beam.items()),
        key=lambda r: r[0],
        reverse=True,
    )
    results, seen = [], set()
    for score, prefix in ranked:
        text = tokenizer.decode(list(prefix), skip_special=True)
        if text not in seen:
            seen.add(text)
            results.append((text, float(score)))
    return results


def beam_decode(
    log_probs: torch.Tensor,
    tokenizer,
    beam_width: int = 10,
    lm=None,
    lm_weight: float = 0.0,
    token_reward: float = 0.0,
    word_lm=None,
    word_weight: float = 0.0,
    word_bonus: float = 0.0,
    word_lookahead: bool = False,
    word_oov_penalty: float = 0.0,
    prune_margin: float | None = None,
    nbest: bool = False,
    bias=None,
    bias_boost: float = 0.0,
) -> list:
    """Run ``prefix_beam_search`` on each element of a batch.

    Args:
        log_probs:  (T, B, vocab_size) model output, time-first
        tokenizer:  CharTokenizer
        beam_width: beams per example

    Returns:
        one decoded string per batch element
    """
    if log_probs.ndim == 2:
        log_probs = log_probs.unsqueeze(1)

    T, B, V = log_probs.shape
    lp_np = log_probs.detach().cpu().numpy()  # (T, B, V)

    results = []
    for b in range(B):
        # lp_np[:, b, :] has shape (T, V) — exactly what prefix_beam_search expects
        ranked = prefix_beam_search_nbest(
            lp_np[:, b, :],
            tokenizer,
            beam_width,
            lm=lm,
            lm_weight=lm_weight,
            token_reward=token_reward,
            word_lm=word_lm,
            word_weight=word_weight,
            word_bonus=word_bonus,
            word_lookahead=word_lookahead,
            word_oov_penalty=word_oov_penalty,
            prune_margin=prune_margin,
            bias=bias,
            bias_boost=bias_boost,
        )
        results.append(ranked if nbest else ranked[0][0])

    return results
