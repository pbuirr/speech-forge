import json
import sys
import hashlib
import pytest
from linguaforge.speech.promotion import (
    current_model,
    decide,
    load_history,
    record,
    scores_from_reports,
)


def scores(**wers):
    return {
        name: {"wer": wer, "cer": wer / 2, "examples": 10, "manifest_sha256": name}
        for name, wer in wers.items()
    }


def report(checkpoint, wer, manifest="m", mode="lm02"):
    return {
        "checkpoint_sha256": checkpoint,
        "manifest_sha256": manifest,
        "examples": 10,
        "metrics": {mode: {"wer": wer, "cer": wer / 2}},
    }


def test_first_model_is_promoted():
    assert decide(scores(clean=0.3), None)["promote"]


def test_better_average_is_promoted():
    result = decide(scores(clean=0.20, other=0.40), scores(clean=0.22, other=0.41))
    assert result["promote"]
    assert result["changes"]["clean"] == pytest.approx(-0.02)


def test_worse_average_is_rejected():
    result = decide(scores(clean=0.25, other=0.41), scores(clean=0.22, other=0.41))
    assert not result["promote"]


def test_large_drop_on_one_test_set_blocks_promotion_even_if_average_improves():
    candidate = scores(clean=0.10, dialect=0.60)
    champion = scores(clean=0.20, dialect=0.55)
    assert not decide(candidate, champion)["promote"]
    assert decide(candidate, champion, max_regression=0.06)["promote"]


def test_changed_test_sets_must_be_rescored():
    with pytest.raises(ValueError, match="different sets"):
        decide(scores(clean=0.2), scores(other=0.3))
    changed = scores(clean=0.2)
    changed["clean"]["manifest_sha256"] = "new"
    with pytest.raises(ValueError, match="changed"):
        decide(changed, scores(clean=0.3))


def test_reports_must_share_one_checkpoint_and_mode():
    sha, collected = scores_from_reports({"a": report("x", 0.2), "b": report("x", 0.3)}, "lm02")
    assert sha == "x" and collected["b"]["wer"] == 0.3
    with pytest.raises(ValueError, match="different checkpoints"):
        scores_from_reports({"a": report("x", 0.2), "b": report("y", 0.3)}, "lm02")
    with pytest.raises(ValueError, match="greedy"):
        scores_from_reports({"a": report("x", 0.2)}, "greedy")


def test_history_keeps_rejected_models_and_tracks_the_current_one(tmp_path):
    path = tmp_path / "history.jsonl"
    assert current_model(load_history(path)) is None
    record(path, {"checkpoint_sha256": "a", "promoted": True})
    record(path, {"checkpoint_sha256": "b", "promoted": False})
    history = load_history(path)
    assert [entry["version"] for entry in history] == [1, 2]
    assert current_model(history)["checkpoint_sha256"] == "a"


def test_promote_script_end_to_end(tmp_path, monkeypatch):
    from scripts.speech import promote_speech_model as script

    history = tmp_path / "history.jsonl"

    def run(name, wer, mode="lm02", word_lm=None):
        folder = tmp_path / name
        folder.mkdir(exist_ok=True)
        (folder / "best.pt").write_bytes(name.encode())
        sha = hashlib.sha256(name.encode()).hexdigest()
        path = tmp_path / f"{name}_{mode}_{word_lm}.json"
        data = report(sha, wer, mode=mode)
        if word_lm:
            data["word_lm_sha256"] = word_lm
        path.write_text(json.dumps(data), encoding="utf-8")
        argv = ["x", "--candidate", str(folder), "--report", f"clean={path}", "--mode", mode]
        argv += ["--rule", "simple", "--allow-non-promotion-sets"]
        monkeypatch.setattr(sys, "argv", argv + ["--history", str(history)])
        with pytest.raises(SystemExit) as stop:
            script.main()
        return stop.value.code

    assert run("first", 0.30) == 0
    assert run("worse", 0.35) == 1
    assert run("better", 0.25) == 0
    # Same checkpoint with a better decoder is a new candidate; the same pair twice is refused.
    assert run("better", 0.20, mode="word_w0.5_b1") == 0
    with pytest.raises(SystemExit) as again:
        script.main()
    assert again.value.code == 2
    # The same mode with a different word model file is a new candidate too.
    assert run("better", 0.15, mode="word_w0.5_b1", word_lm="modern") == 0
    assert run("better", 0.15, mode="word_w0.5_b1", word_lm="modern") == 2
    entries = load_history(history)
    assert [e["promoted"] for e in entries] == [True, False, True, True, True]
    assert entries[2]["compared_with"] == 1
    assert entries[-1]["word_lm_sha256"] == "modern"
    assert current_model(entries)["mode"] == "word_w0.5_b1"


# Reports with per-clip rows, for the bootstrap rule.

REFERENCE = "one two three four five six seven eight nine ten"


def hypothesis(errors):
    words = REFERENCE.split()
    return " ".join(["x"] * errors + words[errors:])


def rich_report(checkpoint, errors, mode="lm02", folder="promo", speakers=20, clips=3):
    """errors(speaker, clip) -> word errors for that clip (out of 10 words)."""
    rows = []
    for s in range(speakers):
        for c in range(clips):
            rows.append(
                {
                    "file": f"/{folder}/{100 + s}-1-{c}.flac",
                    "reference": REFERENCE,
                    "hypothesis": hypothesis(errors(s, c)),
                    "speaker": f"librispeech:{100 + s}",
                }
            )
    total = sum(errors(s, c) for s in range(speakers) for c in range(clips))
    wer = total / (10 * len(rows))
    return {
        "checkpoint_sha256": checkpoint,
        "manifest_sha256": folder,
        "examples": len(rows),
        "metrics": {mode: {"wer": wer, "cer": wer / 2, "rows": rows}},
    }


def rich_scores(errors, folder="promo", **kw):
    return scores_from_reports(
        {"promo-clean": rich_report("c", errors, folder=folder, **kw)}, "lm02"
    )[1]


def test_word_errors_and_compact_rows():
    from linguaforge.speech.promotion import word_errors

    assert word_errors("a b c", "a x c d") == 2
    collected = rich_scores(lambda s, c: 2)
    utterances = collected["promo-clean"]["utterances"]
    assert len(utterances) == 60 and utterances[0][2:] == [2, 10]
    assert collected["promo-clean"]["wer"] == pytest.approx(0.2)


def test_content_fingerprint_ignores_folder_but_not_clips():
    from linguaforge.speech.overlap import content_fingerprint

    pc = content_fingerprint([("C:\\data\\a\\1-2-3.flac", "Hello there"), ("/x/1-2-4.flac", "b")])
    swan = content_fingerprint(
        [("/work/1-2-4.flac", "b"), ("../LibriSpeech/1-2-3.flac", "hello  there")]
    )
    assert pc == swan
    assert content_fingerprint([("/x/1-2-5.flac", "b")]) != content_fingerprint(
        [("/x/1-2-4.flac", "b")]
    )
    # The gate compares content fingerprints, so moving the audio is not a new set.
    assert decide(
        rich_scores(lambda s, c: 1, folder="pc"), rich_scores(lambda s, c: 2, folder="swan")
    )["promote"]


def test_bootstrap_promotes_clear_gains_only():
    from linguaforge.speech.promotion import decide_bootstrap

    champion = rich_scores(lambda s, c: 3)
    clear = rich_scores(lambda s, c: 2)
    result = decide_bootstrap(clear, champion)
    assert result["promote"]
    overall = result["bootstrap"]["intervals"]["overall"]
    assert overall["high"] < 0 and overall["difference"] == pytest.approx(-0.1)
    # One speaker improves a lot, the rest get a little worse: the average is lower,
    # so the simple rule promotes, but the interval crosses zero.
    noisy = rich_scores(lambda s, c: 0 if s == 0 else (4 if c == 0 and s % 2 else 3))
    noisy_champion = rich_scores(lambda s, c: 9 if s == 0 else 3)
    assert decide(noisy, noisy_champion)["promote"]
    noisy_result = decide_bootstrap(noisy, noisy_champion)
    assert not noisy_result["promote"]
    assert "noise" in noisy_result["reasons"][0]
    # Same inputs and seed give the same interval.
    assert decide_bootstrap(noisy, noisy_champion)["bootstrap"] == noisy_result["bootstrap"]


def test_bootstrap_blocks_a_clear_regression_on_one_set():
    from linguaforge.speech.promotion import decide_bootstrap

    def two(clean, other):
        return {
            "promo-clean": rich_scores(clean)["promo-clean"],
            "promo-other": rich_scores(other, folder="other")["promo-clean"],
        }

    candidate = two(lambda s, c: 0, lambda s, c: 5)
    champion = two(lambda s, c: 6, lambda s, c: 3)
    result = decide_bootstrap(candidate, champion)
    assert result["bootstrap"]["intervals"]["overall"]["high"] < 0
    assert not result["promote"] and "promo-other" in result["reasons"][-1]
    assert decide_bootstrap(candidate, champion, max_regression=0.25)["promote"]


def test_bootstrap_needs_per_clip_results():
    from linguaforge.speech.promotion import decide_bootstrap

    champion = rich_scores(lambda s, c: 2)
    del champion["promo-clean"]["utterances"]
    with pytest.raises(ValueError, match="per-utterance"):
        decide_bootstrap(rich_scores(lambda s, c: 1), champion)


def test_set_reads_counts_every_role():
    from linguaforge.speech.promotion import set_reads

    score = {"content_sha256": "t", "manifest_sha256": "m"}
    history = [
        {"scores": {"clean": {"manifest_sha256": "m"}}},  # old entry, no content hash
        {"scores": {"promo": {"content_sha256": "p"}}, "report_only": {"clean": score}},
        {"champion_scores": {"clean": {"content_sha256": "t", "manifest_sha256": "other"}}},
    ]
    assert set_reads(history, score) == 3


def test_gate_decides_on_promotion_set_and_records_test_reads(tmp_path, monkeypatch, capsys):
    from scripts.speech import promote_speech_model as script
    from linguaforge.speech.promotion import report_content_fingerprint

    history = tmp_path / "history.jsonl"
    promo = rich_report("x", lambda s, c: 1)
    selection = tmp_path / "selection.json"
    selection.write_text(
        json.dumps(
            {"sets": {"clean": {"content_sha256": report_content_fingerprint(promo, "lm02")}}}
        ),
        encoding="utf-8",
    )

    def run(name, promo_errors, extra=(), test_errors=None, champion=None):
        folder = tmp_path / name
        folder.mkdir(exist_ok=True)
        (folder / "best.pt").write_bytes(name.encode())
        sha = hashlib.sha256(name.encode()).hexdigest()
        path = tmp_path / f"{name}_promo.json"
        path.write_text(json.dumps(rich_report(sha, promo_errors)), encoding="utf-8")
        argv = ["x", "--candidate", str(folder), "--report", f"promo-clean={path}"]
        argv += ["--history", str(history), "--promotion-selection", str(selection), *extra]
        if test_errors:
            test = tmp_path / f"{name}_test.json"
            report = rich_report(sha, test_errors, folder="test", speakers=10)
            test.write_text(json.dumps(report), encoding="utf-8")
            argv += ["--test-report", f"clean={test}"]
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as stop:
            script.main()
        return stop.value.code

    assert run("first", lambda s, c: 3, test_errors=lambda s, c: 2) == 0
    # Test-set results never decide: a much better test score doesn't help here.
    assert run("same", lambda s, c: 3, test_errors=lambda s, c: 0) == 1
    assert run("better", lambda s, c: 2, test_errors=lambda s, c: 5) == 0
    out = capsys.readouterr().out
    assert "95% interval" in out and "scored 3 times" in out
    entries = load_history(history)
    assert [e["promoted"] for e in entries] == [True, False, True]
    assert entries[2]["set_reads"]["clean"] == {
        "role": "report_only",
        "content_sha256": entries[0]["report_only"]["clean"]["content_sha256"],
        "times_scored": 3,
    }
    assert entries[2]["bootstrap"]["intervals"]["overall"]["high"] < 0
    # A test set cannot be used to decide.
    test_path = tmp_path / "better_test.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["x", "--candidate", str(tmp_path / "better"), "--report", f"clean={test_path}"]
        + ["--history", str(history), "--promotion-selection", str(selection)],
    )
    with pytest.raises(SystemExit) as stop:
        script.main()
    assert stop.value.code == 2
    assert "not a promotion set" in capsys.readouterr().err


def test_gate_asks_for_champion_report_when_history_lacks_rows(tmp_path, monkeypatch, capsys):
    from scripts.speech import promote_speech_model as script
    from linguaforge.speech.promotion import report_content_fingerprint

    history = tmp_path / "history.jsonl"
    old = hashlib.sha256(b"old").hexdigest()
    record(
        history,
        {
            "directory": "old",
            "checkpoint_sha256": old,
            "mode": "word",
            "scores": scores(clean=0.12),
            "promoted": True,
        },
    )
    selection = tmp_path / "selection.json"
    fingerprint = report_content_fingerprint(rich_report("x", lambda s, c: 1), "lm02")
    selection.write_text(json.dumps({"sets": {"clean": {"content_sha256": fingerprint}}}))
    champion = tmp_path / "old_promo.json"
    champion.write_text(json.dumps(rich_report(old, lambda s, c: 3, mode="word")))

    def run(name, errors, *extra):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "best.pt").write_bytes(name.encode())
        path = tmp_path / f"{name}.json"
        sha = hashlib.sha256(name.encode()).hexdigest()
        path.write_text(json.dumps(rich_report(sha, errors, mode="word")))
        argv = [
            "x",
            "--candidate",
            str(folder),
            "--report",
            f"promo-clean={path}",
            "--mode",
            "word",
        ]
        argv += ["--history", str(history), "--promotion-selection", str(selection), *extra]
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as stop:
            script.main()
        return stop.value.code

    assert run("new", lambda s, c: 3) == 2
    assert "--champion-report" in capsys.readouterr().err
    assert run("new2", lambda s, c: 3, "--champion-report", f"promo-clean={champion}") == 1
    # The rescored champion results are kept, so the next candidate needs no rescoring.
    assert load_history(history)[-1]["champion_scores"]["promo-clean"]["utterances"]
    assert run("new3", lambda s, c: 2) == 0


def test_gate_requires_every_promotion_set_including_the_noisy_copy(tmp_path, monkeypatch, capsys):
    from scripts.speech import promote_speech_model as script
    from linguaforge.speech.promotion import report_content_fingerprint

    clean = rich_report("x", lambda s, c: 1)
    noisy = rich_report("x", lambda s, c: 1, speakers=21)  # different clips
    selections = []
    for folder, report in (("speech_promotion", clean), ("speech_noisy", noisy)):
        path = tmp_path / folder / "selection.json"
        path.parent.mkdir()
        fingerprint = report_content_fingerprint(report, "lm02")
        path.write_text(json.dumps({"sets": {"clean": {"content_sha256": fingerprint}}}))
        selections += ["--promotion-selection", str(path)]
    folder = tmp_path / "first"
    folder.mkdir()
    (folder / "best.pt").write_bytes(b"first")
    sha = hashlib.sha256(b"first").hexdigest()
    reports = []
    for name, speakers in (("promo-clean", 20), ("noisy-clean", 21)):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(rich_report(sha, lambda s, c: 1, speakers=speakers)))
        reports += ["--report", f"{name}={path}"]
    base = ["x", "--candidate", str(folder), "--history", str(tmp_path / "h.jsonl"), *selections]

    monkeypatch.setattr(sys, "argv", base + reports[:2])
    with pytest.raises(SystemExit) as stop:
        script.main()
    assert stop.value.code == 2
    assert "speech_noisy/clean" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", base + reports)
    with pytest.raises(SystemExit) as stop:
        script.main()
    assert stop.value.code == 0


def test_selection_spec_keeps_only_named_sets(tmp_path):
    from scripts.speech.promote_speech_model import promotion_fingerprints, selection_spec

    first = tmp_path / "speech_promotion" / "selection.json"
    first.parent.mkdir()
    first.write_text(json.dumps({"sets": {"clean": {"content_sha256": "a"}}}))
    fleurs = tmp_path / "fleurs_en" / "selection.json"
    fleurs.parent.mkdir()
    fleurs.write_text(
        json.dumps({"sets": {"dev": {"content_sha256": "d"}, "test": {"content_sha256": "t"}}})
    )
    assert selection_spec(f"{fleurs}:dev") == (fleurs, {"dev"})
    assert selection_spec(str(fleurs)) == (fleurs, None)
    found = promotion_fingerprints([str(first), f"{fleurs}:dev"])
    assert found == {"a": "speech_promotion/clean", "d": "fleurs_en/dev"}
    # A FLEURS folder that isn't built yet simply doesn't count.
    assert promotion_fingerprints([str(first), f"{tmp_path / 'missing.json'}:dev"]) == {
        "a": "speech_promotion/clean"
    }


def test_language_picks_its_own_history_and_refuses_other_languages(tmp_path, monkeypatch, capsys):
    from scripts.speech import promote_speech_model as script
    from linguaforge.speech.promotion import report_content_fingerprint

    promo = rich_report("x", lambda s, c: 1)
    selection = tmp_path / "speech_promotion_es" / "selection.json"
    selection.parent.mkdir()
    fingerprint = report_content_fingerprint(promo, "lm02")
    selection.write_text(json.dumps({"sets": {"mls": {"content_sha256": fingerprint}}}))
    english = tmp_path / "history.jsonl"
    spanish = tmp_path / "history_es.jsonl"
    monkeypatch.setitem(script.DEFAULTS, "es", {"selections": [selection], "history": spanish})
    monkeypatch.setitem(script.DEFAULTS, "en", {"selections": [selection], "history": english})
    folder = tmp_path / "es_model"
    folder.mkdir()
    (folder / "best.pt").write_bytes(b"es")
    sha = hashlib.sha256(b"es").hexdigest()

    def run(language, report_language):
        report = rich_report(sha, lambda s, c: 1)
        if report_language:
            report["language"] = report_language
        path = tmp_path / "mls.json"
        path.write_text(json.dumps(report))
        argv = ["x", "--candidate", str(folder), "--report", f"mls={path}"]
        monkeypatch.setattr(sys, "argv", argv + ["--language", language])
        with pytest.raises(SystemExit) as stop:
            script.main()
        return stop.value.code

    # A Spanish model can't enter the English history, nor an old (English) report the Spanish one.
    assert run("en", "es") == 2
    assert "trained for es" in capsys.readouterr().err
    assert run("es", None) == 2
    assert "trained for en" in capsys.readouterr().err
    assert run("es", "es") == 0
    assert not english.exists()
    entry = load_history(spanish)[0]
    assert entry["language"] == "es" and entry["promoted"] and entry["version"] == 1
