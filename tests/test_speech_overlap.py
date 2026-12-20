import json
import sys

import numpy as np
import pytest
import soundfile as sf

from linguaforge.speech.overlap import (
    EvaluationText,
    content_fingerprint,
    iter_text,
    pcm_fingerprint,
    text_overlap,
)

EVAL = [
    "the quick brown fox jumps over the lazy dog today",
    "yes sir",
    "she sells sea shells by the sea shore",
]


def librispeech(root, split, speakers, clips=8, seconds=1.5):
    """A tiny LibriSpeech-style tree with one chapter per speaker."""
    for speaker in speakers:
        folder = root / split / str(speaker) / "10"
        folder.mkdir(parents=True)
        lines = []
        for utt in range(clips):
            name = f"{speaker}-10-{utt:04d}"
            tone = np.sin(np.arange(int(16000 * seconds)) * (speaker + utt) / 50.0) * 0.3
            sf.write(folder / f"{name}.flac", tone.astype(np.float32), 16000)
            voice = chr(ord("A") + speaker % 26)
            text = f"ROOM {utt}" if utt == 7 else f"SPEAKER {voice} SAYS LINE {'A' * (utt + 1)}"
            lines.append(f"{name} {text}")
        (folder / f"{speaker}-10.trans.txt").write_text("\n".join(lines) + "\n")


def test_text_overlap_counts_exact_and_ngram_matches():
    training = [
        "The quick brown fox jumps over the lazy dog, today!",
        "yes sir",
        "he said she sells sea shells by the sea every day",
        "nothing to see here",
    ]
    counts = text_overlap(EVAL, training, n=8, min_words=4)
    assert counts["exact_matches"] == 1 and counts["short_exact_matches"] == 1
    assert counts["training_lines"] == 4
    # Eval 8-grams: 3 from the first sentence, 1 from the third; the first three are shared.
    assert counts["evaluation_ngrams"] == 4 and counts["shared_ngrams"] == 3
    checker = EvaluationText(EVAL)
    assert checker.line_overlap("YES SIR") == "exact"
    assert checker.line_overlap("so the quick brown fox jumps over the lazy dog") == "ngram"
    assert checker.line_overlap("a quiet line") is None


def test_iter_text_reads_manifests_metadata_and_text(tmp_path):
    (tmp_path / "a.tsv").write_text("x.wav\thello there\n# note\n", encoding="utf-8")
    (tmp_path / "b.jsonl").write_text(json.dumps({"text": "hi"}) + "\n", encoding="utf-8")
    (tmp_path / "c.txt").write_text("one\ntwo\n", encoding="utf-8")
    assert [t.strip() for t in iter_text(tmp_path / "a.tsv")] == ["hello there"]
    assert list(iter_text(tmp_path / "b.jsonl")) == ["hi"]
    assert [t.strip() for t in iter_text(tmp_path / "c.txt")] == ["one", "two"]


def test_pcm_fingerprint_ignores_container_and_channels(tmp_path):
    tone = (np.sin(np.arange(8000) / 7.0) * 12000).astype(np.int16)
    sf.write(tmp_path / "a.flac", tone, 16000)
    sf.write(tmp_path / "b.wav", np.stack([tone, tone], axis=1), 16000, subtype="PCM_16")
    sf.write(tmp_path / "c.wav", tone[::-1], 16000, subtype="PCM_16")
    assert pcm_fingerprint(tmp_path / "a.flac") == pcm_fingerprint(
        (tmp_path / "b.wav").read_bytes()
    )
    assert pcm_fingerprint(tmp_path / "a.flac") != pcm_fingerprint(tmp_path / "c.wav")


def test_evaluation_stops_on_lm_text_overlap():
    from scripts.speech.evaluate_speech_decoding import check_text_overlap

    rows = [("a.flac", EVAL[0]), ("b.flac", "yes sir")]
    with pytest.raises(SystemExit, match="LM training text"):
        check_text_overlap(rows, [("t.flac", EVAL[0])])
    allowed = check_text_overlap(rows, [("t.flac", EVAL[0])], allow=True)
    assert allowed["exact_matches"] == 1
    # Short coincidences are counted but don't stop the run.
    assert check_text_overlap(rows, [("t.flac", "yes sir")])["short_exact_matches"] == 1


def test_check_text_overlap_script_filters(tmp_path, monkeypatch, capsys):
    from scripts.speech import check_text_overlap as script

    manifest = tmp_path / "test.tsv"
    manifest.write_text("".join(f"{i}.flac\t{t}\n" for i, t in enumerate(EVAL)), encoding="utf-8")
    corpus = tmp_path / "lm.txt"
    corpus.write_text(
        "SHE SELLS SEA SHELLS BY THE SEA SHORE\n"
        "AND THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG\n"
        "A LINE THAT IS FINE\n",
        encoding="utf-8",
    )
    out = tmp_path / "filtered.txt"
    argv = ["x", str(corpus), "--against", str(manifest), "--filter-output", str(out)]
    monkeypatch.setattr(sys, "argv", argv + ["--json", str(tmp_path / "r.json")])
    with pytest.raises(SystemExit) as stop:
        script.main()
    assert stop.value.code == 1
    assert out.read_text() == "A LINE THAT IS FINE\n"
    saved = json.loads((tmp_path / "r.json").read_text())
    assert saved["filtered"] == {"output": str(out), "kept": 1, "dropped": 2}
    monkeypatch.setattr(sys, "argv", ["x", str(out), "--against", str(manifest)])
    with pytest.raises(SystemExit) as clean:
        script.main()
    assert clean.value.code == 0


def test_promotion_set_is_frozen_speaker_disjoint_and_portable(tmp_path, monkeypatch):
    from scripts.speech import prepare_promotion_set as script

    root = tmp_path / "LibriSpeech"
    librispeech(root, "dev-clean", [11, 12, 13])
    librispeech(root, "dev-other", [21, 22])
    train = tmp_path / "train.tsv"
    train.write_text(f"{root}/dev-clean/12/10/12-10-0000.flac\tx\n", encoding="utf-8")
    output = tmp_path / "promo"
    argv = ["x", "--librispeech", str(root), "--output", str(output)]
    argv += ["--exclude-manifest", str(train), "--per-speaker", "3"]
    monkeypatch.setattr(sys, "argv", argv)
    script.main()
    selection = json.loads((output / "selection.json").read_text())
    clean = (output / "clean.tsv").read_text().splitlines()
    assert len(clean) == 6 and selection["sets"]["clean"]["speakers"] == 2
    assert not any("/12-10-" in line for line in clean)
    assert selection["sets"]["clean"]["excluded_speakers"] == ["12"]
    # Clip 7 has a digit in its transcript, so it is never eligible.
    assert not any("-0007" in line for line in clean)
    assert all(line.startswith("../LibriSpeech/dev-clean/") for line in clean)
    rows = [(p, t) for p, t in (line.split("\t") for line in clean)]
    assert selection["sets"]["clean"]["content_sha256"] == content_fingerprint(rows)
    first = (output / "clean.tsv").read_bytes()
    script.main()  # same inputs: same files
    assert (output / "clean.tsv").read_bytes() == first
    # Different exclusions would change the frozen set, so it stops.
    train.write_text(f"{root}/dev-clean/11/10/11-10-0000.flac\tx\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="frozen"):
        script.main()


def test_fresh_test_rewrites_old_absolute_manifest_without_changing_clips(tmp_path, monkeypatch):
    from scripts.speech import prepare_fresh_speech_test as script
    from linguaforge.speech.tokenizer import CharTokenizer

    root = tmp_path / "LibriSpeech"
    librispeech(root, "test-clean", [31, 32], clips=6)
    tokenizer = tmp_path / "tok.json"
    CharTokenizer().fit(["speaker says line a"]).save(tokenizer)
    output = tmp_path / "fresh"
    argv = ["x", "--librispeech", str(root), "--output", str(output), "--tokenizer", str(tokenizer)]
    monkeypatch.setattr(sys, "argv", argv)
    script.main()
    relative = (output / "test.tsv").read_text()
    assert relative.startswith("../LibriSpeech/test-clean/")
    # The format the script used to write: absolute paths, same clips.
    absolute = "".join(
        f"{(output / p).resolve()}\t{t}" + "\n"
        for p, t in (line.split("\t") for line in relative.splitlines())
    )
    (output / "test.tsv").write_text(absolute)
    script.main()
    assert (output / "test.tsv").read_text() == relative
    selection = json.loads((output / "selection.json").read_text())
    assert selection["previous_manifest_sha256"] != selection["manifest_sha256"]
    (output / "test.tsv").write_text(absolute.splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="changed"):
        script.main()
