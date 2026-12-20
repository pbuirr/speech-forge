import hashlib
import json
import sys
from pathlib import Path

import pytest

import numpy as np
import soundfile as sf

from linguaforge.speech.corpus import load_metadata
from linguaforge.speech.dataset import load_manifest
from linguaforge.speech.tokenizer import CharTokenizer


def prompts_by_bucket():
    """Two SLR83-style prompt IDs for each hash bucket 0-9."""
    found = {}
    i = 0
    while any(len(found.get(b, [])) < 2 for b in range(10)):
        prompt = f"EN{i:04d}"
        bucket = int(hashlib.sha256(prompt.encode()).hexdigest()[:8], 16) % 10
        if len(found.setdefault(bucket, [])) < 2:
            found[bucket].append(prompt)
        i += 1
    return found


def build_source(root):
    source = root / "dialects"
    buckets = prompts_by_bucket()
    prompts = [p for b in range(10) for p in buckets[b]]
    index = []
    speakers = {
        "irish_english_male": [("irm", "11111"), ("irm", "04310")],
        "northern_english_female": [("nof", "22222"), ("nof", "03397")],
        "scottish_english_female": [("scf", "04310")],
        "southern_english_male": [("som", "33333"), ("som", "04310")],
    }
    n = 0
    for archive, groups in speakers.items():
        for group, code in groups:
            folder = source / archive
            folder.mkdir(parents=True, exist_ok=True)
            for prompt in prompts:
                n += 1
                name = f"{group}_{code}_{n:011d}"
                sf.write(folder / f"{name}.wav", np.full(16000, 0.1, np.float32), 16000)
                words = prompt[2:].translate(str.maketrans("0123456789", "abcdefghij"))
                index.append(f"{prompt}, {name}, line {words} text")
    (source / "line_index_all.csv").write_text("\n".join(index) + "\n", encoding="utf-8")
    libri = root / "libri"
    libri.mkdir()
    for split, speaker in (("train", 1), ("dev", 2), ("test", 3)):
        audio = libri / f"{speaker}-1-1.flac"
        sf.write(audio, np.zeros(16000, np.float32), 16000)
        (libri / f"{split}.tsv").write_text(f"{audio.name}\thello {split}\n", encoding="utf-8")
    tokenizer = root / "tok.json"
    CharTokenizer().save(tokenizer)
    return source, libri, tokenizer, buckets


def run(monkeypatch, source, libri, tokenizer, output, *extra):
    from scripts.speech import prepare_dialect_speech as script

    argv = [
        "x",
        "--source",
        str(source),
        "--librispeech",
        str(libri),
        "--tokenizer",
        str(tokenizer),
    ]
    monkeypatch.setattr(sys, "argv", argv + ["--output", str(output), *extra])
    script.main()
    return json.loads((output / "selection.json").read_text())


def test_more_archives_and_prompts_leave_dev_and_test_alone(tmp_path, monkeypatch):
    source, libri, tokenizer, buckets = build_source(tmp_path)
    base = run(monkeypatch, source, libri, tokenizer, tmp_path / "mixed")
    # Dev: code 04310 in two original archives x 4 prompts in buckets 6-7.
    # Test: code 03397 x 4 prompts in buckets 8-9. Train: 2 speakers x 12 prompts in buckets 0-5.
    assert base["dialect_counts"] == {"train": 24, "dev": 8, "test": 4}
    assert base["archives"] == [
        "irish_english_male",
        "northern_english_female",
        "scottish_english_female",
    ]
    manifest = (tmp_path / "mixed" / "dialect_dev.tsv").read_text()
    assert manifest.startswith("../dialects/")

    wide = tmp_path / "wide"
    more = run(
        monkeypatch,
        source,
        libri,
        tokenizer,
        wide,
        "--archives",
        "all",
        "--train-prompts",
        "heldout",
        "--corpus-labels",
        "dialect",
    )
    for split in ("dev", "test"):
        old = load_manifest(tmp_path / "mixed" / f"dialect_{split}.tsv")
        new = load_manifest(wide / f"dialect_{split}.tsv")
        assert sorted(str(Path(p).resolve()) for p, _ in old) == sorted(
            str(Path(p).resolve()) for p, _ in new
        )
    # Held-out prompts: the 4 dev and 4 test prompts. Train speakers (2 old, 1 new)
    # may read the other 12 prompts; buckets 6-9 prompts are all used by dev/test here.
    assert more["heldout_prompts"] == 8
    assert more["dialect_counts"]["train"] == 3 * 12
    assert more["exclusions"]["held_out_speaker_in_added_archive"] == 20
    corpora = {r["corpus"] for r in load_metadata(wide / "metadata.jsonl").values()}
    assert "SLR83-Southern-English" in corpora and "SLR83" not in corpora
    # Running again into a folder whose dev set differs is refused.
    (wide / "dialect_dev.tsv").write_text(manifest.splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="membership"):
        run(monkeypatch, source, libri, tokenizer, wide, "--archives", "all")


def test_archive_list_follows_the_line_index(tmp_path):
    from scripts.speech.download_speech_dialects import ALL_ARCHIVES, check_archive_list

    index = tmp_path / "index.csv"
    index.write_text("EN1, wef_1_2, a\nEN2, irm_3_4, b\n")
    assert check_archive_list(index) == ["irish_english_male.zip", "welsh_english_female.zip"]
    assert len(ALL_ARCHIVES) == 11
    index.write_text("EN1, xxf_1_2, a\n")
    with pytest.raises(ValueError, match="no known archive"):
        check_archive_list(index)


def test_librispeech_rows_can_come_from_an_existing_mixed_folder(tmp_path, monkeypatch):
    from scripts.speech import prepare_dialect_speech as script

    source, libri, tokenizer, _ = build_source(tmp_path)
    run(monkeypatch, source, libri, tokenizer, tmp_path / "mixed")
    argv = ["x", "--source", str(source), "--tokenizer", str(tokenizer)]
    argv += ["--librispeech", str(tmp_path / "missing")]
    argv += ["--librispeech-from-mixed", str(tmp_path / "mixed")]
    argv += ["--output", str(tmp_path / "rebuilt"), "--archives", "all"]
    argv += ["--train-prompts", "heldout"]
    monkeypatch.setattr(sys, "argv", argv)
    script.main()
    for split in ("train", "dev", "test"):
        old = load_manifest(libri / f"{split}.tsv")
        new = load_manifest(tmp_path / "rebuilt" / f"{split}.tsv")
        dialect = {
            str(Path(p).resolve())
            for p, _ in load_manifest(tmp_path / "rebuilt" / f"dialect_{split}.tsv")
        }
        librispeech = [
            (str(Path(p).resolve()), t) for p, t in new if str(Path(p).resolve()) not in dialect
        ]
        # The LibriSpeech rows are carried over once, and no SLR83 row is taken twice.
        assert librispeech == [(str(Path(p).resolve()), t) for p, t in old]
        assert len(new) == len(librispeech) + len(dialect)
