import json
from pathlib import Path
import sys

import numpy as np
import pytest
import soundfile as sf


def make_corpus(folder, name, speakers, clips, metadata_name="metadata.jsonl"):
    folder.mkdir(parents=True, exist_ok=True)
    lines, records = [], []
    for s in range(speakers):
        for c in range(clips):
            wav = folder / f"{name}_{s}_{c}.wav"
            sf.write(wav, np.zeros(8000, dtype="float32"), 16000)
            text = f"frase {name} número {s} {c}"
            lines.append(f"{wav.name}\t{text}\n")
            records.append(
                {
                    "file": wav.name,
                    "text": text,
                    "speaker": f"{name}:{s}",
                    "corpus": name,
                    "language": "es",
                    "license": "CC BY 4.0",
                    "source": "test",
                    "prompt_id": f"{s}-{c}",
                }
            )
    (folder / "dev.tsv").write_text("".join(lines), encoding="utf-8")
    (folder / metadata_name).write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
    )
    return folder / "dev.tsv"


def run(monkeypatch, argv):
    from scripts.speech import prepare_spanish_promotion as script

    monkeypatch.setattr(sys, "argv", ["x", *argv])
    script.main()


def test_spanish_promotion_sets_are_even_exclusive_and_frozen(tmp_path, monkeypatch):
    from linguaforge.speech.corpus import load_metadata
    from linguaforge.speech.dataset import load_manifest

    mls = make_corpus(
        tmp_path / "mls_es", "mls", speakers=4, clips=10, metadata_name="metadata_test.jsonl"
    )
    fleurs = make_corpus(tmp_path / "fleurs_es", "fleurs", speakers=3, clips=2)
    tuning = tmp_path / "tuning.tsv"
    tuning.write_text(f"{mls.parent / 'mls_0_0.wav'}\tfrase mls número 0 0\n", encoding="utf-8")
    out = tmp_path / "promo_es"
    argv = ["--set", f"mls={mls}", "--set", f"fleurs={fleurs}", "--output", str(out)]
    argv += ["--max-clips", "8", "--exclude-manifest", str(tuning)]
    run(monkeypatch, argv)

    selection = json.loads((out / "selection.json").read_text())
    assert selection["sets"]["mls"]["examples"] == 8
    assert selection["sets"]["mls"]["speakers"] == 4
    assert selection["sets"]["mls"]["excluded_clips"] == 1
    assert selection["sets"]["fleurs"]["examples"] == 6
    rows = [str(Path(p).resolve()) for p, _ in load_manifest(out / "mls.tsv")]
    assert str((mls.parent / "mls_0_0.wav").resolve()) not in rows
    # Two clips per speaker, and the metadata written beside the sets resolves to the same audio.
    metadata = load_metadata(out / "metadata.jsonl")
    assert sorted(metadata[p]["speaker"] for p in rows) == [
        f"mls:{s}" for s in range(4) for _ in range(2)
    ]
    first = (out / "mls.tsv").read_text()

    # Same inputs: same sets. Different exclusions would change a frozen set: stop.
    run(monkeypatch, argv)
    assert (out / "mls.tsv").read_text() == first
    chosen = Path(rows[0])
    tuning.write_text(f"{chosen}\t{metadata[rows[0]]['text']}\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="frozen"):
        run(monkeypatch, argv)


def test_spanish_promotion_needs_the_tuning_manifest(tmp_path, monkeypatch):
    with pytest.raises(SystemExit) as stop:
        run(monkeypatch, ["--output", str(tmp_path / "x")])
    assert stop.value.code == 2
