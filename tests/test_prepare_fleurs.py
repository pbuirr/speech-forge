import json
import sys
import tarfile

import numpy as np
import pytest
import soundfile as sf


def make_split(raw, split, rows, tmp_path):
    raw.mkdir(parents=True, exist_ok=True)
    lines = []
    with tarfile.open(raw / f"{split}.tar.gz", "w:gz") as archive:
        for i, (name, text) in enumerate(rows):
            wav = tmp_path / name
            sf.write(wav, np.zeros(16000, dtype="float32"), 16000)
            archive.add(wav, arcname=f"{split}/{name}")
            lines.append(f"{i}\t{name}\t{text}\t{text.lower()}\tx\ty\tFEMALE\n")
    (raw / f"{split}.tsv").write_text("".join(lines), encoding="utf-8")


def test_spanish_fleurs_sets_spell_numbers_drop_unclear_and_freeze(tmp_path, monkeypatch):
    from linguaforge.speech.corpus import load_metadata
    from linguaforge.speech.tokenizer import CharTokenizer
    from scripts.speech import prepare_fleurs

    out = tmp_path / "fleurs_es"
    make_split(
        out / "raw",
        "test",
        [
            ("a.wav", "¿Dónde está Málaga?"),
            ("b.wav", "Llegaron 3 trenes."),
            ("c.wav", "Hay 21 casas."),
        ],
        tmp_path,
    )
    make_split(out / "raw", "dev", [("d.wav", "El año 1990 fue largo.")], tmp_path)
    tokenizer = tmp_path / "tok.json"
    CharTokenizer("spanish").save(tokenizer)
    argv = ["x", "--fleurs-language", "es_419", "--language", "es", "--tokenizer", str(tokenizer)]
    argv += ["--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    prepare_fleurs.main()
    assert (out / "test.tsv").read_text().splitlines() == [
        "audio/test/a.wav\tdónde está málaga",
        "audio/test/b.wav\tllegaron tres trenes",
    ]
    assert (
        out / "dev.tsv"
    ).read_text() == "audio/dev/d.wav\tel año mil novecientos noventa fue largo\n"
    selection = json.loads((out / "selection.json").read_text())
    assert selection["sets"]["test"]["excluded"]["numbers_unclear"] == 1
    records = load_metadata(out / "metadata.jsonl")
    assert {r["corpus"] for r in records.values()} == {"FLEURS-es_419-test", "FLEURS-es_419-dev"}
    # Frozen: a changed transcript stops the rebuild.
    tsv = out / "raw/test.tsv"
    tsv.write_text(tsv.read_text().replace("Málaga", "Madrid"), encoding="utf-8")
    with pytest.raises(SystemExit):
        prepare_fleurs.main()
