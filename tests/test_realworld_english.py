import io
import json
import sys
import tarfile

import numpy as np
import soundfile as sf

from linguaforge.speech.dataset import load_manifest


def wav_bytes(seconds=1.0, rate=22050):
    buf = io.BytesIO()
    t = np.arange(int(seconds * rate)) / rate
    sf.write(buf, (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), rate, format="WAV")
    return buf.getvalue()


def fake_site(tmp_path):
    tar_path = tmp_path / "test.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        for name in ("1.wav", "2.wav"):
            data = wav_bytes(rate=16000)
            info = tarfile.TarInfo("test/" + name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    tsv = (
        "10\t1.wav\tThe cat sat on the mat.\tthe cat sat on the mat\tx\t16000\tFEMALE\n"
        "11\t2.wav\tIt cost 5 dollars.\tit cost five dollars\tx\t16000\tMALE\n"
    ).encode()
    page = b"<dl><dt>birth place:</dt><dd>Chicago, Illinois, USA</dd></dl>"
    files = {
        "audio/english10.mp3": wav_bytes(),
        "samples/english10/": page,
        "audio/spanish1.mp3": wav_bytes(),
        "samples/spanish1/": b"",
        "en_us/test.tsv": tsv,
        "en_us/audio/test.tar.gz": tar_path.read_bytes(),
    }

    def fetch(url, path=None, tries=3):
        for key, data in files.items():
            if url.endswith(key):
                if path is None:
                    return data
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                return path
        return None

    return fetch


def run(monkeypatch, tmp_path, out):
    from scripts.speech import prepare_realworld_english as script

    monkeypatch.setattr(script, "fetch", fake_site(tmp_path))
    argv = ["x", "--output", str(out), "--native-step", "10", "--native-max", "20"]
    argv += ["--l2-language", "spanish", "--l2-per-language", "2"]
    monkeypatch.setattr(sys, "argv", argv)
    script.main()


def test_builds_frozen_sets_from_both_sources(tmp_path, monkeypatch):
    out = tmp_path / "rw"
    run(monkeypatch, tmp_path, out)
    native = load_manifest(out / "accent_native.tsv")
    assert len(native) == 1 and native[0][1].startswith("please call stella")
    assert sf.info(native[0][0]).samplerate == 16000
    assert len(load_manifest(out / "accent_l2.tsv")) == 1  # spanish2 is missing
    fleurs = load_manifest(out / "fleurs.tsv")
    assert [t for _, t in fleurs] == ["the cat sat on the mat"]  # the digit sentence is left out
    report = json.loads((out / "selection.json").read_text())
    assert report["sets"]["fleurs"]["excluded"]["text_needs_digits_or_symbols"] == 1
    assert "english20" in report["accent_missing_ids"]
    from linguaforge.speech.corpus import load_metadata

    assert len(load_metadata(out / "metadata.jsonl")) == 3  # the evaluator's own checks
    meta = [json.loads(line) for line in (out / "metadata.jsonl").read_text().splitlines()]
    assert any(m.get("birth_place") == "Chicago, Illinois, USA" for m in meta)
    # A rerun with the same inputs keeps the frozen selection.
    run(monkeypatch, tmp_path, out)
