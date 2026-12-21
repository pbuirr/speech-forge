"""Build a fixed real-world English test set: Speech Accent Archive + FLEURS English.

Two sources the model never trains on, recorded on ordinary microphones:

* Speech Accent Archive (George Mason University, CC BY-NC-SA 4.0). Every
  speaker reads the same paragraph. Native English speakers are taken by a fixed
  rule (every --native-step-th id, english1 to english{--native-max}); non-native
  speakers are the first --l2-per-language ids of each --l2-language.
* FLEURS English (Google, CC BY 4.0), one split (default test). Sentences whose
  transcript needs digits or symbols the model can't spell are left out.

Audio is converted to 16 kHz mono WAV under <output>/audio/ (not tracked in git,
the archive's licence is non-commercial). Writes accent_native.tsv,
accent_l2.tsv, fleurs.tsv, metadata.jsonl and selection.json. Like the
promotion set, the selection is frozen: a rerun that would pick different clips
stops. These sets are for reporting only; no model or decoder setting is chosen
on them.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import re
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import soundfile as sf  # noqa: E402

from linguaforge.speech.audio import preprocess  # noqa: E402
from linguaforge.speech.corpus import lexical_normalization_loss  # noqa: E402
from linguaforge.speech.overlap import content_fingerprint  # noqa: E402
from linguaforge.speech.tokenizer import CharTokenizer, normalize_text  # noqa: E402

ACCENT = "https://accent.gmu.edu"
FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/en_us"
PARAGRAPH = (
    "Please call Stella. Ask her to bring these things with her from the store: Six spoons "
    "of fresh snow peas, five thick slabs of blue cheese, and maybe a snack for her brother "
    "Bob. We also need a small plastic snake and a big toy frog for the kids. She can scoop "
    "these things into three red bags, and we will go meet her Wednesday at the train station."
)
L2_LANGUAGES = (
    "spanish mandarin arabic french german hindi korean russian portuguese japanese "
    "vietnamese turkish"
).split()
FIELDS = {
    "birth place": "birth_place",
    "native language": "native_language",
    "age, sex": "age_sex",
    "age of english onset": "english_onset",
    "english residence": "english_residence",
}


def fetch(url, path=None, tries=3):
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                data = response.read()
            if path is None:
                return data
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(path)
            return path
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            if attempt == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == tries - 1:
                raise
        time.sleep(2 * (attempt + 1))
    return None


def speaker_details(page: str) -> dict:
    text = re.sub(r"<[^>]+>", "\n", page)
    text = html.unescape(text)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    found = {}
    for i, line in enumerate(lines):
        label = line.rstrip(":").lower()
        for name, key in FIELDS.items():
            if label == name and i + 1 < len(lines):
                found[key] = lines[i + 1]
            elif line.lower().startswith(name + ":"):
                found[key] = line.split(":", 1)[1].strip()
    return found


def accent_speaker(sid, raw, audio_dir):
    mp3 = raw / "accent" / f"{sid}.mp3"
    if not mp3.exists() and fetch(f"{ACCENT}/audio/{sid}.mp3", mp3) is None:
        return None
    page_path = raw / "accent" / f"{sid}.html"
    if not page_path.exists():
        page = fetch(f"{ACCENT}/samples/{sid}/")
        page_path.write_bytes(page or b"")
    details = speaker_details(page_path.read_text(encoding="utf-8", errors="replace"))
    wav = audio_dir / "accent" / f"{sid}.wav"
    if not wav.exists():
        waveform, _ = preprocess(mp3)  # mono, 16 kHz, peak-normalised
        wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(wav), waveform, 16000, subtype="PCM_16")
    return wav, details


def accent_sets(a, raw, audio_dir, tokenizer):
    text = normalize_text(PARAGRAPH, tokenizer.normalization)
    native_ids = [f"english{n}" for n in range(a.native_step, a.native_max + 1, a.native_step)]
    l2_ids = [f"{lang}{n}" for lang in a.l2_language for n in range(1, a.l2_per_language + 1)]
    sets, missing = {"accent_native": [], "accent_l2": []}, []
    for name, ids in (("accent_native", native_ids), ("accent_l2", l2_ids)):
        for sid in ids:
            got = accent_speaker(sid, raw, audio_dir)
            if got is None:
                missing.append(sid)
                continue
            wav, details = got
            sets[name].append(
                (
                    wav,
                    text,
                    {
                        "speaker": "accent:" + sid,
                        "corpus": "SpeechAccentArchive",
                        "source": f"{ACCENT}/samples/{sid}/",
                        "prompt_id": "accent:please-call-stella",
                        **details,
                    },
                )
            )
            print(name, sid, details.get("birth_place", "?"), flush=True)
    return sets, missing


def fleurs_set(a, raw, audio_dir, tokenizer):
    tsv = raw / "fleurs" / f"{a.fleurs_split}.tsv"
    tar = raw / "fleurs" / f"{a.fleurs_split}.tar.gz"
    for path, url in (
        (tsv, f"{FLEURS}/{a.fleurs_split}.tsv"),
        (tar, f"{FLEURS}/audio/{a.fleurs_split}.tar.gz"),
    ):
        if not path.exists() and fetch(url, path) is None:
            raise SystemExit(f"FLEURS file not found: {url}")
    out = audio_dir / "fleurs"
    marker = out / ".extracted"
    if not marker.exists():
        out.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar) as archive:
            for member in archive.getmembers():
                if member.isfile() and member.name.endswith(".wav"):
                    member.name = Path(member.name).name  # flat folder, no path tricks
                    archive.extract(member, out, filter="data")
        marker.write_text("ok\n")
    rows, dropped = [], {"text_needs_digits_or_symbols": 0, "missing_audio": 0}
    with open(tsv, encoding="utf-8", newline="") as f:
        for fields in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            # id, file name, raw transcription, normalised transcription, ..., gender
            sentence_id, name, raw_text = fields[0], fields[1], fields[2]
            if lexical_normalization_loss(raw_text, tokenizer):
                dropped["text_needs_digits_or_symbols"] += 1
                continue
            wav = out / name
            if not wav.exists():
                dropped["missing_audio"] += 1
                continue
            gender = fields[-1] if len(fields) > 6 else ""
            rows.append(
                (
                    wav,
                    normalize_text(raw_text, tokenizer.normalization),
                    {
                        "speaker": "fleurs:" + name,  # FLEURS gives no speaker ids
                        "corpus": "FLEURS-en_us-" + a.fleurs_split,
                        "source": "https://huggingface.co/datasets/google/fleurs",
                        "prompt_id": "fleurs:" + sentence_id,
                        "gender": gender,
                    },
                )
            )
    return rows, dropped


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--output", type=Path, default=ROOT / "data/speech_realworld")
    p.add_argument("--tokenizer", type=Path, help="Tokenizer whose text rules to apply")
    p.add_argument("--native-step", type=int, default=10)
    p.add_argument("--native-max", type=int, default=650)
    p.add_argument("--l2-language", nargs="+", default=list(L2_LANGUAGES))
    p.add_argument("--l2-per-language", type=int, default=5)
    p.add_argument("--fleurs-split", choices=("dev", "test"), default="test")
    a = p.parse_args()
    tokenizer = CharTokenizer.load(a.tokenizer) if a.tokenizer else CharTokenizer()
    raw, audio_dir = a.output / "raw", a.output / "audio"
    accent, missing = accent_sets(a, raw, audio_dir, tokenizer)
    fleurs, fleurs_dropped = fleurs_set(a, raw, audio_dir, tokenizer)
    sets = {**accent, "fleurs": fleurs}

    previous_path = a.output / "selection.json"
    previous = json.loads(previous_path.read_text()) if previous_path.exists() else None
    summary, metadata = {}, []
    for name, rows in sets.items():
        if not rows:
            raise SystemExit(f"No clips for {name}")
        pairs = [(wav, text) for wav, text, _ in rows]
        content = content_fingerprint(pairs)
        if previous and previous["sets"][name]["content_sha256"] != content:
            raise SystemExit(
                f"The {name} set would change; it is frozen. Move the folder away to rebuild."
            )
        lines = []
        for wav, text, info in rows:
            rel = Path(os.path.relpath(wav.resolve(), a.output.resolve())).as_posix()
            lines.append(f"{rel}\t{text}\n")
            metadata.append(
                {
                    "file": rel,
                    "text": text,
                    "language": "en",
                    **info,
                    "license": "CC BY 4.0" if name == "fleurs" else "CC BY-NC-SA 4.0",
                }
            )
        (a.output / f"{name}.tsv").write_text("".join(lines), encoding="utf-8")
        summary[name] = {
            "examples": len(rows),
            "audio_hours": sum(sf.info(str(wav)).duration for wav, _, _ in rows) / 3600,
            "content_sha256": content,
        }
    summary["fleurs"]["excluded"] = fleurs_dropped
    (a.output / "metadata.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in metadata), encoding="utf-8"
    )
    report = {
        "purpose": "Reporting only: no training, tuning or promotion decisions on these sets.",
        "sets": summary,
        "accent_selection": (
            f"native: english{a.native_step}..english{a.native_max} every {a.native_step}; "
            f"non-native: ids 1-{a.l2_per_language} of {', '.join(a.l2_language)}"
        ),
        "accent_missing_ids": missing,
        "sources": {
            "accent": ACCENT + " (Weinberger, Speech Accent Archive, George Mason University)",
            "fleurs": "https://huggingface.co/datasets/google/fleurs (en_us)",
        },
    }
    previous_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: (v["examples"], round(v["audio_hours"], 2)) for k, v in summary.items()}))


if __name__ == "__main__":
    main()
