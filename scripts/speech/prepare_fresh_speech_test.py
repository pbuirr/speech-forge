"""Freeze a new speaker-balanced sample of LibriSpeech test-clean before evaluating candidates.

Paths in the manifest and metadata are relative to the output folder, so the
files are the same on every machine. A manifest written earlier with absolute
paths is accepted and rewritten, as long as it holds the same clips.
"""

import argparse
from collections import defaultdict, Counter
import hashlib, json, os
from pathlib import Path
import sys
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from linguaforge.speech.dataset import load_librispeech, load_manifest
from linguaforge.speech.tokenizer import CharTokenizer, normalize_text
from linguaforge.speech.corpus import lexical_normalization_loss
from linguaforge.speech.overlap import content_fingerprint


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--librispeech", type=Path, default=ROOT / "data/speech_scale/LibriSpeech")
    p.add_argument("--output", type=Path, default=ROOT / "data/speech_scale/fresh_test")
    p.add_argument(
        "--tokenizer", type=Path, default=ROOT / "data/models/asr_en_diversity.tokenizer.json"
    )
    a = p.parse_args()
    output = a.output
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = CharTokenizer.load(a.tokenizer)
    grouped = defaultdict(list)
    excluded = Counter()
    for path, text in load_librispeech(a.librispeech, "test-clean"):
        if lexical_normalization_loss(text, tokenizer):
            excluded["lexical_loss"] += 1
            continue
        if not 1 <= sf.info(path).duration <= 18:
            excluded["duration"] += 1
            continue
        grouped[Path(path).stem.split("-")[0]].append(
            (path, normalize_text(text, tokenizer.normalization))
        )
    selected = []
    metadata = []
    relative = lambda path: Path(os.path.relpath(Path(path).resolve(), output.resolve())).as_posix()
    for speaker, rows in sorted(grouped.items()):
        rows.sort(
            key=lambda r: hashlib.sha256(
                ("LinguaForge-fresh-142:" + Path(r[0]).stem).encode()
            ).hexdigest()
        )
        selected.extend(rows[:4])
        for path, text in rows[:4]:
            metadata.append(
                {
                    "file": relative(path),
                    "text": text,
                    "speaker": "librispeech:" + speaker,
                    "language": "en",
                    "corpus": "LibriSpeech-test-clean-fresh",
                    "license": "CC BY 4.0",
                    "source": "https://openslr.org/12/",
                    "prompt_id": "librispeech:" + Path(path).stem,
                }
            )
    manifest = "".join(f"{relative(p)}\t{t}\n" for p, t in selected)
    destination = output / "test.tsv"
    previous_sha = None
    if destination.exists():
        # Compare clips, not bytes: older manifests stored absolute paths.
        resolved = [(str(Path(p).resolve()), t) for p, t in selected]
        if [(str(Path(p).resolve()), t) for p, t in load_manifest(destination)] != resolved:
            raise ValueError("Frozen test selection changed")
        previous_sha = hashlib.sha256(destination.read_bytes()).hexdigest()
    destination.write_text(manifest, encoding="utf-8")
    (output / "metadata.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in metadata), encoding="utf-8"
    )
    report = {
        "examples": len(selected),
        "speakers": len(grouped),
        "audio_hours": sum(sf.info(p).duration for p, _ in selected) / 3600,
        "selection": "Four deterministic hash-ranked clips per speaker; duration/lexical eligibility only, no candidate results.",
        "excluded": dict(excluded),
        "manifest_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "content_sha256": content_fingerprint(selected),
    }
    if previous_sha and previous_sha != report["manifest_sha256"]:
        report["previous_manifest_sha256"] = previous_sha
    (output / "selection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
