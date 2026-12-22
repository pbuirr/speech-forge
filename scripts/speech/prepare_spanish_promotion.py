"""Freeze the Spanish promotion sets: samples of MLS, VoxPopuli and FLEURS Spanish dev.

Like the English promotion set, these decide whether a new Spanish model
replaces the current one; the test splits stay report-only. Decoder settings
are chosen on the training run's own dev manifest, which is left out here with
--exclude-manifest so tuning and promotion never use the same clips.

Selection is deterministic and never looks at model output: within each
speaker, clips are ranked by a salted hash of the clip name and the first ones
are kept, so every speaker contributes about equally up to --max-clips per set.

    python scripts/speech/prepare_spanish_promotion.py \\
        --exclude-manifest data/training/asr_es_conformer/dev.tsv \\
        --exclude-manifest data/training/asr_es_conformer/test.tsv

Writes data/speech_promotion_es/{mls,voxpopuli,fleurs}.tsv, metadata.jsonl and
selection.json. Running it again must give the same clips; if it would not, it
stops instead of overwriting.
"""

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import soundfile as sf
from linguaforge.speech.corpus import load_metadata
from linguaforge.speech.dataset import load_manifest
from linguaforge.speech.overlap import content_fingerprint

SALT = "LinguaForge-promotion-es-2026:"
SETS = {
    "mls": ROOT / "data/mls_es/dev.tsv",
    "voxpopuli": ROOT / "data/voxpopuli_es/dev.tsv",
    "fleurs": ROOT / "data/fleurs_es/dev.tsv",
}


def shown(path):
    """A path for the record: as given when relative (data folders may be links)."""
    path = Path(path)
    if not path.is_absolute():
        return path.as_posix()
    if path.is_relative_to(ROOT):
        return path.relative_to(ROOT).as_posix()
    path = path.resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def metadata_for(manifest: Path) -> Path:
    """The metadata file next to a manifest: the test-only one when there is one."""
    for name in ("metadata_test.jsonl", "metadata.jsonl"):
        if (manifest.parent / name).is_file():
            return manifest.parent / name
    raise SystemExit(f"No metadata.jsonl next to {shown(manifest)}")


def rank(path) -> str:
    return hashlib.sha256((SALT + Path(path).stem).encode()).hexdigest()


def select(rows, speakers, max_clips):
    """An even per-speaker sample of at most max_clips rows, chosen by clip-name hash."""
    grouped = defaultdict(list)
    for path, text in rows:
        grouped[speakers[path]].append((path, text))
    per_speaker = max(1, math.ceil(max_clips / len(grouped)))
    chosen = []
    for speaker in sorted(grouped):
        chosen.extend(sorted(grouped[speaker], key=lambda r: rank(r[0]))[:per_speaker])
    return sorted(chosen, key=lambda r: rank(r[0]))[:max_clips]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--set",
        action="append",
        help="NAME=dev manifest (repeatable; default: MLS, VoxPopuli and FLEURS Spanish dev)",
    )
    p.add_argument("--output", type=Path, default=ROOT / "data/speech_promotion_es")
    p.add_argument("--max-clips", type=int, default=500, help="Clips per set at most")
    p.add_argument(
        "--exclude-manifest",
        type=Path,
        action="append",
        default=[],
        help="Clips used for training or choosing settings; left out of every set",
    )
    a = p.parse_args()
    if a.max_clips < 1:
        p.error("--max-clips must be positive")
    if not a.exclude_manifest:
        p.error("Give the training run's dev manifest with --exclude-manifest")
    sets = dict(SETS)
    if a.set:
        sets = {}
        for value in a.set:
            name, sep, path = value.partition("=")
            if not sep or not name or not path:
                p.error(f"Expected NAME=MANIFEST, got {value!r}")
            sets[name] = Path(path)
    excluded = set()
    sources = []
    for path in a.exclude_manifest:
        rows = load_manifest(path)
        excluded.update(str(Path(p_).resolve()) for p_, _ in rows)
        sources.append({"path": shown(path), "content_sha256": content_fingerprint(rows)})

    a.output.mkdir(parents=True, exist_ok=True)
    previous_path = a.output / "selection.json"
    previous = (
        json.loads(previous_path.read_text(encoding="utf-8")) if previous_path.exists() else None
    )
    summary, manifests, metadata = {}, {}, []
    for name, manifest in sets.items():
        shown_manifest = shown(manifest)
        meta_path = metadata_for(manifest)
        records = load_metadata(meta_path)
        rows = load_manifest(manifest)
        missing = [p_ for p_, _ in rows if str(Path(p_).resolve()) not in records]
        if missing:
            raise SystemExit(f"{len(missing)} clips of {shown(manifest)} have no metadata")
        kept = [(p_, t) for p_, t in rows if str(Path(p_).resolve()) not in excluded]
        if not kept:
            raise SystemExit(f"Every clip of {shown(manifest)} is excluded")
        speakers = {p_: records[str(Path(p_).resolve())]["speaker"] for p_, _ in kept}
        chosen = select(kept, speakers, a.max_clips)
        content = content_fingerprint(chosen)
        if previous and name in previous["sets"]:
            if previous["sets"][name]["content_sha256"] != content:
                raise SystemExit(
                    f"The {name} promotion set would change. It is frozen: check the inputs, "
                    "or move the folder away to start a new promotion set on purpose."
                )
        manifests[name] = "".join(
            f"{Path(os.path.relpath(Path(p_).resolve(), a.output.resolve())).as_posix()}\t{t}\n"
            for p_, t in chosen
        )
        for path, _ in chosen:
            record = dict(records[str(Path(path).resolve())])
            record["file"] = Path(
                os.path.relpath(Path(path).resolve(), a.output.resolve())
            ).as_posix()
            metadata.append(record)
        summary[name] = {
            "source": shown_manifest,
            "examples": len(chosen),
            "speakers": len({speakers[p_] for p_, _ in chosen}),
            "audio_hours": round(sum(sf.info(str(p_)).duration for p_, _ in chosen) / 3600, 3),
            "excluded_clips": len(rows) - len(kept),
            "content_sha256": content,
        }
    for name, text in manifests.items():
        (a.output / f"{name}.tsv").write_text(text, encoding="utf-8")
    (a.output / "metadata.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in metadata), encoding="utf-8"
    )
    selection = {
        "language": "es",
        "purpose": "Decides Spanish promotions; test splits stay report-only.",
        "salt": SALT,
        "max_clips": a.max_clips,
        "excluded_sources": sources,
        "sets": summary,
    }
    previous_path.write_text(json.dumps(selection, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(selection))


if __name__ == "__main__":
    main()
