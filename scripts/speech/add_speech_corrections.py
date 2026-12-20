"""Make a new training set: an existing one plus the transcripts corrected in the app.

Corrections only go into train. Dev and test are copied unchanged, so a model
trained on the new set is still scored on exactly the same recordings.
A correction whose audio or text matches a frozen evaluation set (test sets,
promotion set, dev) is dropped with a message.

    python scripts/speech/add_speech_corrections.py --data data/speech_scale/460h \\
        --metadata data/speech_scale/460h/metadata.jsonl --output data/speech_scale/460h_corrected
"""

import argparse, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from linguaforge.speech.corpus import lexical_normalization_loss, load_metadata, validate_partitions
from linguaforge.speech.tokenizer import CharTokenizer, normalize_text
from linguaforge.speech.dataset import load_manifest
from linguaforge.speech.overlap import (
    frozen_evaluation_manifests,
    normalise_sentence,
    pcm_fingerprint,
)


def shown(path):
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def evaluation_fingerprints(manifests):
    """Normalised transcripts and decoded-audio fingerprints of the given evaluation manifests."""
    texts, audio, missing = set(), set(), 0
    for manifest in manifests:
        for path, text in load_manifest(manifest):
            texts.add(normalise_sentence(text))
            if Path(path).is_file():
                audio.add(pcm_fingerprint(path))
            else:
                missing += 1
    return texts, audio, missing


def drop_evaluation_matches(corrections, texts, audio):
    """Remove corrections that repeat evaluation audio or text; return the dropped keys."""
    dropped = []
    for key, record in list(corrections.items()):
        reason = None
        if normalise_sentence(record["text"]) in texts:
            reason = "transcript matches an evaluation clip"
        else:
            fingerprint = record.get("pcm_sha256")
            if not fingerprint and Path(key).is_file():
                fingerprint = pcm_fingerprint(key)
            if fingerprint in audio:
                reason = "audio matches an evaluation clip"
        if reason:
            print(f"Dropped ({reason}): {corrections.pop(key)['text']}")
            dropped.append(key)
    return dropped


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", type=Path, required=True, help="Folder with train/dev/test.tsv")
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--corrections", type=Path, default=ROOT / "data/speech_corrections")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--evaluation-manifest",
        type=Path,
        action="append",
        help="Frozen evaluation manifest to keep corrections away from "
        "(default: the known test, promotion and dev sets under data/)",
    )
    a = p.parse_args()
    if a.output.resolve() == a.data.resolve():
        p.error("Write to a new folder; the existing training set is left unchanged")
    if (a.output / "train.tsv").exists():
        p.error(f"{a.output} already holds a training set")
    metadata = load_metadata(a.metadata)
    corrections = load_metadata(a.corrections / "metadata.jsonl")
    if not corrections:
        p.error("No saved corrections")
    if set(metadata) & set(corrections):
        p.error("A correction is already part of the training set")
    evaluation = a.evaluation_manifest or frozen_evaluation_manifests(ROOT)
    texts, audio, missing = evaluation_fingerprints(evaluation)
    if missing:
        print(
            f"Note: {missing} evaluation clips are not on this machine; only their text is checked"
        )
    overlapping = drop_evaluation_matches(corrections, texts, audio)
    parts = {k: load_manifest(a.data / f"{k}.tsv") for k in ("train", "dev", "test")}
    # Use the same text rules as the LibriSpeech data. Text that would lose letters
    # or digits (for example "3" instead of "three") is skipped, not silently changed.
    tok = CharTokenizer()
    skipped = [
        key
        for key, record in corrections.items()
        if lexical_normalization_loss(record["text"], tok)
    ]
    for key in skipped:
        print(f"Skipped (write numbers and symbols as words): {corrections.pop(key)['text']}")
    for record in corrections.values():
        record["raw_text"], record["text"] = (
            record["text"],
            normalize_text(record["text"], tok.normalization),
        )
    if not corrections:
        p.error("No usable corrections")
    added = [(key, record["text"]) for key, record in corrections.items()]
    parts["train"] = parts["train"] + added
    metadata.update(corrections)
    # Rejects corrections whose speaker or prompt also appears in dev or test.
    validate_partitions(parts, metadata)

    a.output.mkdir(parents=True, exist_ok=True)
    for name, rows in parts.items():
        (a.output / f"{name}.tsv").write_text(
            "".join(f"{path}\t{text}\n" for path, text in rows), encoding="utf-8"
        )
    used = [str(Path(path).resolve()) for rows in parts.values() for path, _ in rows]
    with (a.output / "metadata.jsonl").open("w", encoding="utf-8") as target:
        for key in used:
            target.write(json.dumps({**metadata[key], "file": key}, ensure_ascii=False) + "\n")
    summary = {
        "source": str(a.data.resolve()),
        "counts": {k: len(v) for k, v in parts.items()},
        "corrections_added": len(added),
        "corrections_skipped": len(skipped),
        "corrections_dropped_evaluation_overlap": len(overlapping),
        "evaluation_manifests_checked": [shown(m) for m in evaluation],
        "corrections_sha256": hashlib.sha256(
            (a.corrections / "metadata.jsonl").read_bytes()
        ).hexdigest(),
        "policy": "Corrections are added to train only; dev and test are unchanged.",
    }
    (a.output / "selection.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
