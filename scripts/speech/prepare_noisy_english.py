"""Build a fixed noisy English test set from the promotion clips.

Each promotion clip (LibriSpeech dev-clean and dev-other, never trained on) is
copied once under one of four conditions, assigned in turn:

- noise:        a recorded background noise at 0-15 dB speech-to-noise
- reverb:       a recorded room impulse response
- phone:        8 kHz, 300-3400 Hz, 8-bit mu-law telephone audio
- reverb+noise: both of the first two

Noise and rooms come from the *real* recordings in OpenSLR 28
(real_rirs_isotropic_noises), a part training never uses: training draws from
simulated rooms and point-source noises only. Multichannel recordings use
their first channel. Every random draw is fixed by --seed and the clip's
position, and the set is frozen like the others: a rebuild that would produce
different audio stops. Writes clean.tsv, other.tsv, metadata.jsonl and
selection.json; audio goes under <output>/audio/ (not tracked in git).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from linguaforge.speech.audio import normalize_amplitude, preprocess, resample  # noqa: E402
from linguaforge.speech.overlap import manifest_content_fingerprint  # noqa: E402
from linguaforge.speech.wave_augment import apply_reverb, mix_at_snr, phone_band  # noqa: E402

RATE = 16_000
CONDITIONS = ("noise", "reverb", "phone", "reverb+noise")


def held_out_sources(root: Path) -> tuple[list[Path], list[Path]]:
    """Real noises and real impulse responses from OpenSLR 28, sorted by name."""
    files = sorted((root / "real_rirs_isotropic_noises").glob("*.wav"))
    noises = [f for f in files if "noise" in f.name.lower()]
    rirs = [f for f in files if "noise" not in f.name.lower()]
    if not noises or not rirs:
        raise SystemExit("Expected real noises and impulse responses in " + str(root))
    return noises, rirs


def first_channel(path: Path) -> np.ndarray:
    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    return resample(audio[:, 0], rate, RATE)


def degrade(speech, condition, rng, noises, rirs):
    """Apply one condition; returns the audio and what was used."""
    used = {"condition": condition}
    out = speech
    if "reverb" in condition:
        rir = rirs[rng.integers(len(rirs))]
        out = apply_reverb(out, first_channel(rir))
        used["rir"] = rir.name
    if "noise" in condition:
        noise_file = noises[rng.integers(len(noises))]
        noise = first_channel(noise_file)
        if len(noise) > len(out):
            start = int(rng.integers(len(noise) - len(out) + 1))
            noise = noise[start : start + len(out)]
        snr = round(float(rng.uniform(0, 15)), 2)
        out = mix_at_snr(out, noise, snr)
        used.update(noise=noise_file.name, snr_db=snr)
    if condition == "phone":
        out = phone_band(out)
    return normalize_amplitude(out), used


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--promotion", type=Path, default=ROOT / "data/speech_promotion")
    p.add_argument("--augment-root", type=Path, default=ROOT / "data/augment/RIRS_NOISES")
    p.add_argument("--output", type=Path, default=ROOT / "data/speech_noisy")
    p.add_argument("--seed", type=int, default=2027)
    a = p.parse_args()

    noises, rirs = held_out_sources(a.augment_root)
    metadata = {}
    for line in (a.promotion / "metadata.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        metadata[record["file"]] = record
    (a.output / "audio").mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    records, counts, index, manifests = [], {c: 0 for c in CONDITIONS}, 0, {}
    for name in ("clean", "other"):
        lines = manifests.setdefault(name, [])
        for row in (a.promotion / f"{name}.tsv").read_text(encoding="utf-8").splitlines():
            source, text = row.split("\t", 1)
            condition = CONDITIONS[index % len(CONDITIONS)]
            rng = np.random.default_rng([a.seed, index])
            speech, _ = preprocess(a.promotion / source, target_sr=RATE)
            noisy, used = degrade(np.asarray(speech, np.float32), condition, rng, noises, rirs)
            relative = f"audio/{name}/{index:04d}_{Path(source).stem}.wav"
            (a.output / relative).parent.mkdir(parents=True, exist_ok=True)
            sf.write(a.output / relative, noisy, RATE, subtype="PCM_16")
            digest.update((a.output / relative).read_bytes())
            original = metadata[source]
            records.append(
                {
                    **original,
                    "file": relative,
                    "corpus": original["corpus"] + "-noisy",
                    "prompt_id": original["prompt_id"] + ":noisy",
                    **used,
                }
            )
            lines.append(f"{relative}\t{text}")
            counts[condition] += 1
            index += 1
    selection = {
        "seed": a.seed,
        "clips": index,
        "conditions": counts,
        "noise_files": len(noises),
        "rir_files": len(rirs),
        "audio_sha256": digest.hexdigest(),
    }
    previous = a.output / "selection.json"
    if previous.exists():
        old = json.loads(previous.read_text())
        if old.get("audio_sha256") != selection["audio_sha256"]:
            raise SystemExit("Noisy test set changed from its frozen selection; not overwriting")
    for name, lines in manifests.items():
        (a.output / f"{name}.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Same shape as the promotion selection, so the gate can require these sets too.
    selection["sets"] = {
        name: {
            "examples": len(lines),
            "content_sha256": manifest_content_fingerprint(a.output / f"{name}.tsv"),
        }
        for name, lines in manifests.items()
    }
    (a.output / "metadata.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )
    previous.write_text(json.dumps(selection, indent=1) + "\n")
    print(json.dumps(selection))


if __name__ == "__main__":
    main()
