"""Install an evaluated CTC checkpoint and tokenizer (plus the LM transcripts for LM decoding modes) for the web app."""

import argparse, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch

LANGUAGE_NAMES = {"en": "English", "es": "Spanish"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--development-report", type=Path, required=True)
    p.add_argument("--test-report", type=Path, required=True)
    p.add_argument(
        "--mode",
        required=True,
        help="greedy, beam, lm01, lm02, word_w<weight>_b<bonus> or word_w<weight>_b<bonus>_la_o<penalty>, "
        "with _books when the word model came from --word-lm",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--bias-boost",
        type=float,
        help="Names-list bonus per character for the app (data/speech_names.txt and "
        "corrected words). A list is the user's own, so this is set from the names test "
        "(score_named_words.py --write-bias-lists) rather than from dev WER; "
        "default: the decoding mode's own value",
    )
    a = p.parse_args()
    if a.bias_boost is not None and not 0 <= a.bias_boost <= 10:
        p.error("--bias-boost must be within 0..10")
    if a.mode not in ("greedy", "beam", "lm01", "lm02") and not a.mode.startswith("word_"):
        p.error(f"Unknown decoding mode {a.mode!r}")
    path = a.directory / "best.pt"
    checksum = digest(path)
    reports = {
        n: json.loads(f.read_text(encoding="utf-8"))
        for n, f in [("development", a.development_report), ("test", a.test_report)]
    }
    for report in reports.values():
        if report["checkpoint_sha256"] != checksum or a.mode not in report["metrics"]:
            raise ValueError("Evaluation does not match checkpoint or decoder")
        if report["training_manifest_sha256"] != digest(a.directory / "train.tsv"):
            raise ValueError("Evaluation training data changed")
    chosen = min(
        reports["development"]["metrics"],
        key=lambda mode: reports["development"]["metrics"][mode]["wer"],
    )
    if a.mode != chosen:
        raise ValueError("Decoder must be selected by development WER")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = dict(checkpoint["config"])
    tokenizer = a.directory / "tokenizer.json"
    config.pop("asr_decoder", None)
    if config.get("tokenizer_sha256") != digest(tokenizer):
        raise ValueError("Tokenizer fingerprint differs")
    if a.mode != "greedy":
        metrics = reports["development"]["metrics"][a.mode]
        lm_manifest = Path(
            reports["development"].get("lm_training_manifest_path", a.directory / "train.tsv")
        )
        expected_lm = reports["development"].get(
            "lm_training_manifest_sha256", digest(a.directory / "train.tsv")
        )
        if (
            digest(lm_manifest) != expected_lm
            or reports["test"].get("lm_training_manifest_sha256", expected_lm) != expected_lm
        ):
            raise ValueError("Decoder evaluation LM data differs")
        lm_order = reports["development"].get("lm_order", 3)
        if lm_order not in (3, 4, 5) or reports["test"].get("lm_order", 3) != lm_order:
            raise ValueError("Decoder evaluation context order differs")
        config["asr_decoder"] = {
            "beam_width": metrics.get("beam_width", 10),
            "prune_margin": metrics.get("prune_margin"),
            # Applied to the user's own names list and corrected words in the app.
            "bias_boost": (
                a.bias_boost if a.bias_boost is not None else metrics.get("bias_boost", 0.0)
            ),
            "lm_weight": metrics["lm_weight"],
            "token_reward": metrics["token_reward"],
            # Copied beside the model (below) so the installed files work on any machine.
            "training_manifest_path": a.output.with_suffix(".lm.tsv").name,
            "training_manifest_sha256": expected_lm,
            "lm_order": lm_order,
        }
        if a.mode.split("_bias")[0].startswith("word_"):
            word_order = reports["development"].get("word_lm_order")
            if word_order not in (3, 4, 5) or reports["test"].get("word_lm_order") != word_order:
                raise ValueError("Decoder evaluation word context order differs")
            # The word n-grams come from the same transcripts as the character LM.
            word_lm_sha = reports["development"].get("word_lm_sha256")
            if reports["test"].get("word_lm_sha256") != word_lm_sha:
                raise ValueError("Decoder evaluation word models differ")
            if word_lm_sha:
                word_lm_source = Path(reports["development"]["word_lm_path"])
                if digest(word_lm_source) != word_lm_sha:
                    raise ValueError("Word model file changed since evaluation")
                # Copied beside the model (below), like the transcripts.
                config["asr_decoder"].update(
                    word_lm_file=a.output.with_suffix(".wordlm.npz").name,
                    word_lm_sha256=word_lm_sha,
                )
            config["asr_decoder"].update(
                word_weight=metrics["word_weight"],
                word_bonus=metrics["word_bonus"],
                word_lm_order=word_order,
                word_lookahead=metrics.get("word_lookahead", False),
                word_oov_penalty=metrics.get("word_oov_penalty", 0.0),
            )
    config["evaluation_summary"] = {
        n: {k: r["metrics"][a.mode][k] for k in ["wer", "cer"]} for n, r in reports.items()
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": checkpoint["model"], "config": config, "source_checkpoint_sha256": checksum},
        a.output,
    )
    a.output.with_suffix(".tokenizer.json").write_bytes(tokenizer.read_bytes())
    if "asr_decoder" in config:
        a.output.with_suffix(".lm.tsv").write_bytes(lm_manifest.read_bytes())
        if config["asr_decoder"].get("word_lm_file"):
            a.output.with_suffix(".wordlm.npz").write_bytes(word_lm_source.read_bytes())
    metadata = {
        "checkpoint_sha256": digest(a.output),
        "source_checkpoint_sha256": checksum,
        "mode": a.mode,
        "lm_order": config.get("asr_decoder", {}).get("lm_order", 3),
        "language": config.get("asr_language") or "en",
        "evaluation": config["evaluation_summary"],
        "limits": f"Experimental {LANGUAGE_NAMES.get(config.get('asr_language') or 'en', 'read')} "
        "read speech. Aggregate error rates do not certify any transcript. No grammar correction.",
    }
    a.output.with_suffix(".evaluation.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata))


if __name__ == "__main__":
    main()
