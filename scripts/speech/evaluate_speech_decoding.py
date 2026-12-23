"""Compare greedy, beam and LM-fused CTC decoding on cached model outputs."""

from __future__ import annotations
import argparse, hashlib, json, re, sys, time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
import soundfile as sf
import numpy as np
from linguaforge.speech.audio import preprocess
from linguaforge.speech.features import log_mel_spectrogram
from linguaforge.speech.dataset import load_manifest, build_dataloader
from linguaforge.speech.tokenizer import CharTokenizer, normalize_text
from linguaforge.speech.models import build_model
from linguaforge.speech.train import load_checkpoint
from linguaforge.speech.bias import BiasList
from linguaforge.speech.decode import greedy_decode, beam_decode
from linguaforge.speech.evaluate import char_error_rate, word_error_rate, edit_counts, levenshtein
from linguaforge.core.compact_lm import CompactNgramLM
from linguaforge.core.lm import NgramLM
from scripts.speech.prepare_real_speech import speaker
from linguaforge.speech.corpus import load_metadata, record_for, metadata_digest
from linguaforge.speech.overlap import content_fingerprint, text_overlap


def check_text_overlap(rows, lm_training, allow=False, min_words=4):
    """Compare evaluation transcripts with the LM training text; stop on exact matches.

    The character and word LMs are both built from ``lm_training``, so an
    evaluation sentence that also appears there gives the decoder the answer.
    """
    overlap = text_overlap([t for _, t in rows], (t for _, t in lm_training), min_words=min_words)
    if overlap["exact_matches"] and not allow:
        raise SystemExit(
            f"{overlap['exact_matches']} evaluation sentences also appear in the LM training text, "
            f"for example {overlap['examples'][0]!r}. Remove them from the LM text or pass "
            "--allow-text-overlap to score anyway (the count is kept in the report)."
        )
    return overlap


def same_identity(record: dict) -> dict:
    """A metadata record without its file locator, for comparing two listings of one clip."""
    return {key: value for key, value in record.items() if key != "file"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--manifest", type=Path)
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="score only the first N rows (default: the whole manifest)",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--max-seconds",
        type=float,
        default=30,
        help="Longest clip to score; clips are decoded one at a time, so long "
        "read passages only cost time",
    )
    p.add_argument(
        "--noise-snr",
        type=float,
        help="Evaluation-only synthetic white noise SNR in dB; not real recording diversity",
    )
    p.add_argument(
        "--metadata",
        type=Path,
        action="append",
        help="Explicit corpus identities for external audio or LM data; repeat for multiple corpora",
    )
    p.add_argument(
        "--lm-training-manifest",
        type=Path,
        help="Training-only transcript ablation; acoustic weights unchanged",
    )
    p.add_argument(
        "--lm-order",
        type=int,
        choices=(3, 4, 5),
        default=3,
        help="Character backoff order; select on development only",
    )
    p.add_argument(
        "--mode",
        choices=["compare", "greedy", "beam", "lm01", "lm02", "greedy_lm02", "word"],
        default="compare",
        help="word: lm02 plus one variant per --word-weights x --word-bonuses pair",
    )
    p.add_argument(
        "--word-weights",
        type=float,
        nargs="+",
        default=[0.3, 0.5, 0.8],
        help="Word n-gram weights to try in --mode word; choose on development only",
    )
    p.add_argument("--word-bonuses", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    p.add_argument("--word-order", type=int, choices=(3, 4, 5), default=3)
    p.add_argument(
        "--word-lm",
        type=Path,
        help="Compact word trigram model (build_word_lm.py) instead of one from the transcripts",
    )
    p.add_argument(
        "--word-oov-penalties",
        type=float,
        nargs="+",
        help="Also try lookahead word scoring (modes word_w*_b*_la_o*) with these "
        "penalties for words no known word starts with",
    )
    p.add_argument("--beam-width", type=int, default=10)
    p.add_argument(
        "--prune-margin",
        type=float,
        help="Skip characters this far (log) below a frame's best; keeps wide beams fast",
    )
    p.add_argument(
        "--nbest",
        type=int,
        default=0,
        help="Keep this many final hypotheses per clip and report the oracle WER: "
        "the best any of them reaches. Shows whether errors are ranking or acoustic.",
    )
    p.add_argument(
        "--bias-list",
        type=Path,
        help="Words to favour (one a line), the same for every clip",
    )
    p.add_argument(
        "--bias-lists",
        type=Path,
        help="JSON {audio file name: [words]}: a separate list per clip, e.g. its "
        "names among decoys (score_named_words.py --write-bias-lists)",
    )
    p.add_argument(
        "--bias-boosts",
        type=float,
        nargs="+",
        default=[],
        help="Also run each beam mode with these per-character bias bonuses (modes *_bias<b>)",
    )
    p.add_argument(
        "--allow-text-overlap",
        action="store_true",
        help="Score even if evaluation sentences appear in the LM training text",
    )
    p.add_argument(
        "--overlap-min-words",
        type=int,
        default=4,
        help="Exact matches shorter than this are only counted, not treated as overlap",
    )
    a = p.parse_args()
    if not 1 <= a.max_seconds <= 600:
        p.error("--max-seconds must be within 1..600")
    if not 1 <= a.beam_width <= 512:
        p.error("--beam-width must be within 1..512")
    if a.nbest < 0 or a.nbest > a.beam_width:
        p.error("--nbest must be within 0..--beam-width")
    if a.bias_boosts and not (a.bias_list or a.bias_lists):
        p.error("--bias-boosts needs --bias-list or --bias-lists")
    if a.bias_list and a.bias_lists:
        p.error("Use --bias-list or --bias-lists, not both")
    if any(not 0 < b <= 10 for b in a.bias_boosts):
        p.error("--bias-boosts must be within (0, 10]")
    if a.limit is not None and a.limit < 1:
        p.error("--limit must be positive")
    if a.noise_snr is not None and not -5 <= a.noise_snr <= 40:
        p.error("Noise SNR must be within -5..40 dB")
    torch.set_num_threads(4)
    tok = CharTokenizer.load(a.directory / "tokenizer.json")
    path = a.directory / "best.pt"
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model = build_model(tok.vocab_size, cfg)
    load_checkpoint(path, model)
    model.eval()
    metadata = None
    if cfg.get("dataset_metadata_path"):
        if metadata_digest(cfg["dataset_metadata_path"]) != cfg["dataset_metadata_sha256"]:
            raise ValueError("Corpus metadata fingerprint changed")
        metadata = load_metadata(cfg["dataset_metadata_path"])
    metadata_sources = []
    for metadata_path in a.metadata or []:
        external = load_metadata(metadata_path)
        # "file" only says where the record was written from; the same clip
        # listed from another folder is the same identity.
        if metadata and any(
            k in metadata and same_identity(metadata[k]) != same_identity(v)
            for k, v in external.items()
        ):
            raise ValueError("Conflicting corpus metadata")
        metadata = {**(metadata or {}), **external}
        metadata_sources.append(
            {"path": str(metadata_path.resolve()), "sha256": metadata_digest(metadata_path)}
        )
    training = load_manifest(a.directory / "train.tsv")
    lm = NgramLM(min_count=1, order=a.lm_order)
    lm_manifest = a.lm_training_manifest or a.directory / "train.tsv"
    lm_training = load_manifest(lm_manifest)
    lm_started = time.perf_counter()
    lm.train([list(normalize_text(text, tok.normalization)) for _, text in lm_training])
    lm.finalize()
    lm_build_elapsed = time.perf_counter() - lm_started
    word_lm = None
    if a.mode == "word":
        # Word n-grams from the same training-only transcripts as the character LM.
        if a.word_lm:
            word_lm = CompactNgramLM.load(a.word_lm)
            if word_lm.info.get("normalization", tok.normalization) != tok.normalization:
                raise ValueError("Word model text normalisation differs from the tokenizer's")
        else:
            word_lm = NgramLM(min_count=1, order=a.word_order)
            word_lm.train(
                [normalize_text(text, tok.normalization).split() for _, text in lm_training]
            )
            word_lm.finalize()
    manifest = a.manifest or a.directory / (a.split + ".tsv")
    rows = load_manifest(manifest)[: a.limit]
    if not rows:
        raise ValueError("No evaluation recordings")
    overlap = check_text_overlap(rows, lm_training, a.allow_text_overlap, a.overlap_min_words)
    if a.bias_list:
        shared = BiasList.load(a.bias_list, tok.normalization)
        biases = [shared] * len(rows)
    elif a.bias_lists:
        lists = json.loads(a.bias_lists.read_text(encoding="utf-8"))
        biases = [
            BiasList.from_lines(lists.get(Path(path).name, []), tok.normalization)
            for path, _ in rows
        ]
    else:
        biases = [None] * len(rows)
    if metadata and any(
        str(Path(p).resolve()) in metadata and record_for(p, metadata)["text"] != t for p, t in rows
    ):
        raise ValueError("Evaluation transcript differs from corpus metadata")
    train_paths = {str(Path(path).resolve()) for path, text in training + lm_training}
    if any(str(Path(path).resolve()) in train_paths for path, text in rows):
        raise ValueError("Evaluation audio overlaps training")
    # This evaluator targets LibriSpeech manifests: IDs encode speaker identity.
    identity = lambda path: (
        record_for(path, metadata)["speaker"] if metadata else "librispeech:" + speaker(path)
    )

    # External LibriSpeech challenges need not appear in training metadata.
    def eval_identity(path):
        if metadata and str(Path(path).resolve()) in metadata:
            return identity(path)
        if not re.fullmatch(r"\d+-\d+-\d+", Path(path).stem):
            raise ValueError("External corpus requires explicit speaker metadata")
        return "librispeech:" + speaker(path)

    train_speakers = {identity(path) for path, _ in training + lm_training}
    if train_speakers & {eval_identity(path) for path, _ in rows}:
        raise ValueError("Evaluation speakers overlap training")
    loader = build_dataloader(
        rows,
        tok,
        batch_size=1,
        shuffle=False,
        max_frames=int(a.max_seconds * 100),
        cache_dir=a.directory / "decoding_features" / a.split,
    )
    cached = []
    refs = []
    acoustic_started = time.perf_counter()
    with torch.inference_mode():
        for index, batch in enumerate(loader):
            if a.noise_snr is not None:
                wave, _ = preprocess(rows[index][0], target_sr=16000)
                noise = (
                    np.random.default_rng(127 + index)
                    .standard_normal(wave.shape)
                    .astype(np.float32)
                )
                rms = float(np.sqrt(np.mean(wave**2)))
                noise *= rms / (10 ** (a.noise_snr / 20) * float(np.sqrt(np.mean(noise**2))))
                batch["mel"] = torch.from_numpy(log_mel_spectrogram(wave + noise))[None]
                batch["mel_lengths"] = torch.tensor([batch["mel"].shape[2]])
            cached.append(model(batch["mel"], batch["mel_lengths"]))
            refs.append(tok.decode(batch["tokens"][0, : int(batch["token_lengths"][0])].tolist()))
    acoustic_elapsed = time.perf_counter() - acoustic_started
    audio_seconds = sum(sf.info(path).duration for path, _ in rows)
    variants = {
        "greedy": (0, 0, 0, 0, None),
        "beam": (0, 0, 0, 0, None),
        "lm01": (0.1, 0.1, 0, 0, None),
        "lm02": (0.2, 0.2, 0, 0, None),
    }
    if a.mode == "word":
        # Name the word model's source so a decision never mixes the two.
        source = "_books" if a.word_lm else ""
        for w in a.word_weights:
            for b in a.word_bonuses:
                variants[f"word_w{w:g}_b{b:g}{source}"] = (0.2, 0.2, w, b, None)
                for o in a.word_oov_penalties or []:
                    variants[f"word_w{w:g}_b{b:g}_la_o{o:g}{source}"] = (0.2, 0.2, w, b, o)
    # Each beam mode once more per bias bonus; the bonus is the 6th field.
    variants = {mode: settings + (0.0,) for mode, settings in variants.items()}
    for mode, settings in list(variants.items()):
        if mode != "greedy":
            for boost in a.bias_boosts:
                variants[f"{mode}_bias{boost:g}"] = settings[:5] + (boost,)
    metrics = {}
    for mode, (weight, reward, word_weight, word_bonus, oov, boost) in variants.items():
        if a.mode == "greedy_lm02" and mode.split("_bias")[0] not in ("greedy", "lm02"):
            continue
        base_mode = mode.split("_bias")[0]
        if a.mode == "word" and not (base_mode == "lm02" or base_mode.startswith("word_")):
            continue
        if a.mode not in ("compare", "greedy_lm02", "word") and base_mode != a.mode:
            continue
        started = time.perf_counter()
        hyps = []
        lists = []
        for logits, bias in zip(cached, biases):
            if mode == "greedy":
                hyps.extend(greedy_decode(logits, tok))
                lists.append(None)
                continue
            ranked = beam_decode(
                logits,
                tok,
                beam_width=a.beam_width,
                lm=lm,
                lm_weight=weight,
                token_reward=reward,
                word_lm=word_lm,
                word_weight=word_weight,
                word_bonus=word_bonus,
                word_lookahead=oov is not None,
                word_oov_penalty=oov or 0.0,
                prune_margin=a.prune_margin,
                nbest=True,
                bias=bias if boost else None,
                bias_boost=boost,
            )[0]
            hyps.append(ranked[0][0])
            lists.append(ranked[: a.nbest] if a.nbest else None)
        metrics[mode] = {
            "wer": word_error_rate(refs, hyps),
            "cer": char_error_rate(refs, hyps),
            "decode_elapsed_s": time.perf_counter() - started,
            "lm_weight": weight,
            "token_reward": reward,
            "word_weight": word_weight,
            "word_bonus": word_bonus,
            "word_lookahead": oov is not None,
            "word_oov_penalty": oov or 0.0,
            "beam_width": a.beam_width,
            "bias_boost": boost,
            "prune_margin": a.prune_margin,
            "rows": [
                {
                    "file": path,
                    "reference": r,
                    "hypothesis": h,
                    "speaker": eval_identity(path),
                    "corpus": metadata[str(Path(path).resolve())]["corpus"]
                    if metadata and str(Path(path).resolve()) in metadata
                    else "LibriSpeech",
                    "dialect": metadata[str(Path(path).resolve())].get("dialect")
                    if metadata and str(Path(path).resolve()) in metadata
                    else None,
                }
                for (path, _), r, h in zip(rows, refs, hyps)
            ],
        }
        if a.nbest and mode != "greedy":
            # Oracle: per clip, the listed hypothesis closest to the reference.
            # The gap to the 1-best WER is what better ranking (LM, biasing)
            # could recover; the rest needs a better acoustic model.
            oracle = []
            rank_of_oracle = defaultdict(int)
            for row, r, ranked in zip(metrics[mode]["rows"], refs, lists):
                errors = [levenshtein(r.split(), h.split()) for h, _ in ranked]
                best = min(range(len(ranked)), key=errors.__getitem__)
                oracle.append(ranked[best][0])
                rank_of_oracle[best + 1] += 1
                row["nbest"] = [{"text": h, "score": score} for h, score in ranked]
            metrics[mode]["nbest"] = a.nbest
            metrics[mode]["oracle_wer"] = word_error_rate(refs, oracle)
            metrics[mode]["oracle_cer"] = char_error_rate(refs, oracle)
            metrics[mode]["oracle_rank_counts"] = dict(sorted(rank_of_oracle.items()))
        alignments = [edit_counts(r.split(), h.split()) for r, h in zip(refs, hyps)]
        metrics[mode]["word_edit_counts"] = {
            k: sum(a[k] for a in alignments) for k in alignments[0]
        }
        chars = [edit_counts(list(r), list(h)) for r, h in zip(refs, hyps)]
        metrics[mode]["character_edit_counts"] = {k: sum(c[k] for c in chars) for k in chars[0]}
        metrics[mode]["pipeline_real_time_factor"] = (
            acoustic_elapsed + metrics[mode]["decode_elapsed_s"]
        ) / audio_seconds
        for field in ("corpus", "dialect"):
            grouped = defaultdict(list)
            for row in metrics[mode]["rows"]:
                if row.get(field):
                    grouped[row[field]].append(row)
            metrics[mode]["by_" + field] = {
                key: {
                    "examples": len(group),
                    "wer": word_error_rate(
                        [r["reference"] for r in group], [r["hypothesis"] for r in group]
                    ),
                    "cer": char_error_rate(
                        [r["reference"] for r in group], [r["hypothesis"] for r in group]
                    ),
                }
                for key, group in grouped.items()
            }
        print(json.dumps({k: v for k, v in metrics[mode].items() if k != "rows"}), flush=True)
    report = {
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "language": cfg.get("asr_language") or "en",
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        # Same value for the same clips wherever the audio is stored.
        "content_sha256": content_fingerprint(rows),
        "manifest_path": str(manifest),
        "text_overlap": overlap,
        "training_manifest_sha256": hashlib.sha256(
            (a.directory / "train.tsv").read_bytes()
        ).hexdigest(),
        "lm_training_manifest_path": str(lm_manifest.resolve()),
        "lm_training_manifest_sha256": hashlib.sha256(lm_manifest.read_bytes()).hexdigest(),
        "examples": len(rows),
        "split": a.split,
        "max_seconds": a.max_seconds,
        "bias_list": (
            {
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "per_clip": path == a.bias_lists,
            }
            if (path := a.bias_list or a.bias_lists)
            else None
        ),
        "metrics": metrics,
        "lm_order": a.lm_order,
        "word_lm_order": (3 if a.word_lm else a.word_order) if word_lm else None,
        "word_lm_path": str(a.word_lm.resolve()) if a.word_lm else None,
        "word_lm_sha256": hashlib.sha256(a.word_lm.read_bytes()).hexdigest() if a.word_lm else None,
        "word_lm_info": word_lm.info if a.word_lm else None,
        "lm_build_elapsed_s": lm_build_elapsed,
        "acoustic_and_feature_elapsed_s": acoustic_elapsed,
        "speaker_disjoint_from_training": True,
        "evaluation_metadata_sha256": metadata_sources[0]["sha256"]
        if len(metadata_sources) == 1
        else cfg.get("dataset_metadata_sha256"),
        "evaluation_metadata_sources": metadata_sources,
        "audio_seconds": audio_seconds,
        "device": "cpu",
        "threads": 4,
        "parameters": model.count_parameters(),
        "synthetic_noise": None
        if a.noise_snr is None
        else {
            "snr_db": a.noise_snr,
            "type": "Gaussian white noise",
            "seed": 127,
            "limits": "Controlled perturbation, not genuine environmental recordings",
        },
        "limits": "CTC probabilities + optional training-only character and word n-gram backoff scores. No dictionary correction or pretrained weights. Decoding time excludes cached acoustic inference. Select settings on development only; limited English read-speech.",
    }
    a.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
