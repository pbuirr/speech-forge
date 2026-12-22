"""Train the CTC model on real speech manifests, with resumable checkpoints and a JSON report."""

from __future__ import annotations
import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import soundfile as sf
import torch
from linguaforge.speech.dataset import load_manifest, build_dataloader
from linguaforge.speech.tokenizer import CharTokenizer, normalize_text
from linguaforge.speech.wave_augment import WaveAugment, read_file_list
from linguaforge.speech.models import ARCHITECTURES, build_model, model_settings
from linguaforge.speech.train import TrainConfig, train, load_checkpoint
from linguaforge.speech.decode import greedy_decode
from linguaforge.speech.evaluate import evaluate_dataset
from scripts.speech.prepare_real_speech import validate_disjoint
from scripts.speech.summarize_speech_run import epoch_table, git_state, write_summary
from linguaforge.speech.corpus import (
    load_metadata,
    validate_partitions,
    record_for,
    metadata_digest,
    balanced_weights,
)


def clip_durations(paths, cache_path):
    """Audio durations in seconds, remembered by file size and modification time.

    Opening every clip on a shared network file system takes about an hour for
    the 980-hour set, so later runs and resumes reuse the remembered values.
    """
    try:
        cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        cache = {}
    durations, changed = {}, False
    for path in paths:
        key = str(path)
        stat = os.stat(path)
        stamp = [stat.st_size, stat.st_mtime_ns]
        entry = cache.get(key)
        if entry and entry[:2] == stamp:
            durations[key] = entry[2]
        else:
            durations[key] = sf.info(path).duration
            cache[key] = [*stamp, durations[key]]
            changed = True
    if changed:
        temporary = Path(str(cache_path) + f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(cache), encoding="utf-8")
        os.replace(temporary, cache_path)
    return durations


NORMALISATION = {"en": "english", "es": "spanish"}


def ctc_fits(text, seconds, time_reduction, fastest_speed=1.0, normalization="english"):
    """Whether the encoder emits enough frames for every character and repeat.

    Counts conservatively: 10 ms frames of the fastest speed-perturbed copy,
    divided by the encoder's time reduction and rounded down.
    """
    chars = normalize_text(text, normalization)
    needed = len(chars) + sum(a == b for a, b in zip(chars, chars[1:]))
    return needed <= int(seconds * 100 / fastest_speed) // time_reduction


def initialise_from(model, state: dict, vocab_size: int) -> dict:
    """Copy every weight of ``state`` whose name and shape match ``model``.

    Used to start a model for a new alphabet from one trained on another
    language: the acoustic layers carry over, the output layer (one row per
    character) starts fresh. Any other mismatch is an error.
    """
    own = model.state_dict()
    kept = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    fresh = sorted(k for k in own if k not in kept)
    if not kept:
        raise ValueError("No weights of --init-encoder fit this model")
    if any(own[k].shape[0] != vocab_size for k in fresh):
        raise ValueError(f"Only the output layer may differ; also differs: {fresh}")
    model.load_state_dict({**own, **kept})
    return {"copied_tensors": len(kept), "fresh_tensors": fresh}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=ROOT / "data/speech_real")
    p.add_argument("--output", type=Path, default=ROOT / "data/training/asr_real")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument(
        "--architecture",
        choices=tuple(ARCHITECTURES),
        default="compact",
        help="CNN/BiLSTM sizes: compact128x2, wide256x2 with compact CNN, full256x3 with "
        "32/64/128 CNN; Conformer: conformer (d256 x16, ~26M), conformer-small (d144 x16, ~9M)",
    )
    p.add_argument(
        "--time-reduction",
        type=int,
        choices=(2, 4),
        default=2,
        help="Checkpoint-bound encoder stride; legacy models use two",
    )
    p.add_argument("--peak-lr", type=float, default=1e-3)
    p.add_argument(
        "--warmup-steps",
        type=int,
        default=30,
        help="Linear learning-rate warmup before the cosine decay (Conformers need thousands)",
    )
    p.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Explicit local training hardware; auto prefers available CUDA",
    )
    p.add_argument(
        "--feature-cache", type=Path, help="Reuse deterministic audio features across experiments"
    )
    p.add_argument(
        "--no-train-feature-cache",
        action="store_true",
        help="Compute training features on the fly (saves disk; use --num-workers); dev/test stay cached",
    )
    p.add_argument(
        "--skip-test",
        action="store_true",
        help="Select candidates on development before opening test results",
    )
    p.add_argument(
        "--masked-batch-norm",
        action="store_true",
        help="Exclude padded time cells from CNN training moments",
    )
    p.add_argument(
        "--feature-masking",
        action="store_true",
        help="Training-only bounded time/frequency masking",
    )
    p.add_argument("--train-limit", type=int, default=600)
    p.add_argument("--eval-limit", type=int, default=80)
    p.add_argument(
        "--samples-per-epoch",
        type=int,
        help="Matched optimizer budget, uniform replacement sampling",
    )
    p.add_argument(
        "--metadata", type=Path, help="Explicit multilingual corpus/speaker/prompt identities"
    )
    p.add_argument(
        "--train-corpus", help="Optional training corpus restriction; evaluation is unchanged"
    )
    p.add_argument(
        "--balance-corpora",
        action="store_true",
        help="Equal corpus/language/dialect/speaker sampling mass",
    )
    p.add_argument(
        "--language",
        default="en",
        choices=sorted(NORMALISATION),
        help="Language of every training clip; picks the tokenizer alphabet",
    )
    starts = p.add_mutually_exclusive_group()
    starts.add_argument("--resume", type=Path)
    starts.add_argument(
        "--init-encoder",
        type=Path,
        help="Start from another of our checkpoints (e.g. the English model) with the same "
        "architecture, keeping every weight whose shape fits; the output layer for a "
        "different alphabet starts fresh",
    )
    starts.add_argument(
        "--warm-start",
        type=Path,
        help="Restore acoustic weights with a new optimizer/schedule for expanded data",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=839,
        help="Model initialisation, dropout, sampler and augmentation seed; data selection stays fixed",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Training batch size; draws per cycle stay --samples-per-epoch",
    )
    p.add_argument(
        "--bucket-batches",
        action="store_true",
        help="Batch similar-length draws together (same exposure, less padding)",
    )
    p.add_argument(
        "--amp", action="store_true", help="CUDA mixed precision; CTC loss stays float32"
    )
    p.add_argument(
        "--num-workers", type=int, default=0, help="Data-loading worker processes for training"
    )
    p.add_argument(
        "--spec-augment",
        action="store_true",
        help="Two frequency masks (<=27 bins) and two time masks (<=5%% of length)",
    )
    p.add_argument(
        "--noise-list",
        type=Path,
        help="Background noise files, one per line (download_rirs_noises.py writes one)",
    )
    p.add_argument("--rir-list", type=Path, help="Room impulse responses, one per line")
    p.add_argument(
        "--noise-prob", type=float, default=0.0, help="Share of training draws with noise added"
    )
    p.add_argument(
        "--noise-snr",
        type=float,
        nargs=2,
        default=(5.0, 20.0),
        metavar=("LOW", "HIGH"),
        help="Speech-to-noise ratio range in dB",
    )
    p.add_argument("--reverb-prob", type=float, default=0.0, help="Share of draws with room echo")
    p.add_argument(
        "--phone-prob",
        type=float,
        default=0.0,
        help="Share of draws turned into 8 kHz narrowband mu-law phone audio",
    )
    p.add_argument(
        "--speed-perturb",
        action="store_true",
        help="Training-only speed perturbation 0.9/1.0/1.1 (cached as float16)",
    )
    p.add_argument("--train-max-duration", type=float, default=10)
    p.add_argument("--eval-max-duration", type=float, default=10)
    p.add_argument(
        "--summary",
        type=Path,
        help="Also write a small run summary here (e.g. results/<run>_train_config.json) to commit",
    )
    args = p.parse_args()
    command = ["python", *sys.argv]
    settings = dict(ARCHITECTURES[args.architecture])
    if settings["model_type"] == "cnn_bilstm":
        settings["time_reduction"] = args.time_reduction
    elif args.time_reduction != 4:
        raise ValueError("Conformer models reduce time fourfold; pass --time-reduction 4")
    if (
        args.train_limit < 1
        or args.eval_limit < 1
        or (args.samples_per_epoch is not None and args.samples_per_epoch < 1)
    ):
        raise ValueError("Sample limits must be positive")
    if args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("Batch size must be positive and workers nonnegative")
    if args.feature_masking and args.spec_augment:
        raise ValueError("Choose either --feature-masking or --spec-augment")
    if (args.bucket_batches or args.speed_perturb) and not args.samples_per_epoch:
        raise ValueError("Bucketing and speed perturbation require --samples-per-epoch")
    if args.epochs < 1 or not 0 < args.peak_lr <= 0.01:
        raise ValueError("Require positive epochs and a learning rate within (0, .01]")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    speed_factors = (1.0, 0.9, 1.1) if args.speed_perturb else (1.0,)
    wave_augment = WaveAugment(
        noise_files=read_file_list(args.noise_list) if args.noise_list else [],
        rir_files=read_file_list(args.rir_list) if args.rir_list else [],
        noise_prob=args.noise_prob,
        reverb_prob=args.reverb_prob,
        phone_prob=args.phone_prob,
        snr_db=tuple(args.noise_snr),
    )
    if wave_augment.active and not (args.no_train_feature_cache and args.samples_per_epoch):
        raise ValueError(
            "Noise, reverb and phone augmentation need --no-train-feature-cache "
            "and --samples-per-epoch"
        )
    augment_settings = wave_augment.settings() if wave_augment.active else None
    partitions = {
        name: load_manifest(args.data / f"{name}.tsv") for name in ["train", "dev", "test"]
    }
    metadata = load_metadata(args.metadata) if args.metadata else None
    if args.balance_corpora and (not metadata or not args.samples_per_epoch):
        raise ValueError("Balanced sampling requires metadata and an explicit update budget")
    if metadata:
        validate_partitions(partitions, metadata)
    else:
        validate_disjoint(partitions)
    if args.train_corpus:
        if not metadata:
            raise ValueError("Training corpus selection requires metadata")
        partitions["train"] = [
            r
            for r in partitions["train"]
            if record_for(r[0], metadata)["corpus"] == args.train_corpus
        ]
    if not 1 <= args.train_max_duration <= 29 or not 1 <= args.eval_max_duration <= 29:
        raise ValueError("Duration bounds must be within 1..29 seconds")
    accepted = {}
    durations = {}
    too_fast = {}
    clip_seconds = clip_durations(
        [path for rows in partitions.values() for path, _ in rows],
        args.data / "clip_durations.json",
    )
    reduction = settings.get("time_reduction", args.time_reduction)
    for name, rows in partitions.items():
        # Filter rather than truncating audio while retaining its complete transcript.
        rows = [
            (path, text)
            for path, text in rows
            if 1
            <= clip_seconds[str(path)]
            <= (args.train_max_duration if name == "train" else args.eval_max_duration)
        ]
        # Speech too fast for the encoder's output rate cannot be aligned by CTC.
        fits = [
            (path, text)
            for path, text in rows
            if ctc_fits(
                text,
                clip_seconds[str(path)],
                reduction,
                max(speed_factors),
                NORMALISATION[args.language],
            )
        ]
        too_fast[name] = len(rows) - len(fits)
        rows = fits
        random.Random(839).shuffle(rows)
        accepted[name] = rows[: args.train_limit if name == "train" else args.eval_limit]
        if not accepted[name]:
            raise ValueError("No usable speech in " + name)
        durations[name] = sum(clip_seconds[str(path)] for path, text in accepted[name])
    args.output.mkdir(parents=True, exist_ok=True)
    if metadata and any(
        record_for(p, metadata)["language"].split("-")[0] != args.language
        for p, _ in accepted["train"]
    ):
        raise ValueError(
            f"Every training clip must be in --language {args.language}; "
            "a model is trained for one declared language"
        )
    tok = CharTokenizer(NORMALISATION[args.language]).fit(
        [text for path, text in accepted["train"]]
    )
    if args.warm_start or args.resume:
        previous = torch.load(
            args.warm_start or args.resume, map_location="cpu", weights_only=True
        )["config"]
        restored = model_settings(previous)
        if {k: v for k, v in restored.items() if k != "time_reduction"} != {
            k: v for k, v in model_settings(settings).items() if k != "time_reduction"
        }:
            raise ValueError(
                "Restored architecture differs; use matching architecture or train from scratch"
            )
        if previous.get("time_reduction", 2) != args.time_reduction:
            raise ValueError("Restored encoder stride differs; train the new stride from scratch")
        tokenizer_payload = Path(previous["tokenizer_path"]).read_bytes()
        if (
            previous.get("tokenizer_sha256")
            and hashlib.sha256(tokenizer_payload).hexdigest() != previous["tokenizer_sha256"]
        ):
            raise ValueError("Restored tokenizer fingerprint differs from checkpoint")
        original_tok = CharTokenizer.load(previous["tokenizer_path"])
        if (
            tok._char_to_id != original_tok._char_to_id
            or tok.normalization != original_tok.normalization
        ):
            raise ValueError("Restored tokenizer IDs or normalization differ")
    manifest_text = {
        name: "".join(f"{path}\t{text}\n" for path, text in rows) for name, rows in accepted.items()
    }
    accepted_hashes = {
        name: hashlib.sha256(text.encode("utf-8")).hexdigest()
        for name, text in manifest_text.items()
    }
    if args.resume:
        prior_hashes = previous.get("accepted_manifest_sha256")
        if previous.get("samples_per_epoch") != args.samples_per_epoch:
            raise ValueError("Resume sampling budget changed; use explicit warm-start")
        if previous.get("balance_corpora", False) != args.balance_corpora:
            raise ValueError("Resume sampling policy changed; use explicit warm-start")
        if previous.get("feature_masking", False) != args.feature_masking:
            raise ValueError("Resume augmentation changed; use explicit warm-start instead")
        if previous.get("masked_batch_norm", False) != args.masked_batch_norm:
            raise ValueError("Resume normalization changed; use explicit warm-start instead")
        for key, value, default in (
            ("seed", args.seed, 839),
            ("batch_size", args.batch_size, 8),
            ("bucket_batches", args.bucket_batches, False),
            ("spec_augment", args.spec_augment, False),
            ("speed_factors", list(speed_factors), [1.0]),
            ("amp", args.amp, False),
            ("wave_augment", augment_settings, None),
        ):
            if previous.get(key, default) != value:
                raise ValueError(f"Resume {key} changed; use explicit warm-start instead")
        if prior_hashes and prior_hashes != accepted_hashes:
            raise ValueError("Resume data selection changed; use explicit warm-start instead")
        if not prior_hashes:
            prior_dir = Path(previous["tokenizer_path"]).parent
            for name, text in manifest_text.items():
                old = prior_dir / f"{name}.tsv"
                if (
                    not old.is_file()
                    or hashlib.sha256(old.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
                    != accepted_hashes[name]
                ):
                    raise ValueError(
                        "Legacy resume data cannot be matched; use explicit warm-start"
                    )
    if args.resume or args.warm_start:
        (args.output / "tokenizer.json").write_bytes(tokenizer_payload)
    else:
        tok.save(args.output / "tokenizer.json")
    for name, text in manifest_text.items():
        (args.output / f"{name}.tsv").write_bytes(text.encode("utf-8"))
    (args.output / "selection.json").write_text(
        json.dumps(
            {
                "accepted_manifest_sha256": accepted_hashes,
                "audio_hours": {name: seconds / 3600 for name, seconds in durations.items()},
                "dropped_too_fast_for_ctc": too_fast,
                "train_max_duration": args.train_max_duration,
                "eval_max_duration": args.eval_max_duration,
            }
        ),
        encoding="utf-8",
    )
    lengths = (
        [clip_seconds[str(path)] for path, _ in accepted["train"]] if args.bucket_batches else None
    )
    loaders = {
        name: build_dataloader(
            rows,
            tok,
            batch_size=args.batch_size if name == "train" else 1,
            shuffle=name == "train",
            samples_per_epoch=args.samples_per_epoch if name == "train" else None,
            sampling_weights=balanced_weights(rows, metadata)
            if name == "train" and args.balance_corpora
            else None,
            # Slowed copies (0.9) are longer; allow for them in training only.
            max_frames=int(
                (
                    args.train_max_duration / min(speed_factors)
                    if name == "train"
                    else args.eval_max_duration
                )
                * 100
            )
            + 100,
            cache_dir=None
            if name == "train" and args.no_train_feature_cache
            else (args.feature_cache or args.output / "features") / name,
            seed=args.seed,
            num_workers=args.num_workers if name == "train" else 0,
            lengths=lengths if name == "train" else None,
            speed_factors=speed_factors if name == "train" else (1.0,),
            augment=wave_augment if name == "train" else None,
        )
        for name, rows in accepted.items()
    }
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    config = TrainConfig(
        cnn_channels=settings.get("cnn_channels", ()),
        hidden_size=settings.get("hidden_size", 0),
        num_lstm_layers=settings.get("num_lstm_layers", 0),
        batch_size=args.batch_size,
        max_epochs=args.epochs,
        peak_lr=args.peak_lr,
        warmup_steps=args.warmup_steps,
        save_every=1,
        log_every=50,
        checkpoint_dir=str(args.output),
        tokenizer_path=str(args.output / "tokenizer.json"),
        device=str(device),
    )
    config.tokenizer_sha256 = hashlib.sha256(
        (args.output / "tokenizer.json").read_bytes()
    ).hexdigest()
    config.accepted_manifest_sha256 = accepted_hashes
    config.asr_language = args.language
    config.time_reduction = args.time_reduction
    for key, value in settings.items():
        setattr(config, key, value)
    config.transcript_normalization = tok.normalization
    config.masked_batch_norm = args.masked_batch_norm
    config.feature_masking = args.feature_masking
    config.spec_augment = args.spec_augment
    config.amp = args.amp
    config.seed = args.seed
    config.augmentation_seed = args.seed
    config.bucket_batches = args.bucket_batches
    config.speed_factors = list(speed_factors)
    config.wave_augment = augment_settings
    config.samples_per_epoch = args.samples_per_epoch
    config.balance_corpora = args.balance_corpora
    if args.metadata:
        metadata_path = args.output / "metadata.jsonl"
        # Relative "file" paths point from the source folder, so store resolved ones.
        metadata_path.write_text(
            "".join(
                json.dumps({**record, "file": key}, ensure_ascii=False) + "\n"
                for key, record in metadata.items()
            ),
            encoding="utf-8",
        )
        config.dataset_metadata_path = str(metadata_path.resolve())
        config.dataset_metadata_sha256 = metadata_digest(metadata_path)
    if args.resume:
        previous = torch.load(args.resume, map_location="cpu", weights_only=True)["config"]
        if previous.get("tokenizer_sha256", config.tokenizer_sha256) != config.tokenizer_sha256:
            raise ValueError("Resume tokenizer does not match checkpoint training")
    model = build_model(tok.vocab_size, config.__dict__).to(device)
    if hasattr(model, "encoder"):
        model.encoder.masked_batch_norm = args.masked_batch_norm
    elif args.masked_batch_norm:
        raise ValueError("--masked-batch-norm applies to the CNN/BiLSTM model only")
    parameter_count = sum(p.numel() for p in model.parameters())
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if args.warm_start:
        load_checkpoint(args.warm_start, model, device=device)
    initialised = None
    if args.init_encoder:
        source = torch.load(args.init_encoder, map_location="cpu", weights_only=True)
        if {k: v for k, v in model_settings(source["config"]).items()} != {
            k: v for k, v in model_settings(config.__dict__).items()
        }:
            raise ValueError("--init-encoder needs the same architecture and encoder stride")
        initialised = initialise_from(model, source["model"], tok.vocab_size)
        initialised["sha256"] = hashlib.sha256(args.init_encoder.read_bytes()).hexdigest()
        initialised["language"] = source["config"].get("asr_language")
    print(
        json.dumps(
            {
                "counts": {name: len(rows) for name, rows in accepted.items()},
                "audio_hours": {name: seconds / 3600 for name, seconds in durations.items()},
                "dropped_too_fast_for_ctc": too_fast,
                "warm_start": str(args.warm_start) if args.warm_start else None,
                "init_encoder": initialised,
            }
        ),
        flush=True,
    )
    first_epoch = 1
    if args.resume and Path(args.resume).exists():
        first_epoch = (
            torch.load(args.resume, map_location="cpu", weights_only=True).get("epoch", -1) + 2
        )
    history = train(
        model, loaders["train"], loaders["dev"], config, device, resume_from=args.resume
    )
    load_checkpoint(args.output / "best.pt", model, device=device)
    report = {
        "command": command,
        "git": git_state(),
        "resumed_from": str(args.resume) if args.resume else None,
        "data": "Explicit attributed corpus metadata"
        if metadata
        else "Mini LibriSpeech SLR31; CC BY 4.0; original CNN/BiLSTM CTC",
        "counts": {name: len(rows) for name, rows in accepted.items()},
        "seed": args.seed,
        "batch_size": args.batch_size,
        "bucket_batches": args.bucket_batches,
        "amp": args.amp,
        "spec_augment": args.spec_augment,
        "speed_factors": list(speed_factors),
        "wave_augment": augment_settings,
        "audio_hours": {name: seconds / 3600 for name, seconds in durations.items()},
        "dropped_too_fast_for_ctc": too_fast,
        "train_max_duration": args.train_max_duration,
        "eval_max_duration": args.eval_max_duration,
        "warm_start_sha256": hashlib.sha256(args.warm_start.read_bytes()).hexdigest()
        if args.warm_start
        else None,
        "init_encoder": initialised,
        "language": args.language,
        "checkpoint_sha256": hashlib.sha256((args.output / "best.pt").read_bytes()).hexdigest(),
        "accepted_manifest_sha256": accepted_hashes,
        "manifest_sha256": {
            name: hashlib.sha256((args.data / f"{name}.tsv").read_bytes()).hexdigest()
            for name in accepted
        },
        "peak_lr": args.peak_lr,
        "architecture": args.architecture,
        "parameters": parameter_count,
        "device": str(device),
        "threads": torch.get_num_threads(),
        "time_reduction": args.time_reduction,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()
        if device.type == "cuda"
        else None,
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved()
        if device.type == "cuda"
        else None,
        "feature_masking": args.feature_masking,
        "samples_per_epoch": args.samples_per_epoch,
        "train_corpus": args.train_corpus,
        "balance_corpora": args.balance_corpora,
        "metadata_sha256": metadata_digest(args.metadata) if args.metadata else None,
        "history": history,
        # Epoch numbers count from the start of the schedule, also after --resume.
        # Losses of epochs before a resume are only in that earlier run's log.
        "epochs": epoch_table(history, first_epoch),
        "development": evaluate_dataset(model, loaders["dev"], tok, greedy_decode, device),
        "held_out_speakers": None
        if args.skip_test
        else evaluate_dataset(model, loaders["test"], tok, greedy_decode, device),
        "limits": "English read-speech experiment; no multilingual/noisy speech claim; batch-one evaluation avoids padded-context decoding",
    }
    (args.output / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.summary:
        write_summary(report, args.output, args.summary)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
