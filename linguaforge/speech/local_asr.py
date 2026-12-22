"""Transcribe a local WAV file with an installed CTC checkpoint."""

from __future__ import annotations

import io
import hashlib
import threading
import wave
from pathlib import Path

import numpy as np

MAX_WAV_BYTES = 2_000_000


def read_pcm_wav(payload: bytes) -> np.ndarray:
    if len(payload) > MAX_WAV_BYTES:
        raise ValueError("WAV exceeds the 2 MB limit")
    try:
        with wave.open(io.BytesIO(payload), "rb") as audio:
            if (
                audio.getframerate() != 16000
                or audio.getsampwidth() != 2
                or audio.getnchannels() not in (1, 2)
                or audio.getcomptype() != "NONE"
            ):
                raise ValueError("Use a 16 kHz, 16-bit PCM WAV with one or two channels")
            frames, channels = audio.getnframes(), audio.getnchannels()
            if not 400 <= frames <= 480000:
                raise ValueError("Audio must be between 0.025 and 30 seconds")
            raw = audio.readframes(frames)
            if len(raw) != frames * channels * 2:
                raise ValueError("WAV audio is truncated")
    except (wave.Error, EOFError) as error:
        raise ValueError("Invalid PCM WAV file") from error
    samples = (
        np.frombuffer(raw, dtype="<i2").astype(np.float32).reshape(-1, channels).mean(axis=1)
        / 32768
    )
    peak = float(np.abs(samples).max())
    # Match the original training preprocessing.
    return samples / peak * 0.95 if peak >= 1e-6 else samples


class LocalCTCRecognizer:
    def __init__(
        self,
        checkpoint: Path,
        tokenizer: Path,
        language: str,
        bias_file: Path | None = None,
        corrections_dir: Path | None = None,
    ):
        """``bias_file``: the user's own names and places, one a line; with the
        installed decoder's ``bias_boost`` the recogniser favours them, plus
        words the user typed in corrections (``corrections_dir``) that the
        model had missed. Both are re-read when they change."""
        self.checkpoint, self.tokenizer_path, self.language = checkpoint, tokenizer, language
        self.bias_file, self.corrections_dir = bias_file, corrections_dir
        self._bias_key, self._bias = None, None
        self._runtime = None
        self._checkpoint_sha256 = None
        self._lock = threading.Lock()

    def status(self) -> dict:
        available = self.checkpoint.is_file() and self.tokenizer_path.is_file()
        return {
            "available": available,
            "language": self.language,
            "engine": "local_ctc",
            "checkpoint_name": self.checkpoint.name,
            "checkpoint_sha256": self._checkpoint_sha256,
            "accuracy_verified": False,
            "message": "Configured local CTC checkpoint; recognition accuracy is not verified."
            if available
            else "Local CTC unavailable: install your trained checkpoint and matching tokenizer.",
            "format": "16 kHz, 16-bit PCM WAV; mono or stereo; up to 30 seconds",
        }

    def _bias_list(self, tokenizer, word_lm):
        """The current bias list, rebuilt only when its source files change."""
        from linguaforge.speech.bias import BiasList, corrected_words

        files = [self.bias_file]
        if self.corrections_dir is not None:
            files.append(Path(self.corrections_dir) / "metadata.jsonl")
        key = tuple(
            (str(f), f.stat().st_mtime_ns) if f is not None and f.is_file() else None for f in files
        )
        if key != self._bias_key:
            lines = []
            if self.bias_file is not None and self.bias_file.is_file():
                lines = self.bias_file.read_text(encoding="utf-8").splitlines()
            if len(files) > 1:
                known = getattr(word_lm, "index", None)
                lines += list(
                    corrected_words(files[1], self.language, tokenizer.normalization, known=known)
                )
            self._bias = BiasList.from_lines(lines, tokenizer.normalization) if lines else None
            self._bias_key = key
        return self._bias

    def transcribe(self, samples: np.ndarray) -> str:
        from linguaforge.speech.models import build_model
        from linguaforge.speech.tokenizer import CharTokenizer
        from linguaforge.speech.features import log_mel_spectrogram
        from linguaforge.speech.decode import greedy_decode
        from linguaforge.speech.decode import beam_decode
        import torch

        with self._lock:
            if self._runtime is None:
                tokenizer = CharTokenizer.load(self.tokenizer_path)
                payload = self.checkpoint.read_bytes()
                checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
                config = checkpoint["config"]
                if config.get("tokenizer_sha256"):
                    digest = hashlib.sha256(self.tokenizer_path.read_bytes()).hexdigest()
                    if digest != config["tokenizer_sha256"]:
                        raise ValueError(
                            "Tokenizer fingerprint does not match the trained CTC checkpoint"
                        )
                if (
                    config.get("asr_language")
                    and config["asr_language"].split("-")[0] != self.language.split("-")[0]
                ):
                    raise ValueError(
                        "Configured speech language does not match checkpoint training"
                    )
                model = build_model(tokenizer.vocab_size, config)
                model.load_state_dict(checkpoint["model"], strict=True)
                model.eval()
                decoder = config.get("asr_decoder", {})
                lm = None
                if decoder:
                    from linguaforge.speech.dataset import load_manifest
                    from linguaforge.core.lm import NgramLM
                    from linguaforge.speech.tokenizer import normalize_text

                    # Installed models keep this file beside the checkpoint; older
                    # installs stored an absolute path, which still works here.
                    manifest = self.checkpoint.parent / decoder["training_manifest_path"]
                    if (
                        hashlib.sha256(manifest.read_bytes()).hexdigest()
                        != decoder["training_manifest_sha256"]
                    ):
                        raise ValueError("Speech decoding training manifest fingerprint changed")
                    if (
                        not 1 <= decoder["beam_width"] <= 32
                        or not 0 <= decoder["lm_weight"] <= 1
                        or not 0 <= decoder["token_reward"] <= 1
                    ):
                        raise ValueError("Invalid speech decoding configuration")
                    lm = NgramLM(min_count=1, order=decoder.get("lm_order", 3))
                    lm.train(
                        [
                            list(normalize_text(text, tokenizer.normalization))
                            for _, text in load_manifest(manifest)
                        ]
                    )
                    lm.finalize()
                word_lm = None
                if decoder.get("word_weight"):
                    if (
                        not 0 < decoder["word_weight"] <= 1
                        or not 0 <= decoder["word_bonus"] <= 10
                        or not 0 <= decoder.get("word_oov_penalty", 0.0) <= 50
                    ):
                        raise ValueError("Invalid speech decoding configuration")
                    if decoder.get("word_lm_file"):
                        from linguaforge.core.compact_lm import CompactNgramLM

                        path = self.checkpoint.parent / decoder["word_lm_file"]
                        if (
                            hashlib.sha256(path.read_bytes()).hexdigest()
                            != decoder["word_lm_sha256"]
                        ):
                            raise ValueError("Speech decoding word model fingerprint changed")
                        word_lm = CompactNgramLM.load(path)
                    else:
                        word_lm = NgramLM(min_count=1, order=decoder.get("word_lm_order", 3))
                        word_lm.train(
                            [
                                normalize_text(text, tokenizer.normalization).split()
                                for _, text in load_manifest(manifest)
                            ]
                        )
                        word_lm.finalize()
                self._runtime = model, tokenizer, decoder, (lm, word_lm)
                self._checkpoint_sha256 = hashlib.sha256(payload).hexdigest()
            model, tokenizer, decoder, (lm, word_lm) = self._runtime
            with torch.inference_mode():
                mel = torch.from_numpy(log_mel_spectrogram(samples)).unsqueeze(0)
                logits = model(mel)
                if decoder:
                    boost = decoder.get("bias_boost", 0.0)
                    if not 0 <= boost <= 10:
                        raise ValueError("Invalid speech decoding configuration")
                    bias = self._bias_list(tokenizer, word_lm) if boost else None
                    return beam_decode(
                        logits,
                        tokenizer,
                        beam_width=decoder["beam_width"],
                        lm=lm,
                        lm_weight=decoder["lm_weight"],
                        token_reward=decoder["token_reward"],
                        word_lm=word_lm,
                        word_weight=decoder.get("word_weight", 0.0),
                        word_bonus=decoder.get("word_bonus", 0.0),
                        word_lookahead=bool(decoder.get("word_lookahead", False)),
                        word_oov_penalty=decoder.get("word_oov_penalty", 0.0),
                        prune_margin=decoder.get("prune_margin"),
                        bias=bias,
                        bias_boost=boost,
                    )[0].strip()
                return greedy_decode(logits, tokenizer)[0].strip()
