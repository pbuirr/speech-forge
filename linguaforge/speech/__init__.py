"""Speech recognition: audio, features, CTC and Transformer models, training, decoding.

Only the audio and feature helpers are re-exported here; import the other
modules directly (e.g. ``linguaforge.speech.model_ctc``).
"""

from linguaforge.speech.audio import (
    AudioMetadata,
    load_audio,
    to_mono,
    resample,
    normalize_amplitude,
    save_audio,
    get_metadata,
    preprocess,
)
from linguaforge.speech.features import (
    log_mel_spectrogram,
    visualize_spectrogram,
    pad_or_truncate,
    N_MELS,
    N_FFT,
    HOP_LENGTH,
    SAMPLE_RATE,
)

__all__ = [
    # audio
    "AudioMetadata",
    "load_audio",
    "to_mono",
    "resample",
    "normalize_amplitude",
    "save_audio",
    "get_metadata",
    "preprocess",
    # features
    "log_mel_spectrogram",
    "visualize_spectrogram",
    "pad_or_truncate",
    # constants
    "N_MELS",
    "N_FFT",
    "HOP_LENGTH",
    "SAMPLE_RATE",
]
