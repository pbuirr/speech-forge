"""Build the CTC acoustic model a checkpoint config describes.

Checkpoints without ``model_type`` are the original CNN/BiLSTM ``CTCModel``.
"""

from __future__ import annotations

from linguaforge.speech.model_conformer import ConformerCTC
from linguaforge.speech.model_ctc import CTCModel

# --architecture name → model settings stored in the checkpoint config
ARCHITECTURES = {
    "compact": {
        "model_type": "cnn_bilstm",
        "cnn_channels": (16, 32, 64),
        "hidden_size": 128,
        "num_lstm_layers": 2,
    },
    "wide": {
        "model_type": "cnn_bilstm",
        "cnn_channels": (16, 32, 64),
        "hidden_size": 256,
        "num_lstm_layers": 2,
    },
    "full": {
        "model_type": "cnn_bilstm",
        "cnn_channels": (32, 64, 128),
        "hidden_size": 256,
        "num_lstm_layers": 3,
    },
    "conformer": {
        "model_type": "conformer",
        "d_model": 256,
        "num_layers": 16,
        "num_heads": 4,
        "conv_kernel": 31,
    },
    "conformer-small": {
        "model_type": "conformer",
        "d_model": 144,
        "num_layers": 16,
        "num_heads": 4,
        "conv_kernel": 31,
    },
}


def model_settings(config: dict) -> dict:
    """The architecture part of a checkpoint config, in a comparable form."""
    if config.get("model_type", "cnn_bilstm") == "conformer":
        keys = ("d_model", "num_layers", "num_heads", "conv_kernel")
        return {"model_type": "conformer", **{k: config[k] for k in keys}}
    return {
        "model_type": "cnn_bilstm",
        "cnn_channels": tuple(config["cnn_channels"]),
        "hidden_size": config["hidden_size"],
        "num_lstm_layers": config["num_lstm_layers"],
        "time_reduction": config.get("time_reduction", 2),
    }


def build_model(vocab_size: int, config: dict):
    settings = model_settings(config)
    if settings["model_type"] == "conformer":
        return ConformerCTC(
            vocab_size,
            d_model=settings["d_model"],
            num_layers=settings["num_layers"],
            num_heads=settings["num_heads"],
            conv_kernel=settings["conv_kernel"],
        )
    return CTCModel(
        vocab_size,
        cnn_channels=settings["cnn_channels"],
        hidden_size=settings["hidden_size"],
        num_lstm_layers=settings["num_lstm_layers"],
        time_reduction=settings["time_reduction"],
    )
