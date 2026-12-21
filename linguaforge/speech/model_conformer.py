"""Conformer encoder trained with CTC.

    mel (B, 80, T)
      → two stride-2 convolutions: time ÷4, Mel 80→20, projected to d_model
      → sinusoidal positions, dropout
      → N Conformer blocks:
            ½ feed-forward → self-attention → convolution module → ½ feed-forward → LayerNorm
      → Linear + log_softmax
      → (T', B, vocab), time-first for nn.CTCLoss

Gulati et al. (2020), "Conformer: Convolution-augmented Transformer for Speech
Recognition". Two simplifications: absolute sinusoidal positions instead of
relative ones, and LayerNorm instead of BatchNorm in the convolution module, so
padded frames never affect the statistics. Padded frames are masked in
attention and zeroed before every convolution.

The default "conformer" size (d_model 256, 16 blocks, 4 heads, kernel 31) has
about 25M parameters. Same interface as CTCModel: forward(mel, mel_lengths)
and encoder_output_length.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class FeedForward(nn.Module):
    def __init__(self, d_model: int, mult: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * mult),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * mult, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConvModule(nn.Module):
    """Pointwise conv + GLU → depthwise conv → LayerNorm → SiLU → pointwise conv."""

    def __init__(self, d_model: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("Convolution kernel size must be odd")
        self.norm = nn.LayerNorm(d_model)
        self.pointwise_in = nn.Conv1d(d_model, 2 * d_model, 1)
        self.depthwise = nn.Conv1d(
            d_model, d_model, kernel_size, padding=kernel_size // 2, groups=d_model
        )
        self.depth_norm = nn.LayerNorm(d_model)
        self.pointwise_out = nn.Conv1d(d_model, d_model, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        # x (B, T, D); keep (B, T, 1) is 1 on real frames, 0 on padding
        y = self.norm(x) * keep
        y = nn.functional.glu(self.pointwise_in(y.transpose(1, 2)), dim=1)
        y = self.depthwise(y * keep.transpose(1, 2))
        y = self.depth_norm(y.transpose(1, 2))
        y = self.pointwise_out(nn.functional.silu(y).transpose(1, 2)).transpose(1, 2)
        return self.dropout(y)


class ConformerBlock(nn.Module):
    def __init__(
        self, d_model: int, heads: int, ff_mult: int, kernel_size: int, dropout: float
    ) -> None:
        super().__init__()
        self.ff1 = FeedForward(d_model, ff_mult, dropout)
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
        self.attn_dropout = nn.Dropout(dropout)
        self.conv = ConvModule(d_model, kernel_size, dropout)
        self.ff2 = FeedForward(d_model, ff_mult, dropout)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, pad: torch.Tensor | None, keep: torch.Tensor):
        x = x + 0.5 * self.ff1(x)
        y = self.attn_norm(x)
        y, _ = self.attn(y, y, y, key_padding_mask=pad, need_weights=False)
        x = x + self.attn_dropout(y)
        x = x + self.conv(x, keep)
        x = x + 0.5 * self.ff2(x)
        return self.out_norm(x)


class ConvSubsampling(nn.Module):
    """Two 3×3 stride-2 convolutions: (B, 1, 80, T) → (B, ceil(T/4), d_model).

    Frames past each utterance's length are zeroed after every convolution, so
    the result doesn't depend on how much padding the batch has.
    """

    def __init__(self, n_mels: int, d_model: int, channels: int = 256) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, channels, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        self.proj = nn.Linear(channels * ((n_mels + 3) // 4), d_model)

    @staticmethod
    def _mask(x: torch.Tensor, lengths: torch.Tensor | None) -> torch.Tensor:
        if lengths is None:
            return x
        keep = torch.arange(x.shape[-1], device=x.device)[None, :] < lengths[:, None]
        return x * keep[:, None, None, :].to(x.dtype)

    def forward(self, mel: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        x = self._mask(mel.unsqueeze(1), lengths)
        if lengths is not None:
            lengths = (lengths + 1) // 2
        x = self._mask(nn.functional.silu(self.conv1(x)), lengths)
        if lengths is not None:
            lengths = (lengths + 1) // 2
        x = self._mask(nn.functional.silu(self.conv2(x)), lengths)
        b, c, f, t = x.shape
        return self.proj(x.permute(0, 3, 1, 2).reshape(b, t, c * f))


def sinusoidal_positions(length: int, d_model: int, device) -> torch.Tensor:
    position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    scale = torch.exp(
        torch.arange(0, d_model, 2, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / d_model)
    )
    table = torch.zeros(length, d_model, device=device)
    table[:, 0::2] = torch.sin(position * scale)
    table[:, 1::2] = torch.cos(position * scale)
    return table


class ConformerCTC(nn.Module):
    time_reduction = 4

    def __init__(
        self,
        vocab_size: int,
        n_mels: int = 80,
        d_model: int = 256,
        num_layers: int = 16,
        num_heads: int = 4,
        ff_mult: int = 4,
        conv_kernel: int = 31,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % num_heads or d_model % 2:
            raise ValueError("d_model must be even and divisible by the number of heads")
        self.vocab_size, self.n_mels, self.d_model = vocab_size, n_mels, d_model
        self.subsample = ConvSubsampling(n_mels, d_model)
        self.input_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            ConformerBlock(d_model, num_heads, ff_mult, conv_kernel, dropout)
            for _ in range(num_layers)
        )
        self.classifier = nn.Linear(d_model, vocab_size)

    def encoder_output_length(self, mel_lengths: torch.Tensor) -> torch.Tensor:
        lengths = mel_lengths.to(dtype=torch.long)
        for _ in range(2):  # each stride-2 conv with padding 1 gives ceil(n / 2)
            lengths = (lengths + 1) // 2
        return lengths

    def forward(self, mel: torch.Tensor, mel_lengths: torch.Tensor | None = None) -> torch.Tensor:
        x = self.subsample(
            mel, None if mel_lengths is None else mel_lengths.to(mel.device, torch.long)
        )
        b, t, _ = x.shape
        x = self.input_dropout(
            x * math.sqrt(self.d_model) + sinusoidal_positions(t, self.d_model, x.device)
        )
        if mel_lengths is None:
            pad = None
            keep = torch.ones(b, t, 1, device=x.device, dtype=x.dtype)
        else:
            lengths = self.encoder_output_length(mel_lengths).to(x.device)
            pad = torch.arange(t, device=x.device).unsqueeze(0) >= lengths.unsqueeze(1)
            keep = (~pad).unsqueeze(-1).to(x.dtype)
            if not pad.any():
                pad = None
        for block in self.blocks:
            x = block(x, pad, keep)
        x = torch.log_softmax(self.classifier(x), dim=-1)
        return x.permute(1, 0, 2)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
