"""
audio_utils.py – Backend-agnostic audio I/O
============================================
torchaudio 2.6+ switched its default backend to TorchCodec which requires
an extra install and is unavailable on some platforms.  This module uses
soundfile (libsndfile) directly for all read/write operations, which works
everywhere without additional system packages.

All other modules import from here instead of calling torchaudio.load/save.
"""

import numpy as np
import torch
import torchaudio.functional as AF


def load_audio(path: str, target_sr: int = None) -> tuple[torch.Tensor, int]:
    """
    Load any audio file to a float32 torch tensor.

    Args:
        path:      Path to WAV / MP3 / FLAC / OGG / etc.
        target_sr: If given, resample to this rate.

    Returns:
        wav: (1, T)  mono, float32  in [-1, 1]
        sr:  actual sample rate (or target_sr if resampled)
    """
    import soundfile as sf
    data, sr = sf.read(path, dtype='float32', always_2d=True)  # (T, C)
    wav = torch.from_numpy(data.T)                              # (C, T)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)                         # stereo → mono
    if target_sr is not None and sr != target_sr:
        wav = AF.resample(wav, sr, target_sr)
        sr  = target_sr
    return wav, sr                                              # (1, T), int


def save_audio(wav: torch.Tensor, path: str, sr: int = 16000):
    """
    Save a (1, T) or (T,) float32 tensor as a 16-bit PCM WAV.

    Args:
        wav:  waveform tensor
        path: output file path
        sr:   sample rate
    """
    import soundfile as sf
    if wav.dim() == 2:
        wav = wav.squeeze(0)
    data = wav.cpu().numpy().astype(np.float32)
    # Peak-normalise to avoid clipping
    peak = np.abs(data).max()
    if peak > 0:
        data = data / peak * 0.95
    sf.write(path, data, sr, subtype='PCM_16')
