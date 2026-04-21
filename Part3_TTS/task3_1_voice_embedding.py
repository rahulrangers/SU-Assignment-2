"""
Task 3.1: Voice Embedding Extraction (d-vector / x-vector)
===========================================================
Extracts a high-dimensional speaker embedding from the 60-second
student reference recording (student_voice_ref.wav).

Two backends supported:
  A. d-vector  – GE2E-trained LSTM encoder (resemblyzer)
  B. x-vector  – TDNN-based architecture (SpeechBrain ECAPA-TDNN)

The chosen embedding is saved as a .npy file and used in Task 3.3.

Architecture of the custom TDNN x-vector extractor (self-contained,
no SpeechBrain required):
  MFCC (40-dim) → 5× TDNN layers → stats pooling → 2× FC → 512-d embedding
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T

# ─────────────────────────────────────────────
# Feature extraction helpers
# ─────────────────────────────────────────────

def load_audio_mono(path: str, target_sr: int = 16000) -> tuple:
    import soundfile as sf
    data, sr = sf.read(path, dtype='float32', always_2d=True)  # (T, C)
    wav = torch.from_numpy(data.T)                              # (C, T)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav, target_sr          # (1, T), sr


def extract_mfcc(wav: torch.Tensor, sr: int = 16000,
                 n_mfcc: int = 40, n_fft: int = 512,
                 hop_length: int = 160) -> torch.Tensor:
    """Return MFCC tensor (n_mfcc, T) after mean-variance normalisation."""
    mfcc_transform = T.MFCC(
        sample_rate=sr,
        n_mfcc=n_mfcc,
        melkwargs={'n_fft': n_fft, 'hop_length': hop_length,
                   'n_mels': 80, 'window_fn': torch.hann_window},
    )
    mfcc = mfcc_transform(wav.squeeze(0))   # (n_mfcc, T)
    # CMN: cepstral mean normalisation
    mfcc = mfcc - mfcc.mean(dim=1, keepdim=True)
    return mfcc


def extract_fbank(wav: torch.Tensor, sr: int = 16000,
                  n_mels: int = 80, n_fft: int = 512,
                  hop_length: int = 160) -> torch.Tensor:
    """Return log-mel filterbank (n_mels, T)."""
    mel = T.MelSpectrogram(
        sample_rate=sr, n_fft=n_fft, hop_length=hop_length,
        n_mels=n_mels, window_fn=torch.hann_window)(wav.squeeze(0))
    log_mel = torch.log(mel + 1e-9)
    log_mel = log_mel - log_mel.mean(dim=1, keepdim=True)
    return log_mel


# ─────────────────────────────────────────────
# Custom TDNN x-vector extractor
# ─────────────────────────────────────────────

class TDNNLayer(nn.Module):
    """
    Time-Delay Neural Network layer.
    Captures temporal context via dilated 1-D convolution.
    """

    def __init__(self, in_channels: int, out_channels: int,
                 context_size: int, dilation: int = 1):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels, out_channels,
            kernel_size=context_size,
            dilation=dilation,
            padding=(context_size - 1) * dilation // 2,
        )
        self.bn   = nn.BatchNorm1d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        return F.relu(self.bn(self.conv(x)))


class StatsPooling(nn.Module):
    """
    Statistics pooling: concat mean and std across the time axis.
    Maps (B, C, T) → (B, 2C).
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=2)
        std  = x.std(dim=2)
        return torch.cat([mean, std], dim=1)


class XVectorExtractor(nn.Module):
    """
    TDNN-based x-vector speaker encoder.

    Input:  (B, n_mfcc, T) frame-level MFCC features
    Output: (B, embed_dim) utterance-level speaker embedding

    Architecture follows Snyder et al. (2018) with modern improvements.
    """

    def __init__(self, input_dim: int = 40, embed_dim: int = 512):
        super().__init__()
        self.frame_layers = nn.Sequential(
            TDNNLayer(input_dim, 512, context_size=5, dilation=1),
            TDNNLayer(512, 512,       context_size=3, dilation=2),
            TDNNLayer(512, 512,       context_size=3, dilation=3),
            TDNNLayer(512, 512,       context_size=1, dilation=1),
            TDNNLayer(512, 1500,      context_size=1, dilation=1),
        )
        self.pool   = StatsPooling()            # 1500 → 3000
        self.embed1 = nn.Linear(3000, embed_dim)
        self.bn1    = nn.BatchNorm1d(embed_dim)
        self.embed2 = nn.Linear(embed_dim, embed_dim)

    def forward(self, mfcc: torch.Tensor) -> torch.Tensor:
        # mfcc: (B, n_mfcc, T)
        h    = self.frame_layers(mfcc)          # (B, 1500, T)
        h    = self.pool(h)                     # (B, 3000)
        emb  = F.relu(self.bn1(self.embed1(h))) # (B, embed_dim)
        emb  = self.embed2(emb)                 # (B, embed_dim)
        return F.normalize(emb, p=2, dim=1)     # L2-normalised


# ─────────────────────────────────────────────
# d-vector extractor (GE2E LSTM – resemblyzer)
# ─────────────────────────────────────────────

class DVectorExtractor:
    """
    d-vector extraction via the `resemblyzer` library.
    Falls back to the custom TDNN if resemblyzer is not installed.
    """

    def __init__(self):
        self._available = False
        try:
            from resemblyzer import VoiceEncoder, preprocess_wav
            self._encoder        = VoiceEncoder()
            self._preprocess_wav = preprocess_wav
            self._available      = True
            print("DVectorExtractor: resemblyzer loaded.")
        except ImportError:
            print("resemblyzer not installed. Using TDNN x-vector fallback.")

    def extract(self, wav_path: str) -> np.ndarray:
        if self._available:
            wav = self._preprocess_wav(wav_path)
            emb = self._encoder.embed_utterance(wav)
            return emb                              # (256,)
        # Fallback → use XVectorExtractor
        return _xvector_from_file(wav_path).numpy()


# ─────────────────────────────────────────────
# SpeechBrain ECAPA-TDNN wrapper
# ─────────────────────────────────────────────

class EcapaXVectorExtractor:
    """
    X-vector via SpeechBrain ECAPA-TDNN pretrained model.
    pip install speechbrain
    """

    def __init__(self, model_source: str = 'speechbrain/spkrec-ecapa-voxceleb'):
        self._available = False
        try:
            from speechbrain.pretrained import EncoderClassifier
            self._model = EncoderClassifier.from_hparams(
                source=model_source,
                savedir=os.path.join('pretrained', 'ecapa'),
                run_opts={'device': 'cuda' if torch.cuda.is_available() else 'cpu'},
            )
            self._available = True
            print(f"ECAPA-TDNN loaded: {model_source}")
        except Exception as e:
            print(f"SpeechBrain ECAPA not available ({e}). Using TDNN fallback.")

    def extract(self, wav_path: str) -> np.ndarray:
        if self._available:
            wav, sr = load_audio_mono(wav_path, target_sr=16000)
            wav = wav
            with torch.no_grad():
                emb = self._model.encode_batch(wav)  # (1, 1, 192)
            return emb.squeeze().cpu().numpy()        # (192,)
        return _xvector_from_file(wav_path).numpy()


# ─────────────────────────────────────────────
# Shared helper
# ─────────────────────────────────────────────

def _xvector_from_file(wav_path: str,
                       embed_dim: int = 512,
                       device: str = None) -> torch.Tensor:
    """Extract x-vector from file using the custom TDNN."""
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    wav, sr = load_audio_mono(wav_path)
    mfcc    = extract_mfcc(wav, sr).unsqueeze(0).to(device)  # (1, 40, T)

    model = XVectorExtractor(input_dim=40, embed_dim=embed_dim).to(device)
    model.eval()
    with torch.no_grad():
        emb = model(mfcc)                      # (1, embed_dim)
    return emb.squeeze(0).cpu()                # (embed_dim,)


# ─────────────────────────────────────────────
# Segment-level embedding (handles long audio)
# ─────────────────────────────────────────────

def extract_embedding_chunked(wav_path: str,
                               chunk_sec: float = 5.0,
                               backend: str = 'xvector',
                               save_path: str = 'speaker_embedding.npy') -> np.ndarray:
    """
    Extract speaker embedding from long audio by chunking and averaging.

    Args:
        wav_path:   Path to audio file (e.g. student_voice_ref.wav).
        chunk_sec:  Duration of each chunk for embedding.
        backend:    'xvector' | 'dvector' | 'ecapa'
        save_path:  Where to save the numpy embedding.

    Returns:
        embedding array (embed_dim,)
    """
    wav, sr = load_audio_mono(wav_path)
    device  = 'cuda' if torch.cuda.is_available() else 'cpu'

    if backend == 'dvector':
        ext = DVectorExtractor()
        emb = ext.extract(wav_path)
        emb = emb / (np.linalg.norm(emb) + 1e-9)
    elif backend == 'ecapa':
        ext = EcapaXVectorExtractor()
        emb = ext.extract(wav_path)
        emb = emb / (np.linalg.norm(emb) + 1e-9)
    else:
        # Custom TDNN x-vector – process in chunks and average
        chunk_samples = int(chunk_sec * sr)
        model = XVectorExtractor(input_dim=40, embed_dim=512).to(device)
        model.eval()

        embeddings = []
        for start in range(0, wav.shape[-1], chunk_samples):
            chunk = wav[:, start: start + chunk_samples]
            if chunk.shape[-1] < sr // 4:        # skip very short tails
                continue
            mfcc  = extract_mfcc(chunk, sr).unsqueeze(0).to(device)
            with torch.no_grad():
                e = model(mfcc).squeeze(0).cpu().numpy()
            embeddings.append(e)

        if not embeddings:
            raise ValueError("Audio too short to extract embedding.")
        emb = np.mean(embeddings, axis=0)
        emb = emb / (np.linalg.norm(emb) + 1e-9)

    np.save(save_path, emb)
    print(f"Speaker embedding saved → {save_path}  shape={emb.shape}")
    return emb


# ─────────────────────────────────────────────
# Similarity scoring (for verification demo)
# ─────────────────────────────────────────────

def cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    n1 = np.linalg.norm(emb1)
    n2 = np.linalg.norm(emb2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    return float(np.dot(emb1, emb2) / (n1 * n2))


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Speaker Embedding Extraction (x-vector / d-vector)')
    parser.add_argument('--audio',    default='../student_voice_ref.wav',
                        help='Path to reference audio (60s student voice)')
    parser.add_argument('--output',   default='speaker_embedding.npy')
    parser.add_argument('--backend',  choices=['xvector', 'dvector', 'ecapa'],
                        default='xvector')
    parser.add_argument('--chunk',    type=float, default=5.0,
                        help='Chunk duration in seconds for processing')
    args = parser.parse_args()

    emb = extract_embedding_chunked(
        args.audio,
        chunk_sec=args.chunk,
        backend=args.backend,
        save_path=args.output,
    )
    print(f"\nEmbedding stats:")
    print(f"  Shape : {emb.shape}")
    print(f"  Mean  : {emb.mean():.4f}")
    print(f"  Std   : {emb.std():.4f}")
    print(f"  L2 norm: {np.linalg.norm(emb):.4f}")
