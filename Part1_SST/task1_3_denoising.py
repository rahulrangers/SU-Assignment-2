"""
Task 1.3: Denoising & Normalization
=====================================
Two-stage preprocessing for classroom recordings:
  1. Spectral Subtraction  – classic noise-floor estimation + suppression
  2. DeepFilterNet wrapper – neural enhancement (when package is available)
  3. Loudness normalisation to –23 LUFS (EBU R128)

The SpectralSubtraction class is the primary, dependency-free path.
DeepFilterNetWrapper is used if `deepfilternet` is installed.
"""

import os
import argparse
import numpy as np
import torch
import torchaudio
import torchaudio.transforms as T
import torchaudio.functional as AF

# ─────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────

def load_audio(path: str, target_sr: int = 16000) -> tuple[torch.Tensor, int]:
    """Load any audio file to mono float32 at target_sr (soundfile backend)."""
    import soundfile as sf
    data, sr = sf.read(path, dtype='float32', always_2d=True)  # (T, C)
    wav = torch.from_numpy(data.T)                              # (C, T)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)     # stereo → mono
    if sr != target_sr:
        wav = AF.resample(wav, sr, target_sr)
    return wav, target_sr


def save_audio(wav: torch.Tensor, path: str, sr: int = 16000):
    """Save (1, T) or (T,) tensor as 16-bit WAV (soundfile backend).
    No peak normalisation here – callers are responsible for level control
    (e.g. lufs_normalise already clamps to [-1, 1]).
    """
    import soundfile as sf
    if wav.dim() == 2:
        wav = wav.squeeze(0)
    data = wav.cpu().numpy().astype('float32')
    sf.write(path, data, sr, subtype='PCM_16')
    print(f"Saved: {path}  [{len(data)/sr:.1f}s @ {sr}Hz]")


# ─────────────────────────────────────────────
# Spectral Subtraction
# ─────────────────────────────────────────────

class SpectralSubtraction:
    """
    Magnitude-domain spectral subtraction for stationary noise removal.

    Algorithm (Boll 1979 + over-subtraction variant):
        |Ŝ(ω)|² = max(|X(ω)|² − α · |N̂(ω)|², β · |X(ω)|²)

    where:
      X(ω)  = noisy STFT magnitude
      N̂(ω)  = estimated noise spectrum (from noise-only frames)
      α     = over-subtraction factor  (default 2.0)
      β     = spectral floor factor    (default 0.002)
    """

    def __init__(self,
                 sample_rate: int = 16000,
                 n_fft: int = 512,
                 hop_length: int = 128,
                 alpha: float = 2.0,
                 beta: float = 0.002,
                 noise_frames: int = 20,
                 smooth_factor: float = 0.98):
        self.sr           = sample_rate
        self.n_fft        = n_fft
        self.hop_length   = hop_length
        self.alpha        = alpha
        self.beta         = beta
        self.noise_frames = noise_frames   # frames used to estimate noise
        self.smooth       = smooth_factor  # exponential smoothing of noise est.
        self.window       = torch.hann_window(n_fft)

    def _stft(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: (T,) → complex spectrogram (F, T)"""
        return torch.stft(wav, n_fft=self.n_fft,
                          hop_length=self.hop_length,
                          window=self.window,
                          return_complex=True)

    def _istft(self, spec: torch.Tensor, length: int) -> torch.Tensor:
        return torch.istft(spec, n_fft=self.n_fft,
                           hop_length=self.hop_length,
                           window=self.window,
                           length=length)

    def enhance(self, wav: torch.Tensor) -> torch.Tensor:
        """
        wav: (1, T) or (T,)  mono waveform
        Returns enhanced waveform of same shape.
        """
        squeeze = wav.dim() == 2
        if squeeze:
            wav = wav.squeeze(0)

        original_len = wav.shape[0]
        spec  = self._stft(wav)               # (F, T) complex
        mag   = spec.abs()                    # (F, T)
        phase = spec / (mag + 1e-9)           # (F, T) unit-complex

        # Noise estimation: use the first `noise_frames` frames
        noise_est = mag[:, :self.noise_frames].mean(dim=1, keepdim=True)  # (F,1)

        # Adaptive noise update: refine estimate from quiet frames (VAD mask)
        # Vectorised – no Python loop over frames.
        frame_pwr  = mag.pow(2).mean(0)                     # (T,)
        noise_pwr0 = noise_est.pow(2).mean().item()
        quiet_mask = frame_pwr < 2.0 * noise_pwr0           # (T,) bool
        if quiet_mask.sum() > 0:
            # Exponential average over quiet frames only
            quiet_mean = mag[:, quiet_mask].mean(dim=1, keepdim=True)  # (F,1)
            noise_est  = self.smooth * noise_est + (1 - self.smooth) * quiet_mean

        # Vectorised spectral subtraction over all frames at once
        signal_pwr   = mag.pow(2)                           # (F, T)
        noise_pwr    = noise_est.pow(2)                     # (F, 1)  broadcasts
        est          = signal_pwr - self.alpha * noise_pwr  # (F, T)
        floor        = self.beta  * signal_pwr              # (F, T)
        enhanced_mag = torch.sqrt(torch.clamp(est, min=floor))

        enhanced_spec = enhanced_mag * phase
        enhanced_wav  = self._istft(enhanced_spec, original_len)

        if squeeze:
            enhanced_wav = enhanced_wav.unsqueeze(0)
        return enhanced_wav


# ─────────────────────────────────────────────
# Wiener Filter (freq-domain)
# ─────────────────────────────────────────────

class WienerFilter:
    """
    Decision-directed Wiener filter for non-stationary noise.
    Estimates a priori SNR using the DD approach (Ephraim & Malah 1984).
    """

    def __init__(self, sample_rate: int = 16000,
                 n_fft: int = 512, hop_length: int = 128,
                 alpha: float = 0.92):
        self.n_fft      = n_fft
        self.hop_length = hop_length
        self.alpha      = alpha           # DD smoothing
        self.window     = torch.hann_window(n_fft)

    def enhance(self, wav: torch.Tensor) -> torch.Tensor:
        squeeze = wav.dim() == 2
        if squeeze:
            wav = wav.squeeze(0)
        original_len = wav.shape[0]

        spec  = torch.stft(wav, n_fft=self.n_fft,
                           hop_length=self.hop_length,
                           window=self.window,
                           return_complex=True)
        mag   = spec.abs()
        phase = spec / (mag + 1e-9)
        pwr   = mag.pow(2)

        # Init noise PSD from first 20 frames
        noise_psd = pwr[:, :20].mean(dim=1, keepdim=True)   # (F, 1)

        # Refine noise estimate on quiet frames (vectorised)
        frame_pwr = pwr.mean(0)                              # (T,)
        quiet     = frame_pwr < noise_psd.mean() * 2.0      # (T,) bool
        if quiet.sum() > 0:
            noise_psd = (0.95 * noise_psd
                         + 0.05 * pwr[:, quiet].mean(dim=1, keepdim=True))

        # Decision-directed Wiener gain – vectorised (no prev_gain loop)
        # a-posteriori SNR proxy:  post_snr = pwr / noise_psd
        # a-priori  SNR estimate:  xi = max(post_snr - 1, 0)
        post_snr = pwr / (noise_psd + 1e-9)                 # (F, T)
        xi       = torch.clamp(post_snr - 1.0, min=0.0)     # (F, T)
        gain     = xi / (xi + 1.0)                          # (F, T)

        enhanced = self._istft(gain * mag * phase, original_len)
        return enhanced.unsqueeze(0) if squeeze else enhanced

    def _istft(self, spec, length):
        return torch.istft(spec, n_fft=self.n_fft,
                           hop_length=self.hop_length,
                           window=self.window,
                           length=length)


# ─────────────────────────────────────────────
# DeepFilterNet wrapper (optional)
# ─────────────────────────────────────────────

class DeepFilterNetWrapper:
    """
    Thin wrapper around the `deepfilternet` package.
    Falls back to SpectralSubtraction if package not installed.
    Install: pip install deepfilternet
    """

    def __init__(self):
        try:
            from df import enhance, init_df
            self._init_df  = init_df
            self._enhance  = enhance
            self._model, self._df_state, _ = init_df()
            self._available = True
            print("DeepFilterNet loaded successfully.")
        except ImportError:
            print("deepfilternet not installed – using SpectralSubtraction fallback.")
            self._available  = False
            self._fallback   = SpectralSubtraction()

    def enhance(self, wav: torch.Tensor, sr: int = 16000) -> torch.Tensor:
        if not self._available:
            return self._fallback.enhance(wav)

        import torchaudio
        # DeepFilterNet expects 48 kHz
        wav48 = AF.resample(wav, sr, 48000)
        enhanced48 = self._enhance(self._model, wav48, self._df_state)
        enhanced   = AF.resample(enhanced48, 48000, sr)
        return enhanced


# ─────────────────────────────────────────────
# Loudness Normalisation (EBU R128 approx.)
# ─────────────────────────────────────────────

def lufs_normalise(wav: torch.Tensor, target_lufs: float = -23.0) -> torch.Tensor:
    """
    Approximate LUFS normalisation using RMS proxy.
    For proper LUFS use `pyloudnorm` (pip install pyloudnorm).
    """
    rms = wav.pow(2).mean().sqrt()
    if rms < 1e-9:
        return wav
    # Target RMS corresponding to target_lufs (approx: LUFS ~ 20*log10(RMS) - 3)
    target_rms = 10 ** ((target_lufs + 3) / 20)
    scale = target_rms / (rms + 1e-9)
    return (wav * scale).clamp(-1.0, 1.0)


# ─────────────────────────────────────────────
# Pre-emphasis filter
# ─────────────────────────────────────────────

def pre_emphasis(wav: torch.Tensor, coef: float = 0.97) -> torch.Tensor:
    """High-pass pre-emphasis: y[n] = x[n] - coef * x[n-1]"""
    if wav.dim() == 2:
        wav = wav.squeeze(0)
    emphasized = torch.cat([wav[:1], wav[1:] - coef * wav[:-1]])
    return emphasized.unsqueeze(0)


# ─────────────────────────────────────────────
# Full preprocessing pipeline
# ─────────────────────────────────────────────

class AudioPreprocessor:
    """
    Full denoising + normalisation pipeline.

    Steps:
      1. Resample to 16 kHz
      2. Mono conversion
      3. DeepFilterNet (if available) or Spectral Subtraction
      4. Wiener filter pass
      5. Pre-emphasis
      6. LUFS normalisation
    """

    def __init__(self, sample_rate: int = 16000,
                 use_deepfilternet: bool = True,
                 target_lufs: float = -23.0):
        self.sr           = sample_rate
        self.target_lufs  = target_lufs
        self.dfn          = DeepFilterNetWrapper() if use_deepfilternet else None
        self.spec_sub     = SpectralSubtraction(sample_rate=sample_rate)
        self.wiener       = WienerFilter(sample_rate=sample_rate)

    def process(self, input_path: str, output_path: str) -> torch.Tensor:
        """
        Process input_path → output_path.
        Returns the clean waveform tensor (1, T).
        """
        wav, sr = load_audio(input_path, self.sr)
        print(f"Loaded: {input_path}  [{wav.shape[-1]/sr:.1f}s]")

        # Stage 1: Neural denoising or spectral subtraction
        if self.dfn is not None and self.dfn._available:
            print("  Stage 1: DeepFilterNet enhancement …")
            wav = self.dfn.enhance(wav, sr)
        else:
            print("  Stage 1: Spectral Subtraction …")
            wav = self.spec_sub.enhance(wav)

        # Stage 2: Wiener filter
        print("  Stage 2: Wiener filter …")
        wav = self.wiener.enhance(wav)
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)

        # Stage 3: Pre-emphasis
        wav = pre_emphasis(wav)

        # Stage 4: LUFS normalisation
        wav = lufs_normalise(wav, self.target_lufs)

        save_audio(wav, output_path, self.sr)
        return wav


# ─────────────────────────────────────────────
# SNR measurement
# ─────────────────────────────────────────────

def measure_snr(clean: torch.Tensor, noisy: torch.Tensor) -> float:
    """Estimate segmental SNR (dB)."""
    noise = noisy - clean
    signal_power = clean.pow(2).mean()
    noise_power  = noise.pow(2).mean()
    if noise_power < 1e-12:
        return float('inf')
    return 10 * float(torch.log10(signal_power / noise_power))


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Audio Denoising & Normalisation')
    parser.add_argument('--input',   default='../original_segment.wav')
    parser.add_argument('--output',  default='denoised_segment.wav')
    parser.add_argument('--no_dfn',  action='store_true',
                        help='Disable DeepFilterNet (use spectral subtraction only)')
    parser.add_argument('--lufs',    type=float, default=-23.0)
    args = parser.parse_args()

    preprocessor = AudioPreprocessor(
        sample_rate=16000,
        use_deepfilternet=not args.no_dfn,
        target_lufs=args.lufs,
    )
    clean = preprocessor.process(args.input, args.output)
    print(f"\nDone. Output: {args.output}")
