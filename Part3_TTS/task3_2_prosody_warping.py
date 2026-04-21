"""
Task 3.2: Prosody Warping via Dynamic Time Warping (DTW)
=========================================================
Extracts F0 (fundamental frequency / pitch) and Energy contours from the
professor's lecture, then uses DTW to warp these prosodic features onto
the synthesised LRL speech, preserving the "teaching style".

Pipeline:
  1. F0 extraction   – CREPE (neural) if available, else RAPT via torchaudio
  2. Energy extraction – frame-level RMS energy
  3. DTW alignment    – scipy / custom Sakoe-Chiba DTW
  4. Warp application – PSOLA-inspired pitch shifting + amplitude scaling

DTW Cost Function:
  c(i, j) = |f0_source(i) − f0_target(j)|²  +  λ · |E_source(i) − E_target(j)|²

where λ = 0.3 balances pitch and energy contributions.
"""

import os
import argparse
import numpy as np
import torch
import torchaudio
import torchaudio.transforms as T
import torchaudio.functional as AF
from scipy.spatial.distance import cdist
from scipy.signal import medfilt

# ─────────────────────────────────────────────
# F0 extraction
# ─────────────────────────────────────────────

class F0Extractor:
    """
    Fundamental frequency extractor.

    Backend priority:
      1. CREPE (pip install crepe)  – neural, most accurate
      2. torchaudio PitchShifter / RAPT-based  – built-in fallback
      3. Autocorrelation – pure numpy fallback
    """

    def __init__(self, sample_rate: int = 16000, hop_length: int = 160,
                 fmin: float = 50.0, fmax: float = 500.0):
        self.sr         = sample_rate
        self.hop_length = hop_length
        self.fmin       = fmin
        self.fmax       = fmax
        self._backend   = None

        try:
            import crepe
            self._crepe   = crepe
            self._backend = 'crepe'
            print("F0Extractor: using CREPE")
        except ImportError:
            pass

        if self._backend is None:
            try:
                import parselmouth
                self._parsel  = parselmouth
                self._backend = 'parselmouth'
                print("F0Extractor: using parselmouth (Praat)")
            except ImportError:
                self._backend = 'autocorr'
                print("F0Extractor: using autocorrelation fallback")

    def extract(self, wav: torch.Tensor,
                sr: int = None) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns:
            times:  (T,)   time stamps in seconds
            f0:     (T,)   F0 in Hz (0 = unvoiced)
        """
        if sr is None:
            sr = self.sr
        wav_np = wav.squeeze().cpu().numpy()
        if wav_np.ndim > 1:
            wav_np = wav_np.mean(axis=0)

        if self._backend == 'crepe':
            return self._extract_crepe(wav_np, sr)
        elif self._backend == 'parselmouth':
            return self._extract_parselmouth(wav_np, sr)
        else:
            return self._extract_autocorr(wav_np, sr)

    def _extract_crepe(self, wav_np: np.ndarray, sr: int):
        times, f0, conf, _ = self._crepe.predict(
            wav_np, sr,
            viterbi=True,
            step_size=self.hop_length / sr * 1000,   # ms
        )
        # Zero out low-confidence frames (unvoiced)
        f0[conf < 0.5] = 0.0
        return times, f0

    def _extract_parselmouth(self, wav_np: np.ndarray, sr: int):
        import parselmouth
        snd  = parselmouth.Sound(wav_np, sr)
        pitch = snd.to_pitch(
            time_step=self.hop_length / sr,
            pitch_floor=self.fmin,
            pitch_ceiling=self.fmax,
        )
        times = pitch.xs()
        f0    = np.array([pitch.get_value_at_time(t) or 0.0 for t in times])
        return times, f0

    def _extract_autocorr(self, wav_np: np.ndarray, sr: int):
        """
        Autocorrelation-based pitch tracker (Yin-like simplified).
        Returns frame-level F0 using overlapping windows.
        """
        frame_len = 1024
        hop       = self.hop_length
        n_frames  = (len(wav_np) - frame_len) // hop + 1
        f0_arr    = []
        times_arr = []

        for i in range(n_frames):
            start = i * hop
            frame = wav_np[start: start + frame_len]
            if len(frame) < frame_len:
                break
            f0_arr.append(self._yin_pitch(frame, sr))
            times_arr.append((start + frame_len / 2) / sr)

        f0    = np.array(f0_arr)
        times = np.array(times_arr)
        # Median smoothing
        f0 = medfilt(f0, kernel_size=5)
        return times, f0

    def _yin_pitch(self, frame: np.ndarray, sr: int) -> float:
        """Simplified YIN pitch estimator for a single frame."""
        N     = len(frame)
        tau_min = int(sr / self.fmax)
        tau_max = int(sr / self.fmin)
        tau_max = min(tau_max, N // 2)

        # Difference function
        d = np.array([
            np.sum((frame[:N - tau] - frame[tau:]) ** 2)
            for tau in range(tau_min, tau_max + 1)
        ])

        # CMNDF
        cmndf = np.zeros_like(d)
        cmndf[0] = 1.0
        for tau in range(1, len(d)):
            cmndf[tau] = d[tau] / (np.mean(d[:tau + 1]) + 1e-9) * tau

        # Find first minimum below threshold
        thresh = 0.1
        for tau in range(1, len(cmndf) - 1):
            if cmndf[tau] < thresh and cmndf[tau] < cmndf[tau + 1]:
                period = tau + tau_min
                return float(sr / period)

        # Parabolic interpolation on global minimum
        idx = np.argmin(cmndf)
        if idx > 0:
            return float(sr / (idx + tau_min))
        return 0.0


# ─────────────────────────────────────────────
# Energy extraction
# ─────────────────────────────────────────────

class EnergyExtractor:
    """Frame-level RMS energy extractor."""

    def __init__(self, frame_length: int = 400, hop_length: int = 160):
        self.frame_length = frame_length
        self.hop_length   = hop_length

    def extract(self, wav: torch.Tensor) -> np.ndarray:
        """
        wav: (1, T) or (T,)
        Returns (n_frames,) RMS energy array, log-compressed.
        """
        x = wav.squeeze().cpu().numpy().astype(np.float64)
        n_frames = (len(x) - self.frame_length) // self.hop_length + 1
        energy   = []
        for i in range(n_frames):
            s = i * self.hop_length
            frame = x[s: s + self.frame_length]
            rms   = np.sqrt(np.mean(frame ** 2) + 1e-9)
            energy.append(rms)
        e = np.array(energy)
        return np.log(e + 1e-9)           # log-energy


# ─────────────────────────────────────────────
# DTW alignment
# ─────────────────────────────────────────────

class DTWAligner:
    """
    Dynamic Time Warping with Sakoe-Chiba band constraint.

    Cost:
        c(i,j) = |p_src(i) - p_tgt(j)|² + λ · |e_src(i) - e_tgt(j)|²

    Returns the optimal warping path (idx_src, idx_tgt).
    """

    def __init__(self, energy_lambda: float = 0.3,
                 sakoe_chiba_r: float = 0.1):
        self.lam = energy_lambda
        self.r   = sakoe_chiba_r     # band width as fraction of sequence length

    def align(self, f0_src: np.ndarray, f0_tgt: np.ndarray,
              e_src: np.ndarray,  e_tgt: np.ndarray
              ) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns (path_src, path_tgt) index arrays of the warping path.
        """
        # Align lengths for energy vs. f0 arrays
        n = min(len(f0_src), len(e_src))
        m = min(len(f0_tgt), len(e_tgt))
        f0_src, e_src = f0_src[:n], e_src[:n]
        f0_tgt, e_tgt = f0_tgt[:m], e_tgt[:m]

        # Normalise to [0, 1]
        def _norm(x):
            lo, hi = x.min(), x.max()
            return (x - lo) / (hi - lo + 1e-9)

        f0_s = _norm(f0_src)
        f0_t = _norm(f0_tgt)
        e_s  = _norm(e_src)
        e_t  = _norm(e_tgt)

        # Build combined feature vectors
        src_feat = np.stack([f0_s, e_s], axis=1)   # (n, 2)
        tgt_feat = np.stack([f0_t, e_t], axis=1)   # (m, 2)

        # Weighted Euclidean distance (wminkowski removed in scipy 1.8)
        # Equivalent: scale each feature by sqrt(weight) then use L2
        weights    = np.array([1.0, self.lam])
        src_scaled = src_feat * np.sqrt(weights)
        tgt_scaled = tgt_feat * np.sqrt(weights)
        dist_mat   = cdist(src_scaled, tgt_scaled, metric='euclidean')  # (n, m)

        # Sakoe-Chiba DTW
        path_src, path_tgt = self._dtw_sc(dist_mat)
        return path_src, path_tgt

    @staticmethod
    def _dtw_sc(dist_mat: np.ndarray,
                r_frac: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
        n, m   = dist_mat.shape
        r      = max(1, int(min(n, m) * r_frac))
        INF    = float('inf')
        D      = np.full((n + 1, m + 1), INF)
        D[0, 0] = 0.0

        for i in range(1, n + 1):
            j_lo = max(1, i - r)
            j_hi = min(m, i + r) + 1
            for j in range(j_lo, j_hi):
                cost     = dist_mat[i - 1, j - 1]
                D[i, j]  = cost + min(D[i-1, j], D[i, j-1], D[i-1, j-1])

        # Back-track
        i, j = n, m
        path_src, path_tgt = [], []
        while i > 0 and j > 0:
            path_src.append(i - 1)
            path_tgt.append(j - 1)
            choices = [(D[i-1, j-1], i-1, j-1),
                       (D[i-1, j],   i-1, j),
                       (D[i,   j-1], i,   j-1)]
            _, i, j = min(choices, key=lambda x: x[0])
        path_src.reverse()
        path_tgt.reverse()
        return np.array(path_src), np.array(path_tgt)


# ─────────────────────────────────────────────
# Prosody warping (apply DTW path to synthesised audio)
# ─────────────────────────────────────────────

class ProsodyWarper:
    """
    Given:
      - source_audio:    professor's lecture (original prosody reference)
      - synth_audio:     flat-prosody TTS output
    Warps the synthesised audio so its pitch/energy contour matches the source.

    Implementation:
      1. Extract F0 and energy from both signals.
      2. Compute DTW alignment.
      3. Apply frame-level pitch shifting (via resampling) and
         amplitude scaling to synth_audio.
    """

    def __init__(self, sample_rate: int = 22050, hop_length: int = 256):
        self.sr         = sample_rate
        self.hop_length = hop_length
        self.f0_ext     = F0Extractor(sample_rate=sample_rate,
                                      hop_length=hop_length)
        self.e_ext      = EnergyExtractor(frame_length=hop_length * 2,
                                          hop_length=hop_length)
        self.dtw        = DTWAligner()

    def _load(self, path: str) -> tuple[torch.Tensor, int]:
        import soundfile as sf
        data, sr = sf.read(path, dtype='float32', always_2d=True)
        wav = torch.from_numpy(data.T)
        if wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)
        if sr != self.sr:
            wav = AF.resample(wav, sr, self.sr)
        return wav, self.sr

    def warp(self, source_path: str, synth_path: str,
             output_path: str = 'warped_output.wav') -> torch.Tensor:
        """
        Apply prosody warping and save result.

        Args:
            source_path: Path to professor's reference audio.
            synth_path:  Path to flat-prosody TTS output.
            output_path: Where to save the warped audio.

        Returns:
            Warped waveform tensor (1, T).
        """
        print(f"Loading source: {source_path}")
        src_wav, _ = self._load(source_path)
        # Limit source to first 60 s to keep DTW matrix in memory
        max_src_samples = 60 * self.sr
        if src_wav.shape[-1] > max_src_samples:
            src_wav = src_wav[..., :max_src_samples]
            print(f"  Source trimmed to 60 s for DTW alignment.")
        print(f"Loading synth:  {synth_path}")
        syn_wav, _ = self._load(synth_path)

        # Extract prosodic features
        print("Extracting F0 and energy ...")
        _, f0_src   = self.f0_ext.extract(src_wav)
        _, f0_syn   = self.f0_ext.extract(syn_wav)
        e_src       = self.e_ext.extract(src_wav)
        e_syn       = self.e_ext.extract(syn_wav)

        # DTW alignment
        print("Computing DTW alignment …")
        path_src, path_syn = self.dtw.align(f0_src, f0_syn, e_src, e_syn)

        # Build per-frame pitch ratio and energy scale
        pitch_ratios = self._compute_pitch_ratios(f0_src, f0_syn,
                                                   path_src, path_syn)
        energy_scales = self._compute_energy_scales(e_src, e_syn,
                                                     path_src, path_syn)

        # Apply frame-by-frame warp
        print("Applying prosody warp …")
        warped = self._apply_warp(syn_wav, pitch_ratios, energy_scales)

        import soundfile as _sf
        _sf.write(output_path, warped.squeeze(0).cpu().numpy(), self.sr, subtype='PCM_16')
        print(f"Saved warped audio → {output_path}")
        return warped

    def _compute_pitch_ratios(self, f0_src, f0_syn,
                               path_src, path_syn) -> np.ndarray:
        """Per-frame pitch ratio: f0_src[aligned] / f0_syn[original]."""
        n_frames   = len(f0_syn)
        ratios     = np.ones(n_frames)
        # Build mapping: syn frame → src frame
        syn_to_src = {}
        for ps, pt in zip(path_src, path_syn):
            if pt not in syn_to_src:
                syn_to_src[pt] = ps
        for j in range(n_frames):
            if j in syn_to_src:
                i        = syn_to_src[j]
                f0_s     = f0_src[i]  if i < len(f0_src) else 0.0
                f0_t     = f0_syn[j]  if j < len(f0_syn) else 0.0
                if f0_s > 50 and f0_t > 50:
                    ratios[j] = f0_s / f0_t
        # Smooth ratios
        ratios = medfilt(ratios, kernel_size=5)
        ratios = np.clip(ratios, 0.5, 2.0)    # avoid extreme shifts
        return ratios

    def _compute_energy_scales(self, e_src, e_syn,
                                path_src, path_syn) -> np.ndarray:
        """Per-frame amplitude scale: exp(e_src[aligned] - e_syn[orig])."""
        n_frames  = len(e_syn)
        scales    = np.ones(n_frames)
        syn_to_src = {}
        for ps, pt in zip(path_src, path_syn):
            if pt not in syn_to_src:
                syn_to_src[pt] = ps
        for j in range(n_frames):
            if j in syn_to_src:
                i       = syn_to_src[j]
                e_s     = e_src[i] if i < len(e_src) else 0.0
                e_t     = e_syn[j] if j < len(e_syn) else 0.0
                scales[j] = np.exp(e_s - e_t)
        scales = np.clip(scales, 0.1, 10.0)
        return scales

    def _apply_warp(self, syn_wav: torch.Tensor,
                    pitch_ratios: np.ndarray,
                    energy_scales: np.ndarray) -> torch.Tensor:
        """
        Frame-level pitch shift (via resampling) + amplitude scaling.

        For each frame we:
          1. Scale amplitude by energy_scales[i].
          2. Pitch-shift by resampling the frame at rate pitch_ratios[i]
             then resampling back to original length (PSOLA-like).
        """
        wav_np = syn_wav.squeeze().cpu().numpy()
        hop    = self.hop_length
        n_out  = []

        for i in range(len(pitch_ratios)):
            start = i * hop
            end   = start + hop * 2           # 2× overlap
            frame = wav_np[start: end]
            if len(frame) == 0:
                break

            # Amplitude scaling
            frame = frame * energy_scales[i]

            # Pitch shift via resampling
            ratio = pitch_ratios[i]
            if abs(ratio - 1.0) > 0.01 and len(frame) > 10:
                new_len = max(1, int(len(frame) / ratio))
                t_old   = np.linspace(0, 1, len(frame))
                t_new   = np.linspace(0, 1, new_len)
                frame   = np.interp(t_old, t_new,
                                    np.interp(t_new, t_old, frame))

            n_out.append(frame[:hop])          # take only one hop worth

        if not n_out:
            return syn_wav

        result = np.concatenate(n_out)
        # Pad/trim to original length
        orig_len = wav_np.shape[0]
        if len(result) < orig_len:
            result = np.pad(result, (0, orig_len - len(result)))
        else:
            result = result[:orig_len]

        # Peak normalise
        peak = np.abs(result).max()
        if peak > 0:
            result = result / peak * 0.95

        return torch.from_numpy(result.astype(np.float32)).unsqueeze(0)


# ─────────────────────────────────────────────
# Prosody feature visualisation helper
# ─────────────────────────────────────────────

def save_prosody_comparison(source_path: str, synth_path: str,
                             warped_path: str,
                             fig_path: str = 'prosody_comparison.png'):
    """Generate a 3-panel F0 comparison plot."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        sr = 22050
        ext = F0Extractor(sample_rate=sr)

        def load(p):
            import soundfile as _sf
            _d, _s = _sf.read(p, dtype='float32', always_2d=True)
            w = torch.from_numpy(_d.T)
            if w.shape[0] > 1: w = w.mean(0, keepdim=True)
            if _s != sr: w = AF.resample(w, _s, sr)
            return w

        _, f0_src    = ext.extract(load(source_path))
        _, f0_syn    = ext.extract(load(synth_path))
        _, f0_warped = ext.extract(load(warped_path))

        fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=False)
        for ax, f0, title in zip(axes,
                                  [f0_src, f0_syn, f0_warped],
                                  ['Source (Professor)', 'Synthesised (Flat)',
                                   'Warped (DTW)']):
            voiced = f0 > 50
            t = np.arange(len(f0)) * 0.01
            ax.plot(t[voiced], f0[voiced], '.', ms=1)
            ax.set_title(title)
            ax.set_ylabel('F0 (Hz)')
        axes[-1].set_xlabel('Time (s)')
        plt.tight_layout()
        plt.savefig(fig_path, dpi=150)
        print(f"Prosody comparison saved → {fig_path}")
    except ImportError:
        print("matplotlib not installed; skipping prosody plot.")


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='DTW Prosody Warping')
    parser.add_argument('--source',  default='../original_segment.wav',
                        help='Professor reference audio')
    parser.add_argument('--synth',   default='raw_synthesis.wav',
                        help='Flat-prosody TTS output')
    parser.add_argument('--output',  default='warped_output.wav')
    parser.add_argument('--plot',    default='prosody_comparison.png')
    parser.add_argument('--sr',      type=int, default=22050)
    args = parser.parse_args()

    warper = ProsodyWarper(sample_rate=args.sr)
    warper.warp(args.source, args.synth, args.output)
    save_prosody_comparison(args.source, args.synth, args.output, args.plot)
