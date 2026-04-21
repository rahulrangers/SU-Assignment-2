"""
Task 4.2: Adversarial Noise Injection (FGSM)
=============================================
Goal: Find the minimum perturbation ε such that the LID system
      (Task 1.1) misclassifies a Hindi frame as English,
      while keeping SNR > 40 dB (inaudible to humans).

Method: Fast Gradient Sign Method (FGSM)
        δ = ε · sign(∇_x L(f(x), y_target))

where:
  x        = input audio (5-second Hindi segment)
  y_target = 0 (English)  ← we want the model to output "English" for Hindi
  L        = cross-entropy loss
  f        = LID model (MultiHeadLIDModel from Task 1.1)
  ε        = perturbation magnitude (we sweep from 1e-5 to 1e-2)

SNR constraint:
  SNR_dB = 10 · log10(||x||² / ||δ||²) > 40 dB
  → ||δ||² < ||x||² / 10^4
  → ε < ||x||_rms / 100

We report: the minimum ε at which the LID flips prediction,
           the actual SNR at that ε, and the adversarial audio clip.
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.functional as AF
import sys

# Import LID model
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'Part1_STT'))
from task1_1_lid import MultiHeadLIDModel, LogMelFeatureExtractor


# ─────────────────────────────────────────────
# SNR helpers
# ─────────────────────────────────────────────

def compute_snr_db(signal: torch.Tensor, noise: torch.Tensor) -> float:
    """
    SNR = 10 · log10(E[signal²] / E[noise²])
    """
    sig_power   = signal.pow(2).mean().item()
    noise_power = noise.pow(2).mean().item()
    if noise_power < 1e-20:
        return float('inf')
    return 10.0 * np.log10(sig_power / noise_power)


def max_epsilon_for_snr(wav: torch.Tensor, min_snr_db: float = 40.0) -> float:
    """
    Compute the maximum ε such that FGSM perturbation keeps SNR ≥ min_snr_db.

    For FGSM: noise = ε · sign(grad), ||noise||_rms ≈ ε
    SNR = 10 log10(||x||_rms² / ε²) ≥ min_snr_db
    → ε ≤ ||x||_rms / 10^(min_snr_db/20)
    """
    rms = wav.pow(2).mean().sqrt().item()
    return rms / (10 ** (min_snr_db / 20.0))


# ─────────────────────────────────────────────
# FGSM attack
# ─────────────────────────────────────────────

class FGSMAttack:
    """
    Fast Gradient Sign Method for adversarial perturbation of LID.

    Targeted attack: flip prediction from Hindi → English.
    Subject to SNR > 40 dB constraint.
    """

    TARGET_CLASS = 0    # English (we want Hindi frames to be classified as English)
    HINDI_CLASS  = 1

    def __init__(self, model: MultiHeadLIDModel,
                 sample_rate: int = 16000,
                 min_snr_db: float = 40.0):
        self.model      = model
        self.sr         = sample_rate
        self.min_snr_db = min_snr_db
        self.device     = next(model.parameters()).device

    def _frame_loss(self, wav: torch.Tensor, target: int) -> torch.Tensor:
        """
        Forward pass + cross-entropy loss averaged over all frames.
        wav: (1, T) with requires_grad=True
        """
        logits  = self.model(wav)                # (1, T, 2)
        T_frame = logits.shape[1]
        labels  = torch.full((1, T_frame), target,
                              dtype=torch.long, device=self.device)
        loss = F.cross_entropy(logits.reshape(-1, 2), labels.reshape(-1))
        return loss

    def attack_single(self, wav: torch.Tensor,
                       epsilon: float) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply one FGSM step.

        Args:
            wav:     (1, T) clean Hindi audio
            epsilon: perturbation magnitude

        Returns:
            adv_wav:     (1, T) adversarial audio
            perturbation: (1, T) noise added
        """
        wav_adv = wav.clone().detach().requires_grad_(True).to(self.device)

        loss = self._frame_loss(wav_adv, self.TARGET_CLASS)
        loss.backward()

        grad_sign    = wav_adv.grad.sign()        # (1, T)
        perturbation = epsilon * grad_sign
        adv_wav      = (wav_adv + perturbation).detach()

        # Clip to valid audio range
        adv_wav = adv_wav.clamp(-1.0, 1.0)
        return adv_wav, perturbation.detach()

    def find_minimum_epsilon(self, wav: torch.Tensor,
                              eps_min: float = 1e-5,
                              eps_max: float = 1e-1,
                              n_steps: int = 30,
                              output_dir: str = '.') -> dict:
        """
        Binary search for the minimum ε that flips the LID prediction
        while maintaining SNR > 40 dB.

        Returns a results dict with:
          epsilon_min:   smallest ε causing flip
          snr_db:        SNR at that ε
          success:       True if flip achieved within SNR constraint
          flip_rate:     fraction of frames that flipped
        """
        self.model.eval()
        wav = wav.to(self.device)

        # SNR constraint
        max_eps = max_epsilon_for_snr(wav, self.min_snr_db)
        eps_max = min(eps_max, max_eps)
        print(f"SNR constraint:  max ε = {max_eps:.6f}  (SNR > {self.min_snr_db} dB)")

        # Check original prediction
        with torch.no_grad():
            orig_logits = self.model(wav)                   # (1, T, 2)
            orig_preds  = orig_logits.argmax(-1).squeeze()  # (T,)
            n_hindi     = (orig_preds == self.HINDI_CLASS).sum().item()
            n_total     = orig_preds.shape[0]

        print(f"Original:  Hindi frames = {n_hindi}/{n_total} ({100*n_hindi/n_total:.1f}%)")

        # Determine attack direction
        if n_hindi == 0:
            # Reverse attack: try to make English frames look like Hindi
            n_english = (orig_preds == self.TARGET_CLASS).sum().item()
            print(f"No Hindi frames detected – attempting reverse attack "
                  f"(English -> Hindi). English frames: {n_english}/{n_total}")
            if n_english == 0:
                print("No classifiable frames found.")
                result = {'success': False, 'reason': 'no_classifiable_frames',
                          'epsilon_min': None, 'snr_db': None, 'flip_rate': 0.0,
                          'attack_direction': 'none',
                          'max_allowed_eps': float(max_eps),
                          'snr_constraint_db': self.min_snr_db}
                result_path = os.path.join(output_dir, 'adversarial_results.json')
                with open(result_path, 'w') as f:
                    json.dump(result, f, indent=2)
                return result
            attack_source = self.TARGET_CLASS   # English frames we want to flip
            attack_target = self.HINDI_CLASS    # flip to Hindi
            n_source      = n_english
            direction_str = 'english->hindi (reverse)'
        else:
            attack_source = self.HINDI_CLASS    # Hindi frames we want to flip
            attack_target = self.TARGET_CLASS   # flip to English
            n_source      = n_hindi
            direction_str = 'hindi->english (standard)'

        print(f"Attack direction: {direction_str}")

        # Binary search on ε
        lo, hi = eps_min, eps_max
        best_eps       = None
        best_snr       = None
        best_flip_rate = None
        best_result    = None

        results_log = []

        for step in range(n_steps):
            eps = (lo + hi) / 2.0

            # Always perturb toward attack_target class
            wav_adv = wav.clone().detach().requires_grad_(True).to(self.device)
            loss = self._frame_loss(wav_adv, attack_target)
            loss.backward()
            grad_sign    = wav_adv.grad.sign()
            perturbation = (eps * grad_sign).detach()
            adv_wav      = (wav_adv.detach() + perturbation).clamp(-1.0, 1.0)

            # Measure SNR
            snr = compute_snr_db(wav, perturbation)

            # Measure prediction change
            with torch.no_grad():
                adv_logits = self.model(adv_wav)
                adv_preds  = adv_logits.argmax(-1).squeeze()
                n_flipped  = (
                    (orig_preds == attack_source) &
                    (adv_preds  == attack_target)
                ).sum().item()
                flip_rate = n_flipped / max(n_source, 1)

            results_log.append({
                'step':      step,
                'epsilon':   eps,
                'snr_db':    snr,
                'flip_rate': flip_rate,
                'success':   flip_rate > 0.5,
            })

            print(f"  Step {step+1:02d}: ε={eps:.2e}  SNR={snr:.1f}dB  "
                  f"flip={flip_rate*100:.1f}%  ({'✓' if flip_rate>0.5 else '✗'})")

            if flip_rate > 0.5:
                best_eps       = eps
                best_snr       = snr
                best_flip_rate = flip_rate
                best_result    = adv_wav.clone()
                hi = eps          # try smaller ε
            else:
                lo = eps          # need larger ε

        # Save results
        summary = {
            'epsilon_min':       best_eps,
            'snr_db':            best_snr,
            'success':           best_eps is not None,
            'flip_rate':         best_flip_rate if best_flip_rate is not None else 0.0,
            'snr_constraint_db': self.min_snr_db,
            'max_allowed_eps':   float(max_eps),
            'attack_direction':  direction_str,
            'search_log':        results_log,
        }

        result_path = os.path.join(output_dir, 'adversarial_results.json')
        with open(result_path, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"\nResults saved → {result_path}")

        if best_result is not None:
            import soundfile as _sf
            adv_path = os.path.join(output_dir, 'adversarial_audio.wav')
            _sf.write(adv_path, best_result.squeeze(0).cpu().numpy(), self.sr, subtype='PCM_16')
            print(f"Adversarial audio saved → {adv_path}")

        if best_eps is not None:
            print(f"\n{'='*50}")
            print(f"MINIMUM ε for LID flip: {best_eps:.6f}")
            print(f"Achieved SNR:           {best_snr:.2f} dB  (target > {self.min_snr_db} dB)")
            print(f"Constraint satisfied:   {'YES' if best_snr > self.min_snr_db else 'NO'}")
        else:
            print(f"\nFailed to flip LID within SNR constraint.")

        return summary


# ─────────────────────────────────────────────
# PGD attack (stronger baseline for comparison)
# ─────────────────────────────────────────────

class PGDAttack:
    """
    Projected Gradient Descent (multi-step FGSM).
    Provides a stronger bound on minimum ε.
    """

    TARGET_CLASS = 0

    def __init__(self, model: MultiHeadLIDModel,
                 sample_rate: int = 16000):
        self.model  = model
        self.sr     = sample_rate
        self.device = next(model.parameters()).device

    def attack(self, wav: torch.Tensor,
               epsilon: float,
               alpha: float = None,
               n_iter: int = 20) -> torch.Tensor:
        """
        PGD attack with ℓ∞ ball of radius epsilon.
        alpha = step size (default: epsilon / 4)
        """
        if alpha is None:
            alpha = epsilon / 4.0

        wav   = wav.to(self.device)
        adv   = wav.clone().detach()
        orig  = wav.clone().detach()

        for i in range(n_iter):
            adv.requires_grad_(True)
            logits = self.model(adv)
            T_frame = logits.shape[1]
            labels  = torch.full((1, T_frame), self.TARGET_CLASS,
                                  dtype=torch.long, device=self.device)
            loss = F.cross_entropy(logits.reshape(-1, 2), labels.reshape(-1))
            loss.backward()

            with torch.no_grad():
                grad_sign = adv.grad.sign()
                adv       = adv + alpha * grad_sign
                # Project back into ε-ball
                delta     = (adv - orig).clamp(-epsilon, epsilon)
                adv       = (orig + delta).clamp(-1.0, 1.0).detach()

        return adv


# ─────────────────────────────────────────────
# Segment extraction helper
# ─────────────────────────────────────────────

def extract_hindi_segment(audio_path: str,
                           lid_json: str = None,
                           seg_duration: float = 5.0,
                           sample_rate: int = 16000) -> torch.Tensor:
    """
    Extract a 5-second Hindi segment from the lecture.
    Uses LID timestamps if available, otherwise takes a middle segment.
    """
    import soundfile as _sf
    _data, sr = _sf.read(audio_path, dtype='float32', always_2d=True)
    wav = torch.from_numpy(_data.T)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != sample_rate:
        wav = AF.resample(wav, sr, sample_rate)
    wav = wav.squeeze(0)

    seg_samples = int(seg_duration * sample_rate)

    if lid_json and os.path.exists(lid_json):
        with open(lid_json) as f:
            timestamps = json.load(f)
        # Find first Hindi segment ≥ seg_duration seconds
        for start_s, end_s, lang in timestamps:
            if lang == 'hindi' and (end_s - start_s) >= seg_duration:
                start_samp = int(start_s * sample_rate)
                return wav[start_samp: start_samp + seg_samples].unsqueeze(0)

    # Fallback: use middle of audio
    mid = wav.shape[0] // 2
    start = max(0, mid - seg_samples // 2)
    return wav[start: start + seg_samples].unsqueeze(0)


# ─────────────────────────────────────────────
# Frequency-domain perturbation analysis
# ─────────────────────────────────────────────

def analyse_perturbation_spectrum(wav: torch.Tensor,
                                   adv_wav: torch.Tensor,
                                   sample_rate: int = 16000,
                                   save_fig: str = 'perturbation_spectrum.png'):
    """
    Plot the spectrum of the perturbation to verify it's broadband / inaudible.
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        noise = (adv_wav - wav).squeeze().cpu().numpy()
        orig  = wav.squeeze().cpu().numpy()

        N = len(orig)
        freqs = np.fft.rfftfreq(N, 1.0 / sample_rate)
        spec_orig  = np.abs(np.fft.rfft(orig))
        spec_noise = np.abs(np.fft.rfft(noise))

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))
        ax1.semilogy(freqs[:len(freqs)//2], spec_orig[:len(freqs)//2])
        ax1.set_title('Original Signal Spectrum')
        ax1.set_ylabel('Magnitude')

        ax2.semilogy(freqs[:len(freqs)//2], spec_noise[:len(freqs)//2],
                     color='red', alpha=0.7)
        ax2.set_title('Adversarial Perturbation Spectrum')
        ax2.set_ylabel('Magnitude')
        ax2.set_xlabel('Frequency (Hz)')

        plt.tight_layout()
        plt.savefig(save_fig, dpi=150)
        print(f"Spectrum plot saved → {save_fig}")
    except ImportError:
        print("matplotlib not available; skipping spectrum plot.")


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='FGSM Adversarial Attack on LID System')
    parser.add_argument('--audio',     default='../original_segment.wav',
                        help='Input lecture audio')
    parser.add_argument('--lid_json',  default='../Part1_STT/lid_timestamps.json',
                        help='LID timestamps from Task 1.1')
    parser.add_argument('--lid_model', default='../Part1_STT/lid_model.pt',
                        help='Trained LID model weights')
    parser.add_argument('--output_dir', default='.')
    parser.add_argument('--eps_min',   type=float, default=1e-5)
    parser.add_argument('--eps_max',   type=float, default=1e-1)
    parser.add_argument('--n_steps',   type=int,   default=30,
                        help='Binary search steps')
    parser.add_argument('--snr_target', type=float, default=40.0,
                        help='Minimum SNR (dB) constraint')
    parser.add_argument('--method',    choices=['fgsm', 'pgd'], default='fgsm')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load LID model
    lid_model = MultiHeadLIDModel().to(device)
    if os.path.exists(args.lid_model):
        lid_model.load_state_dict(
            torch.load(args.lid_model, map_location=device))
        print(f"Loaded LID model: {args.lid_model}")
    else:
        print(f"WARNING: LID model not found at {args.lid_model}")
    lid_model.eval()

    # Extract Hindi segment
    print("\nExtracting 5-second Hindi segment …")
    segment = extract_hindi_segment(
        args.audio, args.lid_json,
        seg_duration=5.0, sample_rate=16000)
    print(f"Segment shape: {segment.shape}")

    os.makedirs(args.output_dir, exist_ok=True)

    # Save clean segment
    clean_path = os.path.join(args.output_dir, 'clean_hindi_segment.wav')
    import soundfile as _sf
    _sf.write(clean_path, segment.squeeze(0).cpu().numpy(), 16000, subtype='PCM_16')
    print(f"Clean segment saved → {clean_path}")

    if args.method == 'fgsm':
        # FGSM binary search
        attacker = FGSMAttack(lid_model,
                               sample_rate=16000,
                               min_snr_db=args.snr_target)
        results = attacker.find_minimum_epsilon(
            segment,
            eps_min=args.eps_min,
            eps_max=args.eps_max,
            n_steps=args.n_steps,
            output_dir=args.output_dir,
        )

        # Spectrum analysis at optimal epsilon
        if results.get('success') and results.get('epsilon_min') is not None:
            adv_wav, pert = attacker.attack_single(segment, results['epsilon_min'])
            analyse_perturbation_spectrum(
                segment, adv_wav,
                save_fig=os.path.join(args.output_dir, 'perturbation_spectrum.png'))

    else:
        # PGD demo at fixed epsilon
        pgd = PGDAttack(lid_model)
        eps = max_epsilon_for_snr(segment, args.snr_target)
        print(f"\nPGD attack at ε={eps:.6f} (SNR={args.snr_target}dB constraint) …")
        adv = pgd.attack(segment, epsilon=eps, n_iter=20)
        snr = compute_snr_db(segment, adv - segment)
        print(f"SNR after PGD: {snr:.2f} dB")

        import soundfile as _sf
        adv_path = os.path.join(args.output_dir, 'pgd_adversarial.wav')
        _sf.write(adv_path, adv.squeeze(0).cpu().numpy(), 16000, subtype='PCM_16')
        print(f"PGD adversarial saved → {adv_path}")
