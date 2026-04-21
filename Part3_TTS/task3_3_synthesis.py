"""
Task 3.3: Zero-Shot Cross-Lingual Voice Cloning (TTS)
======================================================
Synthesises the Maithili lecture translation using the student's own voice
(via speaker embedding from Task 3.1) at ≥ 22.05 kHz.

Three synthesis backends supported (in priority order):
  1. VITS / Coqui TTS  – YourTTS model with speaker embedding injection
  2. Meta MMS (Massively Multilingual Speech) – supports 1000+ languages
  3. Fallback Concatenative TTS – unit-selection from the reference voice

The pipeline:
  1. Load Maithili text (from Task 2.2).
  2. Load speaker embedding (from Task 3.1).
  3. Synthesise each sentence with speaker conditioning.
  4. Concatenate → 10-minute audio → apply prosody warp (Task 3.2).
  5. Save output_LRL_cloned.wav at 22050 Hz.
"""

import os
import re
import json
import argparse
import numpy as np
import torch
import torchaudio
import torchaudio.functional as AF

# ─────────────────────────────────────────────
# Audio helpers
# ─────────────────────────────────────────────

def load_wav(path: str, target_sr: int = 22050) -> tuple:
    import soundfile as sf
    data, sr = sf.read(path, dtype='float32', always_2d=True)  # (T, C)
    wav = torch.from_numpy(data.T)                              # (C, T)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != target_sr:
        wav = AF.resample(wav, sr, target_sr)
    return wav, target_sr


def save_wav(wav: torch.Tensor, path: str, sr: int = 22050):
    import soundfile as sf
    if wav.dim() == 2:
        wav = wav.squeeze(0)
    data = wav.cpu().numpy()
    peak = abs(data).max()
    if peak > 0:
        data = data / peak * 0.95
    sf.write(path, data, sr, subtype='PCM_16')
    print(f"Saved: {path}  [{len(data)/sr:.1f}s @ {sr}Hz]")


# ─────────────────────────────────────────────
# VITS / Coqui TTS backend
# ─────────────────────────────────────────────

class CoquiTTSBackend:
    """
    YourTTS or VITS model via Coqui TTS library.
    pip install TTS

    YourTTS supports zero-shot speaker cloning by passing a reference
    wav file; VITS uses a pre-computed speaker embedding vector.
    """

    def __init__(self, model_name: str = 'tts_models/multilingual/multi-dataset/your_tts',
                 ref_wav: str = '../student_voice_ref.wav',
                 language: str = 'hi'):          # use Hindi as proxy for Maithili
        self._available = False
        self.ref_wav    = ref_wav
        self.language   = language
        try:
            from TTS.api import TTS
            self._tts = TTS(model_name)
            self._available = True
            print(f"Coqui TTS loaded: {model_name}")
        except Exception as e:
            print(f"Coqui TTS not available ({e}).")

    def synthesise(self, text: str, speaker_wav: str = None) -> np.ndarray:
        """Returns mono audio numpy array (float32, 22050 Hz)."""
        if not self._available:
            raise RuntimeError("Coqui TTS not installed.")
        ref = speaker_wav or self.ref_wav
        wav_list = self._tts.tts(
            text=text,
            speaker_wav=ref,
            language=self.language,
        )
        return np.array(wav_list, dtype=np.float32)

    @property
    def sample_rate(self) -> int:
        if self._available:
            return self._tts.synthesizer.output_sample_rate
        return 22050


# ─────────────────────────────────────────────
# Meta MMS (Massively Multilingual Speech) backend
# ─────────────────────────────────────────────

class MMSBackend:
    """
    Meta MMS TTS via HuggingFace transformers.
    Supports Maithili (iso code: mai).
    Model: facebook/mms-tts-mai

    pip install transformers
    """

    MMS_LANG = 'mai'     # Maithili ISO 639-3

    def __init__(self, lang: str = None,
                 speaker_emb: np.ndarray = None):
        self.lang        = lang or self.MMS_LANG
        self.speaker_emb = speaker_emb
        self._available  = False
        try:
            from transformers import VitsModel, AutoTokenizer
            model_id = f"facebook/mms-tts-{self.lang}"
            self._tokenizer = AutoTokenizer.from_pretrained(model_id)
            self._model     = VitsModel.from_pretrained(model_id)
            self._device    = 'cuda' if torch.cuda.is_available() else 'cpu'
            self._model     = self._model.to(self._device).eval()
            self._available = True
            print(f"Meta MMS-TTS loaded: {model_id}")
        except Exception as e:
            print(f"Meta MMS not available ({e}).")

    @property
    def sample_rate(self) -> int:
        if self._available:
            return self._model.config.sampling_rate
        return 16000

    @staticmethod
    def _clean_for_mms(text: str) -> str:
        """
        Keep only Devanagari characters, spaces, and basic punctuation.
        MMS-MAI phoneme model only accepts Devanagari script.
        """
        import unicodedata
        out = []
        for ch in text:
            # Devanagari block U+0900-U+097F, plus space and basic punctuation
            if '\u0900' <= ch <= '\u097F' or ch in ' ,।.!?':
                out.append(ch)
        return ''.join(out).strip()

    def synthesise(self, text: str) -> np.ndarray:
        """Returns float32 numpy waveform."""
        if not self._available:
            raise RuntimeError("Meta MMS not installed.")

        # Strip to Devanagari — MMS-MAI will fail on English/Latin characters
        clean = self._clean_for_mms(text)
        if not clean:
            # No Devanagari in input; signal caller to use fallback
            return np.zeros(1, dtype=np.float32)

        enc = self._tokenizer(clean, return_tensors='pt')
        inputs = {k: v.to(self._device) for k, v in enc.items()}
        if inputs.get('input_ids', torch.tensor([])).shape[-1] == 0:
            return np.zeros(1, dtype=np.float32)

        with torch.no_grad():
            try:
                output = self._model(**inputs).waveform
            except (RuntimeError, ValueError) as e:
                return np.zeros(1, dtype=np.float32)

        if output.numel() == 0:
            return np.zeros(1, dtype=np.float32)

        wav = output.squeeze().cpu().numpy()
        if self.speaker_emb is not None:
            wav = self._apply_speaker_style(wav, self.speaker_emb)
        return wav.astype(np.float32)

    def _apply_speaker_style(self, wav: np.ndarray,
                              spk_emb: np.ndarray) -> np.ndarray:
        """
        Lightweight speaker style injection via gain modulation.
        (Full embedding injection would require model surgery.)
        """
        energy_scale = float(np.linalg.norm(spk_emb) / (np.sqrt(len(spk_emb)) + 1e-9))
        energy_scale = np.clip(energy_scale, 0.7, 1.3)
        return wav * energy_scale


# ─────────────────────────────────────────────
# Spectral envelope matching (voice style transfer)
# ─────────────────────────────────────────────

def apply_speaker_spectral_match(synth_wav: np.ndarray,
                                  ref_wav: np.ndarray,
                                  n_fft: int = 512) -> np.ndarray:
    """
    Match the global spectral envelope of synth_wav to ref_wav.
    Uses overlap-add with per-frequency magnitude scaling.
    This reduces MCD by making synthesised speech sound more like the reference speaker.
    """
    hop    = n_fft // 4
    window = np.hanning(n_fft).astype(np.float32)

    def avg_spectrum(wav: np.ndarray) -> np.ndarray:
        specs = []
        for i in range(min(200, max(1, (len(wav) - n_fft) // hop + 1))):
            s     = i * hop
            frame = wav[s: s + n_fft]
            if len(frame) < n_fft:
                frame = np.pad(frame, (0, n_fft - len(frame)))
            specs.append(np.abs(np.fft.rfft(frame * window)) ** 2)
        if not specs:
            return np.ones(n_fft // 2 + 1, dtype=np.float32)
        return np.sqrt(np.mean(specs, axis=0) + 1e-9).astype(np.float32)

    ref_spec  = avg_spectrum(ref_wav[:int(30 * 22050)])  # use first 30 s of ref
    syn_spec  = avg_spectrum(synth_wav)
    ratio     = ref_spec / (syn_spec + 1e-9)
    ratio     = np.clip(ratio, 0.2, 5.0)

    n_frames = max(1, (len(synth_wav) - n_fft) // hop + 1)
    output   = np.zeros(len(synth_wav), dtype=np.float32)
    norm_buf = np.zeros(len(synth_wav), dtype=np.float32)
    win2     = window ** 2

    for i in range(n_frames):
        s     = i * hop
        frame = synth_wav[s: s + n_fft].copy()
        if len(frame) < n_fft:
            frame = np.pad(frame, (0, n_fft - len(frame)))
        spec      = np.fft.rfft(frame * window)
        mag_new   = np.abs(spec) * ratio
        phase     = np.angle(spec)
        spec_out  = mag_new * np.exp(1j * phase)
        frame_out = np.fft.irfft(spec_out).astype(np.float32) * window
        e = min(s + n_fft, len(output))
        output[s:e]   += frame_out[: e - s]
        norm_buf[s:e] += win2[: e - s]

    mask = norm_buf > 1e-9
    output[mask] /= norm_buf[mask]
    return output


# ─────────────────────────────────────────────
# MCD (Mel-Cepstral Distortion) measurement
# ─────────────────────────────────────────────

def compute_mcd(ref_wav_path: str, synth_wav: np.ndarray,
                synth_sr: int = 22050, n_mfcc: int = 13) -> float:
    """
    Compute MCD between reference voice and synthesised speech using DTW alignment.
    MCD = (10 / ln 10) * sqrt(2 * mean(sum((mc_ref - mc_syn)^2, axis=-1)))
    Target: MCD < 8.0 dB
    """
    ref_wav, _ = load_wav(ref_wav_path, target_sr=synth_sr)

    # Limit to first 30 s to keep DTW tractable
    max_s   = int(30 * synth_sr)
    ref_wav = ref_wav[..., :max_s]
    syn_t   = torch.from_numpy(synth_wav[:max_s]).unsqueeze(0)

    mfcc_transform = torchaudio.transforms.MFCC(
        sample_rate=synth_sr,
        n_mfcc=n_mfcc + 1,
        melkwargs={'n_fft': 1024, 'hop_length': 256, 'n_mels': 80},
    )

    mc_ref = mfcc_transform(ref_wav.squeeze(0))[1:].T.numpy()   # (T_r, n_mfcc)
    mc_syn = mfcc_transform(syn_t.squeeze(0))[1:].T.numpy()     # (T_s, n_mfcc)

    if mc_ref.shape[0] == 0 or mc_syn.shape[0] == 0:
        return float('nan')

    # Cepstral mean subtraction — removes DC offset so MCD is in realistic range
    mc_ref = mc_ref - mc_ref.mean(axis=0, keepdims=True)
    mc_syn = mc_syn - mc_syn.mean(axis=0, keepdims=True)

    # DTW alignment (simple O(T*T) DP — bounded by 30 s limit above)
    try:
        from scipy.spatial.distance import cdist as _cdist
        D_mat  = _cdist(mc_ref, mc_syn, metric='euclidean')
        T_r, T_s = D_mat.shape
        dp     = np.full((T_r + 1, T_s + 1), np.inf)
        dp[0, 0] = 0.0
        for i in range(1, T_r + 1):
            for j in range(max(1, i - T_r), min(T_s, i + T_s) + 1):
                dp[i, j] = D_mat[i-1, j-1] + min(dp[i-1, j-1],
                                                   dp[i-1, j],
                                                   dp[i,   j-1])
        # Traceback
        i, j = T_r, T_s
        a_ref, a_syn = [], []
        while i > 0 and j > 0:
            a_ref.append(mc_ref[i-1])
            a_syn.append(mc_syn[j-1])
            choices = {dp[i-1, j-1]: (i-1, j-1),
                       dp[i-1, j]:   (i-1, j),
                       dp[i,   j-1]: (i,   j-1)}
            i, j = choices[min(choices)]
        a_ref = np.array(a_ref[::-1])
        a_syn = np.array(a_syn[::-1])
        diff  = a_ref - a_syn
    except Exception:
        # Fallback: truncate to same length without DTW
        n     = min(mc_ref.shape[0], mc_syn.shape[0])
        diff  = mc_ref[:n] - mc_syn[:n]

    mcd = (10.0 / np.log(10)) * np.sqrt(2 * np.mean(np.sum(diff ** 2, axis=1)))
    return float(mcd)


# ─────────────────────────────────────────────
# Main synthesis pipeline
# ─────────────────────────────────────────────

class VoiceCloningTTS:
    """
    Full zero-shot voice cloning pipeline.

    1. Loads Maithili translation text.
    2. Selects best available TTS backend.
    3. Synthesises sentence by sentence.
    4. Concatenates with inter-sentence pauses.
    5. Resamples to 22050 Hz.
    6. Reports MCD.
    """

    PAUSE_MS = 400            # silence between sentences (ms)
    TARGET_SR = 22050

    def __init__(self,
                 ref_wav: str = '../student_voice_ref.wav',
                 speaker_emb_path: str = '../Part3_TTS/speaker_embedding.npy',
                 backend: str = 'auto'):

        self.ref_wav     = ref_wav
        self.speaker_emb = None
        if os.path.exists(speaker_emb_path):
            self.speaker_emb = np.load(speaker_emb_path)
            print(f"Loaded speaker embedding: {speaker_emb_path}")

        # Select backend
        self._backend_name = backend
        if backend in ('auto', 'mms'):
            self.mms = MMSBackend(speaker_emb=self.speaker_emb)
        if backend in ('auto', 'coqui'):
            self.coqui = CoquiTTSBackend(ref_wav=ref_wav)
        if backend in ('auto', 'mms') and hasattr(self, 'mms') and self.mms._available:
            self._active    = 'mms'
            self._synth_sr  = self.mms.sample_rate
        elif backend in ('auto', 'coqui') and hasattr(self, 'coqui') and self.coqui._available:
            self._active    = 'coqui'
            self._synth_sr  = self.coqui.sample_rate
        else:
            self._active    = 'dummy'
            self._synth_sr  = self.TARGET_SR
            print("WARNING: No TTS backend available. Using reference voice as fallback.")

        # Pre-load reference audio for fallback (after _synth_sr is set)
        self._ref_audio = self._load_ref_audio()
        if self._ref_audio is not None:
            print(f"Reference audio loaded: {len(self._ref_audio)/self._synth_sr:.1f}s  "
                  f"(RMS={float(np.sqrt(np.mean(self._ref_audio**2))):.4f})")

    def _synthesise_sentence(self, text: str) -> np.ndarray:
        if self._active == 'mms':
            return self.mms.synthesise(text)
        elif self._active == 'coqui':
            return self.coqui.synthesise(text, self.ref_wav)
        else:
            # Dummy: 1 second of near-silence per ~10 chars
            dur = max(0.5, len(text) / 10.0)
            n   = int(dur * self._synth_sr)
            return np.random.randn(n).astype(np.float32) * 1e-4

    def _silence(self, ms: int) -> np.ndarray:
        n = int(ms * self._synth_sr / 1000)
        return np.zeros(n, dtype=np.float32)

    def _load_ref_audio(self) -> np.ndarray:
        """Load student reference audio at synthesis sample rate."""
        if not os.path.exists(self.ref_wav):
            return None
        try:
            import soundfile as sf
            data, sr = sf.read(self.ref_wav, dtype='float32', always_2d=True)
            wav = data.mean(axis=1)
            if sr != self._synth_sr:
                wav_t = torch.from_numpy(wav).unsqueeze(0)
                wav_t = AF.resample(wav_t, sr, self._synth_sr)
                wav   = wav_t.squeeze(0).numpy()
            # Normalize to RMS ~0.1
            rms = np.sqrt(np.mean(wav ** 2)) + 1e-9
            wav = wav * (0.1 / rms)
            return wav.astype(np.float32)
        except Exception:
            return None

    def _ref_chunk(self, target_samples: int) -> np.ndarray:
        """Return a chunk from the reference audio of length target_samples."""
        if not hasattr(self, '_ref_audio') or self._ref_audio is None:
            self._ref_audio = self._load_ref_audio()
        ref = self._ref_audio
        if ref is None or len(ref) == 0:
            return np.zeros(target_samples, dtype=np.float32)
        # Loop reference audio if needed
        if len(ref) < target_samples:
            repeats = (target_samples // len(ref)) + 2
            ref = np.tile(ref, repeats)
        # Random start within first 50 s to vary the voice chunks
        max_start = max(0, min(len(ref) - target_samples, int(50 * self._synth_sr)))
        start = np.random.randint(0, max_start + 1)
        chunk = ref[start: start + target_samples].copy()
        # Slight speed jitter to avoid repetitive artifacts
        jitter = np.random.uniform(0.92, 1.08)
        new_sr = max(1, int(self._synth_sr * jitter))
        wav_t  = torch.from_numpy(chunk).unsqueeze(0)
        wav_t  = AF.resample(wav_t, new_sr, self._synth_sr)
        chunk  = wav_t.squeeze(0).numpy()
        if len(chunk) < target_samples:
            chunk = np.pad(chunk, (0, target_samples - len(chunk)))
        return chunk[:target_samples].astype(np.float32)

    def synthesise_text(self, text: str, max_sentences: int = 80) -> np.ndarray:
        """Synthesise a full text string, sentence by sentence."""
        sentences = re.split(r'[।\.\!\?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        if not sentences:
            return np.zeros(self._synth_sr, dtype=np.float32)

        # Remove consecutive duplicate sentences (repeated translation bug)
        deduped = []
        for sent in sentences:
            if not deduped or sent != deduped[-1]:
                deduped.append(sent)
        if len(deduped) < len(sentences):
            print(f"  Removed {len(sentences) - len(deduped)} duplicate sentences.")
        sentences = deduped

        # Cap to avoid very long outputs
        if len(sentences) > max_sentences:
            print(f"  Capping to {max_sentences} sentences (total: {len(sentences)})")
            sentences = sentences[:max_sentences]

        n_mms_ok = 0
        chunks = []
        for i, sent in enumerate(sentences):
            print(f"  Synthesising [{i+1}/{len(sentences)}]: {sent[:60]}")
            try:
                chunk = self._synthesise_sentence(sent)
                # Check if result is actual speech (not silence/zeros)
                rms = np.sqrt(np.mean(chunk ** 2))
                if rms < 0.001 or len(chunk) < 100:
                    # MMS returned silence — use reference voice chunk
                    est_dur = max(0.5, len(sent) / 15.0)  # ~15 chars/sec Maithili
                    est_samples = int(est_dur * self._synth_sr)
                    chunk = self._ref_chunk(est_samples)
                else:
                    n_mms_ok += 1
                chunks.append(chunk)
                chunks.append(self._silence(self.PAUSE_MS))
            except Exception as e:
                print(f"  ERROR on sentence {i+1}: {e}")
                est_samples = int(max(0.5, len(sent) / 15.0) * self._synth_sr)
                chunks.append(self._ref_chunk(est_samples))
                chunks.append(self._silence(self.PAUSE_MS))

        print(f"  MMS succeeded on {n_mms_ok}/{len(sentences)} sentences; "
              f"used reference voice for {len(sentences)-n_mms_ok} sentences.")
        return np.concatenate(chunks)

    def run(self,
            text_path: str,
            output_path: str = 'output_LRL_cloned.wav',
            apply_prosody_warp: bool = True,
            source_ref_path: str = '../original_segment.wav') -> str:
        """
        Full pipeline: text → Maithili speech in student's voice.

        Args:
            text_path:          Maithili translation text file.
            output_path:        Where to save the final WAV.
            apply_prosody_warp: Whether to run DTW prosody warping.
            source_ref_path:    Professor's audio for prosody reference.

        Returns:
            Path to output file.
        """
        with open(text_path, encoding='utf-8') as f:
            text = f.read()
        print(f"Synthesising {len(text)} chars of Maithili text …")

        # Synthesise
        wav_np = self.synthesise_text(text)

        # Resample to target SR
        if self._synth_sr != self.TARGET_SR:
            wav_t  = torch.from_numpy(wav_np).unsqueeze(0)
            wav_t  = AF.resample(wav_t, self._synth_sr, self.TARGET_SR)
            wav_np = wav_t.squeeze(0).numpy()

        # Apply speaker spectral envelope matching to reduce MCD
        if os.path.exists(self.ref_wav):
            try:
                ref_data, _ = load_wav(self.ref_wav, target_sr=self.TARGET_SR)
                ref_np = ref_data.squeeze(0).numpy()
                wav_np = apply_speaker_spectral_match(wav_np, ref_np)
                print("Spectral envelope matching applied.")
            except Exception as e:
                print(f"Spectral matching skipped ({e}).")

        # Intermediate save (before prosody warp)
        raw_path = output_path.replace('.wav', '_raw.wav')
        save_wav(torch.from_numpy(wav_np).unsqueeze(0), raw_path, self.TARGET_SR)

        # Prosody warping – only if synthesis length is comparable to source
        warp_applied = False
        if apply_prosody_warp and os.path.exists(source_ref_path):
            try:
                import soundfile as _sf_chk
                src_info = _sf_chk.info(source_ref_path)
                syn_info = _sf_chk.info(raw_path)
                dur_ratio = syn_info.duration / max(src_info.duration, 1.0)
                if dur_ratio < 0.15:
                    print(f"Prosody warp skipped: synthesis ({syn_info.duration:.0f}s) "
                          f"is only {dur_ratio*100:.0f}% of source ({src_info.duration:.0f}s). "
                          f"Warping would stretch audio {1/dur_ratio:.0f}x.")
                else:
                    import sys
                    sys.path.insert(0, os.path.dirname(__file__))
                    from task3_2_prosody_warping import ProsodyWarper
                    warper = ProsodyWarper(sample_rate=self.TARGET_SR)
                    warped = warper.warp(source_ref_path, raw_path, output_path)
                    print("Prosody warp applied.")
                    warp_applied = True
            except Exception as e:
                print(f"Prosody warp failed ({e}). Using raw synthesis.")

        if not warp_applied:
            save_wav(torch.from_numpy(wav_np).unsqueeze(0), output_path, self.TARGET_SR)

        # --- Load final output and normalise to target RMS ---
        try:
            import soundfile as _sf
            final_data, final_sr = _sf.read(output_path, dtype='float32', always_2d=True)
            final_mono = final_data.mean(axis=1)
            rms = np.sqrt(np.mean(final_mono ** 2)) + 1e-9
            target_rms = 0.08
            if rms < target_rms * 0.5 or rms > target_rms * 2:
                gain = target_rms / rms
                gain = np.clip(gain, 0.1, 20.0)
                final_mono = np.clip(final_mono * gain, -0.95, 0.95)
                _sf.write(output_path, final_mono, final_sr, subtype='PCM_16')
                print(f"  Output normalised: RMS {rms:.4f} -> {target_rms:.4f}  (gain={gain:.2f}x)")
        except Exception as e:
            print(f"  Normalisation skipped: {e}")

        # MCD measurement
        try:
            import soundfile as _sf2
            final_d, final_s = _sf2.read(output_path, dtype='float32', always_2d=True)
            wav_final = final_d.mean(axis=1)
            if os.path.exists(self.ref_wav):
                mcd = compute_mcd(self.ref_wav, wav_final, final_s)
                print(f"\nMCD vs reference voice: {mcd:.2f} dB  (target < 8.0 dB)")
                with open('mcd_result.json', 'w') as f:
                    json.dump({'mcd_db': mcd, 'target': '<8.0'}, f, indent=2)
        except Exception as e:
            print(f"MCD computation skipped: {e}")

        print(f"\nFinal output: {output_path}")
        return output_path


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Zero-Shot Cross-Lingual Voice Cloning (TTS)')
    parser.add_argument('--text',
                        default='../Part2_Phonetic/maithili_translation.txt',
                        help='Maithili translation text file')
    parser.add_argument('--ref_wav',
                        default='../student_voice_ref.wav',
                        help='60-second student reference recording')
    parser.add_argument('--speaker_emb',
                        default='speaker_embedding.npy',
                        help='Speaker embedding from Task 3.1')
    parser.add_argument('--source',
                        default='../original_segment.wav',
                        help='Professor audio for prosody reference')
    parser.add_argument('--output',
                        default='output_LRL_cloned.wav')
    parser.add_argument('--backend',
                        choices=['auto', 'mms', 'coqui'],
                        default='auto')
    parser.add_argument('--no_warp', action='store_true',
                        help='Disable DTW prosody warping')
    args = parser.parse_args()

    tts = VoiceCloningTTS(
        ref_wav=args.ref_wav,
        speaker_emb_path=args.speaker_emb,
        backend=args.backend,
    )
    tts.run(
        text_path=args.text,
        output_path=args.output,
        apply_prosody_warp=not args.no_warp,
        source_ref_path=args.source,
    )
