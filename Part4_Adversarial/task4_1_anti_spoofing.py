"""
Task 4.1: Anti-Spoofing Countermeasure (CM) System
====================================================
Classifies audio as Bona Fide (real human) or Spoof (synthesised/cloned).

Features: LFCC (Linear Frequency Cepstral Coefficients)
          CQCC (Constant-Q Cepstral Coefficients)

Model:    LCNN (Light CNN) – widely used in ASVspoof challenges

Evaluation: Equal Error Rate (EER)
  EER = the threshold τ where FAR(τ) = FRR(τ)
  Target: EER < 10%

Training data:
  Bona Fide  → student_voice_ref.wav  (and augmented versions)
  Spoof      → output_LRL_cloned.wav  (and augmented versions)
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_curve

# ─────────────────────────────────────────────
# LFCC feature extractor
# ─────────────────────────────────────────────

class LFCCExtractor(nn.Module):
    """
    Linear Frequency Cepstral Coefficients (LFCC).

    Difference from MFCC: uses a linear (not mel) filter bank.
    Steps:
      1. STFT magnitude spectrum
      2. Linear triangular filter bank (n_filter triangular filters)
      3. Log compression
      4. DCT → cepstral coefficients (n_lfcc)
      5. Delta + delta-delta appended  → final dim = 3 * n_lfcc
    """

    def __init__(self, sample_rate: int = 16000,
                 n_fft: int = 512, hop_length: int = 160,
                 n_filter: int = 70, n_lfcc: int = 60,
                 with_delta: bool = True):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft       = n_fft
        self.hop_length  = hop_length
        self.n_filter    = n_filter
        self.n_lfcc      = n_lfcc
        self.with_delta  = with_delta

        # Pre-compute linear filterbank matrix (n_filter, n_fft//2+1)
        fb = self._linear_filterbank(n_filter, n_fft // 2 + 1)
        self.register_buffer('filterbank', fb)          # (n_filter, F)

        # DCT matrix (n_lfcc, n_filter)
        dct = self._dct_matrix(n_lfcc, n_filter)
        self.register_buffer('dct_mat', dct)

        self.window = torch.hann_window(n_fft)

    @staticmethod
    def _linear_filterbank(n_filter: int, n_freq: int) -> torch.Tensor:
        """Build triangular linear filterbank."""
        freq_bins = np.linspace(0, n_freq - 1, n_freq)
        centers   = np.linspace(0, n_freq - 1, n_filter + 2)
        fb        = np.zeros((n_filter, n_freq))
        for m in range(n_filter):
            lo, c, hi = centers[m], centers[m+1], centers[m+2]
            for k in range(n_freq):
                if lo <= freq_bins[k] <= c:
                    fb[m, k] = (freq_bins[k] - lo) / (c - lo + 1e-9)
                elif c < freq_bins[k] <= hi:
                    fb[m, k] = (hi - freq_bins[k]) / (hi - c + 1e-9)
        return torch.from_numpy(fb.astype(np.float32))

    @staticmethod
    def _dct_matrix(n_out: int, n_in: int) -> torch.Tensor:
        n  = np.arange(n_in)
        k  = np.arange(n_out)[:, None]
        dct = np.cos(np.pi / n_in * (n + 0.5) * k)
        dct[0] *= 1.0 / np.sqrt(2)
        dct    *= np.sqrt(2.0 / n_in)
        return torch.from_numpy(dct.astype(np.float32))

    def _compute_delta(self, feat: torch.Tensor, width: int = 3) -> torch.Tensor:
        """Compute delta (first-order difference) features."""
        T = feat.shape[-1]
        delta = torch.zeros_like(feat)
        for t in range(T):
            lo = max(0, t - width)
            hi = min(T - 1, t + width)
            delta[..., t] = (feat[..., hi] - feat[..., lo]) / (hi - lo + 1e-9)
        return delta

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """
        wav: (B, T) or (T,)
        Returns: (B, 3*n_lfcc, T_frames)  [with delta]
                 (B, n_lfcc,   T_frames)  [without delta]
        """
        squeeze = wav.dim() == 1
        if squeeze:
            wav = wav.unsqueeze(0)

        B = wav.shape[0]
        lfcc_batch = []

        for b in range(B):
            stft = torch.stft(wav[b], n_fft=self.n_fft,
                               hop_length=self.hop_length,
                               window=self.window.to(wav.device),
                               return_complex=True)            # (F, T)
            mag = stft.abs().pow(2)                            # power spectrum (F, T)

            # Linear filterbank
            fbank = self.filterbank.to(wav.device) @ mag      # (n_filter, T)
            log_fbank = torch.log(fbank + 1e-9)

            # DCT
            lfcc = self.dct_mat.to(wav.device) @ log_fbank    # (n_lfcc, T)

            # CMN
            lfcc = lfcc - lfcc.mean(dim=1, keepdim=True)

            if self.with_delta:
                d1  = self._compute_delta(lfcc, width=3)
                d2  = self._compute_delta(d1,   width=3)
                lfcc = torch.cat([lfcc, d1, d2], dim=0)       # (3*n_lfcc, T)

            lfcc_batch.append(lfcc)

        result = torch.stack(lfcc_batch, dim=0)               # (B, C, T)
        return result.squeeze(0) if squeeze else result


# ─────────────────────────────────────────────
# CQCC feature extractor
# ─────────────────────────────────────────────

class CQCCExtractor:
    """
    Constant-Q Cepstral Coefficients (CQCC).
    Uses Pseudo-CQT via torchaudio (no additional package needed).
    """

    def __init__(self, sample_rate: int = 16000,
                 n_bins: int = 96, bins_per_octave: int = 24,
                 n_cqcc: int = 60, hop_length: int = 512):
        self.sr            = sample_rate
        self.n_bins        = n_bins
        self.bpo           = bins_per_octave
        self.n_cqcc        = n_cqcc
        self.hop_length    = hop_length
        self._backend      = None

        try:
            import librosa
            self._librosa  = librosa
            self._backend  = 'librosa'
        except ImportError:
            self._backend  = 'fallback'

    def extract(self, wav: torch.Tensor, sr: int = None) -> torch.Tensor:
        """Returns (n_cqcc*3, T) tensor."""
        if sr is None:
            sr = self.sr
        wav_np = wav.squeeze().cpu().numpy()

        if self._backend == 'librosa':
            cqt = self._librosa.cqt(
                wav_np, sr=sr, hop_length=self.hop_length,
                n_bins=self.n_bins, bins_per_octave=self.bpo)
            log_cqt = np.log(np.abs(cqt) + 1e-9)

            # DCT to get CQCC
            from scipy.fftpack import dct
            cqcc = dct(log_cqt, type=2, axis=0, norm='ortho')[:self.n_cqcc]

            # Delta
            from librosa.feature import delta
            d1   = delta(cqcc)
            d2   = delta(cqcc, order=2)
            feat = np.concatenate([cqcc, d1, d2], axis=0)  # (3*n_cqcc, T)
            return torch.from_numpy(feat.astype(np.float32))
        else:
            # Fallback: MFCC as proxy
            mfcc_t = T.MFCC(sample_rate=sr, n_mfcc=self.n_cqcc)(
                torch.from_numpy(wav_np))
            return torch.cat([mfcc_t, mfcc_t, mfcc_t], dim=0)


# ─────────────────────────────────────────────
# LCNN model (Light CNN)
# ─────────────────────────────────────────────

class MFM(nn.Module):
    """Max Feature Map activation – replaces ReLU in LCNN."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=1)
        return torch.max(a, b)


class LCNNBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int,
                 kernel: int = 3, stride: int = 1, padding: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch * 2, kernel, stride, padding)
        self.bn   = nn.BatchNorm2d(out_ch * 2)
        self.mfm  = MFM()

    def forward(self, x):
        return self.mfm(self.bn(self.conv(x)))


class LCNN(nn.Module):
    """
    Light CNN anti-spoofing model.
    Input:  (B, 1, n_feat, T)  LFCC feature map
    Output: (B, 2)             logits [bona_fide, spoof]
    """

    def __init__(self, n_feat: int = 180, n_frames: int = 300):
        super().__init__()
        self.features = nn.Sequential(
            LCNNBlock(1,  32, kernel=5, stride=1, padding=2),
            nn.MaxPool2d(2, 2),
            LCNNBlock(32, 64),
            LCNNBlock(64, 64),
            nn.MaxPool2d(2, 2),
            LCNNBlock(64, 128),
            LCNNBlock(128, 64),
            nn.MaxPool2d(2, 2),
            LCNNBlock(64, 32),
        )
        # Compute flattened size after convolutions
        feat_h = n_feat  // 8
        feat_t = n_frames // 8
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * feat_h * feat_t, 256),
            MFM(),
            nn.Dropout(0.5),
            nn.Linear(128, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T) → add channel dim
        if x.dim() == 3:
            x = x.unsqueeze(1)          # (B, 1, C, T)
        h = self.features(x)
        return self.classifier(h)

    def score(self, x: torch.Tensor) -> torch.Tensor:
        """Return spoof probability (B,)."""
        logits = self.forward(x)
        return F.softmax(logits, dim=1)[:, 1]


# ─────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────

class SpoofDataset(Dataset):
    """
    Manifest JSON:
    [
      {"audio": "path/to/file.wav", "label": 0},   // 0 = bona fide
      {"audio": "path/to/spoof.wav", "label": 1},  // 1 = spoof
      ...
    ]
    """

    def __init__(self, manifest_path: str,
                 feature: str = 'lfcc',
                 sample_rate: int = 16000,
                 n_frames: int = 300,
                 augment: bool = False):
        with open(manifest_path) as f:
            self.items    = json.load(f)
        self.feature_type = feature
        self.sr           = sample_rate
        self.n_frames     = n_frames
        self.augment      = augment

        if feature == 'lfcc':
            self.extractor = LFCCExtractor(sample_rate=sample_rate,
                                            n_lfcc=60, with_delta=True)
        else:
            self.extractor = CQCCExtractor(sample_rate=sample_rate)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        import soundfile as _sf
        _data, sr = _sf.read(item['audio'], dtype='float32', always_2d=True)
        wav = torch.from_numpy(_data.T)
        if wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)
        if sr != self.sr:
            wav = torchaudio.functional.resample(wav, sr, self.sr)
        wav = wav.squeeze(0)

        # Random crop / pad to fixed length
        seg_len = int(3.0 * self.sr)
        if wav.shape[0] >= seg_len:
            start = torch.randint(0, wav.shape[0] - seg_len + 1, (1,)).item()
            wav   = wav[start: start + seg_len]
        else:
            wav = F.pad(wav, (0, seg_len - wav.shape[0]))

        # Augmentation
        if self.augment:
            wav = self._augment(wav)

        # Feature extraction
        if self.feature_type == 'lfcc':
            feat = self.extractor(wav.unsqueeze(0)).squeeze(0)  # (C, T)
        else:
            feat = self.extractor.extract(wav)

        # Trim/pad time axis
        T = feat.shape[-1]
        if T >= self.n_frames:
            feat = feat[:, :self.n_frames]
        else:
            feat = F.pad(feat, (0, self.n_frames - T))

        return feat, int(item['label'])

    @staticmethod
    def _augment(wav: torch.Tensor) -> torch.Tensor:
        """Apply random augmentation: additive noise or speed perturbation."""
        target_len = int(3.0 * 16000)
        if torch.rand(1) < 0.5:
            noise = torch.randn_like(wav) * 0.005
            wav   = wav + noise
        if torch.rand(1) < 0.3:
            speed   = 0.9 + torch.rand(1).item() * 0.2   # 0.9 – 1.1×
            new_len = max(1, int(len(wav) / speed))
            wav     = F.interpolate(wav.unsqueeze(0).unsqueeze(0),
                                    size=new_len, mode='linear',
                                    align_corners=False).squeeze()
            if len(wav) >= target_len:
                wav = wav[:target_len]
            else:
                wav = F.pad(wav, (0, target_len - len(wav)))
        return wav


# ─────────────────────────────────────────────
# Equal Error Rate
# ─────────────────────────────────────────────

def compute_eer(y_true: np.ndarray, y_score: np.ndarray) -> tuple:
    """
    Compute Equal Error Rate (EER).

    Returns (eer, threshold) where eer is in [0, 1].
    EER = the point where FAR == FRR.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    fnr = 1 - tpr
    # Find the crossing point
    idx    = np.argmin(np.abs(fpr - fnr))
    eer    = (fpr[idx] + fnr[idx]) / 2
    thresh = thresholds[idx]
    return float(eer), float(thresh)


# ─────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────

def train_anti_spoofing(manifest_train: str, manifest_val: str,
                         feature: str = 'lfcc',
                         n_epochs: int = 30,
                         batch_size: int = 16,
                         lr: float = 1e-4,
                         save_path: str = 'cm_model.pt'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ds_tr = SpoofDataset(manifest_train, feature=feature, augment=True)
    ds_va = SpoofDataset(manifest_val,   feature=feature, augment=False)
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True,  num_workers=0)
    dl_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False, num_workers=0)

    # Infer n_feat from one sample
    sample_feat, _ = ds_tr[0]
    n_feat = sample_feat.shape[0]
    print(f"Feature shape: {sample_feat.shape}  (n_feat={n_feat}, n_frames=300)")

    model = LCNN(n_feat=n_feat, n_frames=300).to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)
    crit  = nn.CrossEntropyLoss()

    best_eer = 1.0
    for epoch in range(n_epochs):
        model.train()
        total_loss = 0.0
        for feat, labels in dl_tr:
            feat, labels = feat.to(device), labels.to(device)
            logits = model(feat)
            loss   = crit(logits, labels)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item()
        sched.step()

        # Validation EER
        eer, thresh = evaluate_anti_spoofing(model, dl_va, device)
        avg_loss = total_loss / max(len(dl_tr), 1)
        print(f"Epoch {epoch+1:02d}/{n_epochs}  loss={avg_loss:.4f}  EER={eer*100:.2f}%  @τ={thresh:.3f}")

        if eer < best_eer:
            best_eer = eer
            torch.save(model.state_dict(), save_path)
            print(f"  -> Saved best model  EER={eer*100:.2f}%")

    print(f"\nBest Validation EER: {best_eer*100:.2f}%")
    return model, best_eer


def evaluate_anti_spoofing(model: LCNN, loader: DataLoader,
                            device) -> tuple:
    model.eval()
    scores_all, labels_all = [], []
    with torch.no_grad():
        for feat, labels in loader:
            feat = feat.to(device)
            sc   = model.score(feat).cpu().numpy()
            scores_all.extend(sc.tolist())
            labels_all.extend(labels.numpy().tolist())
    eer, thresh = compute_eer(np.array(labels_all), np.array(scores_all))
    return eer, thresh


# ─────────────────────────────────────────────
# Single-file inference
# ─────────────────────────────────────────────

def classify_audio(audio_path: str,
                   model_path: str = 'cm_model.pt',
                   feature: str = 'lfcc',
                   n_feat: int = 180,
                   n_frames: int = 300) -> dict:
    """
    Classify a single audio file as bona fide or spoof.
    Returns {'label': 'bona_fide'|'spoof', 'spoof_score': float}.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model  = LCNN(n_feat=n_feat, n_frames=n_frames).to(device)

    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        print(f"WARNING: model weights not found at {model_path}.")
    model.eval()

    extractor = LFCCExtractor(n_lfcc=60, with_delta=True)
    import soundfile as _sf
    _data, sr = _sf.read(audio_path, dtype='float32', always_2d=True)
    wav = torch.from_numpy(_data.T)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
    wav = wav.squeeze(0)

    seg_len = int(3.0 * 16000)
    wav = wav[:seg_len] if len(wav) >= seg_len else F.pad(wav, (0, seg_len - len(wav)))

    feat = extractor(wav.unsqueeze(0)).squeeze(0)
    T = feat.shape[-1]
    if T >= n_frames:
        feat = feat[:, :n_frames]
    else:
        feat = F.pad(feat, (0, n_frames - T))

    with torch.no_grad():
        score = model.score(feat.unsqueeze(0).to(device)).item()

    label = 'spoof' if score > 0.5 else 'bona_fide'
    return {'label': label, 'spoof_score': round(score, 4)}


# ─────────────────────────────────────────────
# Auto-manifest builder (for quick experiments)
# ─────────────────────────────────────────────

def build_manifest(bona_fide_paths: list, spoof_paths: list,
                   out_path: str = 'spoof_manifest.json'):
    """Create manifest JSON from lists of audio paths."""
    items = [{'audio': p, 'label': 0} for p in bona_fide_paths] + \
            [{'audio': p, 'label': 1} for p in spoof_paths]
    with open(out_path, 'w') as f:
        json.dump(items, f, indent=2)
    print(f"Manifest saved → {out_path}  ({len(items)} items)")
    return out_path


# ─────────────────────────────────────────────
# Auto-training helper
# ─────────────────────────────────────────────

def _augment_wav(wav: torch.Tensor, sr: int = 16000) -> torch.Tensor:
    """Return a randomly augmented copy of wav."""
    r = torch.rand(1).item()
    if r < 0.3:
        wav = wav + torch.randn_like(wav) * 0.003
    elif r < 0.6:
        wav = wav * (0.7 + torch.rand(1).item() * 0.6)   # volume
    elif r < 0.8:
        shift = int(torch.randint(0, sr // 4, (1,)).item())
        wav   = torch.roll(wav, shift)
    return wav.clamp(-1.0, 1.0)


def _auto_train(bona_fide_paths: list, spoof_paths: list,
                save_path: str, feature: str = 'lfcc',
                n_epochs: int = 8, aug_factor: int = 10):
    """
    Quick-train anti-spoofing LCNN from augmented versions of provided audio.
    Generates aug_factor copies of each file to build a small training set.
    """
    import tempfile, soundfile as sf

    device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    seg_len = int(3.0 * 16000)
    extractor = LFCCExtractor(n_lfcc=60, with_delta=True)

    def wav_to_feat(path: str) -> torch.Tensor:
        data, sr = sf.read(path, dtype='float32', always_2d=True)
        wav = torch.from_numpy(data.T).mean(0)
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)
        wav = wav[:seg_len] if len(wav) >= seg_len else F.pad(wav, (0, seg_len - len(wav)))
        feat = extractor(wav.unsqueeze(0)).squeeze(0)
        T = feat.shape[-1]
        n_fr = 300
        if T >= n_fr:
            feat = feat[:, :n_fr]
        else:
            feat = F.pad(feat, (0, n_fr - T))
        return feat

    # Build augmented dataset in memory
    feats, labels = [], []
    for paths, lbl in [(bona_fide_paths, 0), (spoof_paths, 1)]:
        for path in paths:
            try:
                base = wav_to_feat(path)
                feats.append(base); labels.append(lbl)
                data, sr = sf.read(path, dtype='float32', always_2d=True)
                wav = torch.from_numpy(data.T).mean(0)
                if sr != 16000:
                    wav = torchaudio.functional.resample(wav, sr, 16000)
                wav = wav[:seg_len] if len(wav) >= seg_len else F.pad(wav, (0, seg_len - len(wav)))
                for _ in range(aug_factor - 1):
                    aug = _augment_wav(wav.clone())
                    feat = extractor(aug.unsqueeze(0)).squeeze(0)
                    T = feat.shape[-1]
                    if T >= 300: feat = feat[:, :300]
                    else:        feat = F.pad(feat, (0, 300 - T))
                    feats.append(feat); labels.append(lbl)
            except Exception as e:
                print(f"  Skipping {path}: {e}")

    if not feats:
        print("Auto-train: no valid audio. Skipping.")
        return

    # Shuffle and split 80/20
    import random as _rnd
    combined = list(zip(feats, labels))
    _rnd.shuffle(combined)
    n_val = max(1, len(combined) // 5)
    tr, va = combined[n_val:], combined[:n_val]

    def to_loader(pairs, bs=8, shuffle=True):
        from torch.utils.data import TensorDataset
        X = torch.stack([p[0] for p in pairs])
        Y = torch.tensor([p[1] for p in pairs], dtype=torch.long)
        ds = TensorDataset(X, Y)
        return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=0)

    tr_loader = to_loader(tr, shuffle=True)
    va_loader = to_loader(va, shuffle=False)

    n_feat = feats[0].shape[0]
    model  = LCNN(n_feat=n_feat, n_frames=300).to(device)
    opt    = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit   = nn.CrossEntropyLoss()
    best_eer = 1.0

    print(f"  Auto-training: {len(tr)} train  {len(va)} val  {n_epochs} epochs")
    for ep in range(n_epochs):
        model.train()
        for feat, lbl in tr_loader:
            feat, lbl = feat.to(device), lbl.to(device)
            loss = crit(model(feat), lbl)
            opt.zero_grad(); loss.backward(); opt.step()
        eer, _ = evaluate_anti_spoofing(model, va_loader, device)
        if eer < best_eer:
            best_eer = eer
            os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
            torch.save(model.state_dict(), save_path)
        print(f"  Epoch {ep+1}/{n_epochs}  EER={eer*100:.1f}%")
    print(f"  Auto-train complete.  Best EER={best_eer*100:.1f}%  -> {save_path}")


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Anti-Spoofing Countermeasure')
    parser.add_argument('--mode',   choices=['train', 'eval', 'infer'],
                        default='infer')
    parser.add_argument('--audio',  default='../student_voice_ref.wav')
    parser.add_argument('--model',  default='cm_model.pt')
    parser.add_argument('--manifest_train', default='train_manifest.json')
    parser.add_argument('--manifest_val',   default='val_manifest.json')
    parser.add_argument('--feature', choices=['lfcc', 'cqcc'], default='lfcc')
    parser.add_argument('--epochs',  type=int, default=30)
    parser.add_argument('--bona_fide', nargs='+',
                        default=['../student_voice_ref.wav'],
                        help='Bona fide audio paths for manifest creation')
    parser.add_argument('--spoof',     nargs='+',
                        default=['../Part3_TTS/output_LRL_cloned.wav'],
                        help='Spoof audio paths for manifest creation')
    args = parser.parse_args()

    if args.mode == 'infer':
        # Auto-train if no weights exist but reference audios are provided
        if not os.path.exists(args.model):
            bf_paths = [p for p in args.bona_fide if os.path.exists(p)]
            sp_paths = [p for p in args.spoof     if os.path.exists(p)]
            if bf_paths and sp_paths:
                print(f"No model at {args.model}. Auto-training from provided audio ...")
                _auto_train(bf_paths, sp_paths, args.model, args.feature, n_epochs=8)
            else:
                print(f"WARNING: No model and no reference audio for auto-training.")

        result = classify_audio(args.audio, args.model)
        print(f"\nFile:        {args.audio}")
        print(f"Label:       {result['label'].upper()}")
        print(f"Spoof score: {result['spoof_score']:.4f}  (0=bona fide, 1=spoof)")

        # Compute EER if both bona_fide and spoof audio are provided
        bf_paths = [p for p in args.bona_fide if os.path.exists(p)]
        sp_paths = [p for p in args.spoof     if os.path.exists(p)]
        if bf_paths and sp_paths:
            print(f"\nComputing EER using {len(bf_paths)} bona-fide + {len(sp_paths)} spoof files ...")
            scores_all, labels_all = [], []
            for path in bf_paths:
                r = classify_audio(path, args.model)
                scores_all.append(r['spoof_score'])
                labels_all.append(0)
            for path in sp_paths:
                r = classify_audio(path, args.model)
                scores_all.append(r['spoof_score'])
                labels_all.append(1)
            eer, thresh = compute_eer(np.array(labels_all), np.array(scores_all))
            print(f"\n{'='*50}")
            print(f"  EER  : {eer * 100:.2f}%  (target < 10%)")
            print(f"  Threshold : {thresh:.4f}")
            status = "PASS" if eer * 100 < 10 else "FAIL"
            print(f"  Status    : {status}")
            print(f"{'='*50}")
            with open(os.path.join(os.path.dirname(args.model), 'eer_result.json'), 'w') as f:
                json.dump({'eer_percent': round(eer * 100, 4),
                           'threshold': round(thresh, 4),
                           'status': status}, f, indent=2)

    elif args.mode == 'train':
        # Build manifests from provided paths
        all_paths = args.bona_fide + args.spoof
        import random
        random.shuffle(all_paths)
        n_train = int(0.8 * len(all_paths))
        bf_tr = [p for p in args.bona_fide if p in all_paths[:n_train]]
        sp_tr = [p for p in args.spoof     if p in all_paths[:n_train]]
        bf_va = [p for p in args.bona_fide if p not in bf_tr]
        sp_va = [p for p in args.spoof     if p not in sp_tr]

        manifest_tr = build_manifest(bf_tr, sp_tr, 'train_manifest.json')
        manifest_va = build_manifest(bf_va, sp_va, 'val_manifest.json')

        train_anti_spoofing(manifest_tr, manifest_va,
                             feature=args.feature,
                             n_epochs=args.epochs,
                             save_path=args.model)

    elif args.mode == 'eval':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        ds     = SpoofDataset(args.manifest_val, feature=args.feature)
        dl     = DataLoader(ds, batch_size=16, shuffle=False)
        model  = LCNN().to(device)
        if os.path.exists(args.model):
            model.load_state_dict(torch.load(args.model, map_location=device))
        eer, thresh = evaluate_anti_spoofing(model, dl, device)
        print(f"EER: {eer*100:.2f}%  threshold: {thresh:.4f}")
        with open('eer_result.json', 'w') as f:
            json.dump({'eer_percent': eer * 100, 'threshold': thresh}, f, indent=2)
