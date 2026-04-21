"""
train_lid.py  -  Train MultiHeadLIDModel on real labeled datasets
==================================================================
Datasets
--------
  Hindi   : Mozilla Common Voice  (data/hi/clips/*.mp3)   -> label 1
  English : LibriSpeech           (data/train-clean-100/**/*.flac) -> label 0

Strategy
--------
1. Scan both directories and collect (file_path, lang_idx) pairs.
2. File-level random 80/20 train/val split (no leakage between splits).
3. LIDFileDataset: uniform per-file label for every frame in window.
4. CodeSwitchedDataset: synthetic code-switching by concatenating clips,
   so the model learns frame-level boundaries, not just file-level language.
5. Train MultiHeadLIDModel with AdamW + OneCycleLR + CrossEntropyLoss.
6. Save best checkpoint (by val macro-F1) to lid_model.pt.

Usage
-----
  python Part1_STT/train_lid.py
  python Part1_STT/train_lid.py --epochs 20 --max_files 2000 --batch 16
"""

import os, sys, math, random, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.functional as AF
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from sklearn.metrics import f1_score, classification_report

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from task1_1_lid import MultiHeadLIDModel

# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------
SAMPLE_RATE  = 16000
CHUNK_SEC    = 3.0       # 3 s windows: enough for language features, more switches per window
HOP_LENGTH   = 160
LANG2IDX     = {'english': 0, 'hindi': 1}
IDX2LANG     = {0: 'english', 1: 'hindi'}


# ------------------------------------------------------------------
# Audio loading
# ------------------------------------------------------------------

def load_mono(path: str) -> torch.Tensor:
    import soundfile as sf
    try:
        data, sr = sf.read(path, dtype='float32', always_2d=True)
        wav = torch.from_numpy(data.T).mean(0)
        if sr != SAMPLE_RATE:
            wav = AF.resample(wav, sr, SAMPLE_RATE)
        return wav
    except Exception:
        import torchaudio
        wav, sr = torchaudio.load(path)
        wav = wav.mean(0)
        if sr != SAMPLE_RATE:
            wav = AF.resample(wav, sr, SAMPLE_RATE)
        return wav


# ------------------------------------------------------------------
# File discovery
# ------------------------------------------------------------------

def find_audio_files(directory: str, exts=('.flac', '.wav', '.mp3')) -> list:
    files = []
    for root, _, fnames in os.walk(directory):
        for fn in fnames:
            if fn.lower().endswith(exts):
                files.append(os.path.join(root, fn))
    return sorted(files)


# ------------------------------------------------------------------
# File-level dataset (uniform label per file)
# ------------------------------------------------------------------

class LIDFileDataset(Dataset):
    """
    Each __getitem__ returns one CHUNK_SEC window from a randomly
    chosen file. All frame labels in the window are set to lang_idx
    (uniform ground-truth: every file is one language).

    For the val split we enumerate windows deterministically.
    """

    def __init__(self, file_list: list,
                 chunk_sec: float = CHUNK_SEC,
                 stride_sec: float = 2.5,
                 augment: bool = True,
                 samples_per_epoch: int = None):
        self.file_list  = file_list
        self.chunk      = int(chunk_sec * SAMPLE_RATE)
        # MelSpectrogram with center=True: T = chunk // hop + 1
        self.n_frames   = self.chunk // HOP_LENGTH + 1
        self.augment    = augment
        self.stride     = int(stride_sec * SAMPLE_RATE)
        self.spe        = samples_per_epoch

        if samples_per_epoch is None:
            self._build_index()

    def _build_index(self):
        self.index = []
        for fi, (path, _) in enumerate(self.file_list):
            try:
                wav = load_mono(path)
                n = wav.shape[0]
                if n < self.chunk:
                    self.index.append((fi, 0, n))
                else:
                    for s in range(0, n - self.chunk + 1, self.stride):
                        self.index.append((fi, s, n))
            except Exception:
                continue
        self._wav_cache = {}

    def __len__(self):
        return self.spe if self.spe is not None else len(self.index)

    def __getitem__(self, idx):
        if self.spe is not None:
            return self._random_sample()
        return self._indexed_sample(idx)

    def _random_sample(self):
        fi = random.randint(0, len(self.file_list) - 1)
        path, lang_idx = self.file_list[fi]
        try:
            wav = load_mono(path)
        except Exception:
            wav = torch.zeros(self.chunk)
            lang_idx = 0

        n = wav.shape[0]
        if n <= self.chunk:
            wav = F.pad(wav, (0, self.chunk - n))
        else:
            start = random.randint(0, n - self.chunk)
            wav = wav[start: start + self.chunk]

        if self.augment:
            wav = _augment(wav)
        wav = wav.clamp(-1.0, 1.0)
        labels = torch.full((self.n_frames,), lang_idx, dtype=torch.long)
        return wav, labels

    def _indexed_sample(self, idx):
        fi, start, _ = self.index[idx]
        path, lang_idx = self.file_list[fi]

        if fi not in self._wav_cache:
            try:
                self._wav_cache[fi] = load_mono(path)
            except Exception:
                self._wav_cache[fi] = torch.zeros(self.chunk)
                lang_idx = 0

        wav   = self._wav_cache[fi]
        chunk = wav[start: start + self.chunk].clone()
        if chunk.shape[0] < self.chunk:
            chunk = F.pad(chunk, (0, self.chunk - chunk.shape[0]))

        labels = torch.full((self.n_frames,), lang_idx, dtype=torch.long)
        return chunk, labels


# ------------------------------------------------------------------
# Code-switched synthetic dataset
# ------------------------------------------------------------------

class CodeSwitchedDataset(Dataset):
    """
    Synthetic code-switching: concatenate Hindi + English clips into one window
    so the model learns frame-level language boundaries, not just file-level.

    Each item contains 2-3 language sections with ground-truth per-frame labels.
    """

    PATTERNS = [
        [1, 0],      # HI then EN
        [0, 1],      # EN then HI
        [1, 0, 1],   # HI-EN-HI
        [0, 1, 0],   # EN-HI-EN
    ]

    def __init__(self, hi_files: list, en_files: list,
                 n_samples: int = 2000,
                 chunk_sec: float = CHUNK_SEC,
                 augment: bool = True):
        self.hi_files  = hi_files
        self.en_files  = en_files
        self.n_samples = n_samples
        self.chunk     = int(chunk_sec * SAMPLE_RATE)
        self.n_frames  = self.chunk // HOP_LENGTH + 1
        self.augment   = augment

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        pattern = random.choice(self.PATTERNS)
        n_segs  = len(pattern)

        # Random split points
        cuts  = sorted(random.uniform(0.25, 0.75) for _ in range(n_segs - 1))
        fracs = ([cuts[0]] +
                 [cuts[i] - cuts[i-1] for i in range(1, len(cuts))] +
                 [1.0 - cuts[-1]])

        segs_wav  = []
        segs_meta = []   # (lang_idx, actual_samples)

        for k, lang_idx in enumerate(pattern):
            seg_len = max(HOP_LENGTH * 2, int(fracs[k] * self.chunk))
            files   = self.hi_files if lang_idx == 1 else self.en_files
            wav_seg = self._load_segment(files, seg_len)
            segs_wav.append(wav_seg)
            segs_meta.append((lang_idx, wav_seg.shape[0]))

        wav = torch.cat(segs_wav)
        if wav.shape[0] < self.chunk:
            wav = F.pad(wav, (0, self.chunk - wav.shape[0]))
        else:
            wav = wav[:self.chunk]

        if self.augment:
            wav = _augment(wav)
        wav = wav.clamp(-1.0, 1.0)

        # Build frame-level labels
        labels    = torch.full((self.n_frames,), -1, dtype=torch.long)
        frame_pos = 0
        for lang_idx, seg_samples in segs_meta:
            seg_frames = seg_samples // HOP_LENGTH
            end_f      = min(frame_pos + seg_frames, self.n_frames)
            labels[frame_pos:end_f] = lang_idx
            frame_pos = end_f
        if frame_pos < self.n_frames and segs_meta:
            labels[frame_pos:] = segs_meta[-1][0]

        return wav, labels

    @staticmethod
    def _load_segment(files: list, length: int) -> torch.Tensor:
        for _ in range(5):
            try:
                path = random.choice(files)
                wav  = load_mono(path)
                if wav.shape[0] < length:
                    wav = F.pad(wav, (0, length - wav.shape[0]))
                start = random.randint(0, max(0, wav.shape[0] - length))
                return wav[start: start + length]
            except Exception:
                continue
        return torch.zeros(length)


# ------------------------------------------------------------------
# Augmentation helpers
# ------------------------------------------------------------------

def _augment(wav: torch.Tensor) -> torch.Tensor:
    r = random.randint(0, 5)
    if r == 0:   return _vol_perturb(wav)
    if r == 1:   return _add_noise(wav)
    if r == 2:   return _time_shift(wav)
    if r == 3:   return _speed_perturb(wav)
    if r == 4:   return _vol_perturb(_add_noise(wav))
    return wav

def _vol_perturb(wav):
    return wav * (10 ** random.uniform(-0.4, 0.4))

def _add_noise(wav):
    sig_p   = wav.pow(2).mean().clamp(min=1e-9)
    noise_p = sig_p / (10 ** (random.uniform(20, 50) / 10.0))
    return wav + torch.randn_like(wav) * noise_p.sqrt()

def _time_shift(wav):
    shift = random.randint(-int(0.3 * SAMPLE_RATE), int(0.3 * SAMPLE_RATE))
    return torch.roll(wav, shift)

def _speed_perturb(wav):
    rate  = random.uniform(0.88, 1.12)
    orig  = wav.shape[0]
    new_sr = max(1, int(SAMPLE_RATE * rate))
    w     = AF.resample(wav.unsqueeze(0), new_sr, SAMPLE_RATE).squeeze(0)
    if w.shape[0] >= orig:
        return w[:orig]
    return F.pad(w, (0, orig - w.shape[0]))


# ------------------------------------------------------------------
# Training loop
# ------------------------------------------------------------------

def run_training(model, train_ds, val_ds, epochs, lr, batch_size,
                 save_path, device):

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True, num_workers=0, drop_last=False)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=0)

    model = model.to(device)
    opt   = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    total_steps = max(len(train_loader) * epochs, 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=total_steps,
        pct_start=0.1, anneal_strategy='cos')
    crit  = nn.CrossEntropyLoss(ignore_index=-1)

    best_f1, best_ep = 0.0, 1
    print(f"Device: {device}  |  Train batches/epoch: {len(train_loader)}"
          f"  |  Val batches: {len(val_loader)}")
    print(f"Epochs: {epochs}  |  LR: {lr}  |  Batch: {batch_size}\n")

    for ep in range(1, epochs + 1):
        model.train()
        total_loss, n_batch = 0.0, 0
        for wavs, labels in train_loader:
            wavs, labels = wavs.to(device), labels.to(device)
            logits = model(wavs)            # (B, T, 2)
            B, T, C = logits.shape
            loss = crit(logits.reshape(B * T, C), labels.reshape(B * T))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total_loss += loss.item()
            n_batch    += 1

        avg_loss = total_loss / max(n_batch, 1)

        model.eval()
        all_p, all_l = [], []
        with torch.no_grad():
            for wavs, labels in val_loader:
                logits = model(wavs.to(device))
                preds  = logits.argmax(-1).cpu().numpy().flatten()
                labs   = labels.numpy().flatten()
                mask   = labs != -1
                all_p.extend(preds[mask])
                all_l.extend(labs[mask])

        val_f1 = f1_score(all_l, all_p, average='macro', zero_division=0) \
                 if all_l else 0.0

        tag = ''
        if val_f1 > best_f1:
            best_f1, best_ep = val_f1, ep
            torch.save(model.state_dict(), save_path)
            tag = '  <-- BEST'

        print(f"Epoch {ep:02d}/{epochs}  loss={avg_loss:.4f}"
              f"  val_F1={val_f1:.4f}{tag}")

    print(f"\nBest epoch {best_ep}  val F1 = {best_f1:.4f}")
    print(f"Weights saved -> {save_path}")

    model.load_state_dict(torch.load(save_path, map_location=device,
                                     weights_only=True))
    model.eval()
    all_p, all_l = [], []
    with torch.no_grad():
        for wavs, labels in val_loader:
            logits = model(wavs.to(device))
            preds  = logits.argmax(-1).cpu().numpy().flatten()
            labs   = labels.numpy().flatten()
            mask   = labs != -1
            all_p.extend(preds[mask])
            all_l.extend(labs[mask])
    if all_l:
        print("\nValidation classification report (best checkpoint):")
        print(classification_report(all_l, all_p,
                                    target_names=['english', 'hindi'],
                                    zero_division=0))


# ------------------------------------------------------------------
# Sanity check
# ------------------------------------------------------------------

def sanity_check(model_path: str, audio_path: str):
    if not os.path.exists(audio_path):
        return
    print("\nSanity check on:", audio_path)
    model = MultiHeadLIDModel()
    model.load_state_dict(torch.load(model_path, map_location='cpu',
                                     weights_only=True))
    model.eval()
    wav  = load_mono(audio_path)
    test = wav[:30 * SAMPLE_RATE].unsqueeze(0)
    segs = model.predict_timestamps(test, SAMPLE_RATE)
    for s, e, lang in segs:
        tag = 'EN' if lang == 'english' else 'HI'
        print(f"  {s:6.2f}s - {e:6.2f}s  [{tag}]  ({e-s:.1f}s)")


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def main():
    script_dir  = os.path.dirname(os.path.abspath(__file__))
    default_hi  = os.path.join(script_dir, 'data', 'hi', 'clips')
    default_en  = os.path.join(script_dir, 'data', 'train-clean-100')

    ap = argparse.ArgumentParser(
        description='Train MultiHeadLIDModel on real labeled Hindi/English data')
    ap.add_argument('--hindi_dir',   default=default_hi)
    ap.add_argument('--english_dir', default=default_en)
    ap.add_argument('--output',   default=os.path.join(script_dir, 'lid_model.pt'))
    ap.add_argument('--epochs',   type=int,   default=20)
    ap.add_argument('--batch',    type=int,   default=16)
    ap.add_argument('--lr',       type=float, default=1e-3)
    ap.add_argument('--val_frac', type=float, default=0.2)
    ap.add_argument('--max_files', type=int,  default=3000,
                    help='Max files per language (0=no cap)')
    ap.add_argument('--samples',   type=int,  default=4000,
                    help='Train windows sampled per epoch (random draw)')
    ap.add_argument('--cs_samples', type=int, default=2000,
                    help='Code-switched synthetic samples per epoch')
    ap.add_argument('--chunk_sec', type=float, default=3.0,
                    help='Training window size in seconds (default 3.0)')
    ap.add_argument('--stride_sec', type=float, default=2.5)
    ap.add_argument('--seed',      type=int,  default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # ---- Step 1: Discover files ----
    print("=" * 60)
    print("STEP 1  Discovering audio files")
    print("=" * 60)

    if not os.path.isdir(args.hindi_dir):
        print(f"[ERROR] Hindi dir not found: {args.hindi_dir}")
        sys.exit(1)
    if not os.path.isdir(args.english_dir):
        print(f"[ERROR] English dir not found: {args.english_dir}")
        sys.exit(1)

    hi_files = find_audio_files(args.hindi_dir,  exts=('.mp3', '.wav', '.flac'))
    en_files = find_audio_files(args.english_dir, exts=('.flac', '.wav', '.mp3'))

    print(f"  Found {len(hi_files):,} Hindi files")
    print(f"  Found {len(en_files):,} English files")

    cap = args.max_files
    if cap > 0:
        random.shuffle(hi_files)
        random.shuffle(en_files)
        # Balance to equal per class
        cap_each = min(cap, len(hi_files), len(en_files))
        hi_files = hi_files[:cap_each]
        en_files = en_files[:cap_each]
        print(f"  Balanced to {cap_each:,} files per language")

    # ---- Step 2: File-level split ----
    print()
    print("=" * 60)
    print("STEP 2  File-level train / val split  (80/20 by file)")
    print("=" * 60)

    def split_files(files, lang_idx, val_frac):
        random.shuffle(files)
        n_val = max(1, int(len(files) * val_frac))
        return ([(f, lang_idx) for f in files[n_val:]],
                [(f, lang_idx) for f in files[:n_val]])

    hi_train, hi_val = split_files(hi_files,  1, args.val_frac)
    en_train, en_val = split_files(en_files,  0, args.val_frac)

    train_files = hi_train + en_train
    val_files   = hi_val   + en_val
    random.shuffle(train_files)
    random.shuffle(val_files)

    hi_tr = sum(1 for _, l in train_files if l == 1)
    en_tr = sum(1 for _, l in train_files if l == 0)
    print(f"  Train: Hindi={hi_tr:,}  English={en_tr:,}  total={len(train_files):,}")
    print(f"  Val  : Hindi={len(hi_val):,}  English={len(en_val):,}  total={len(val_files):,}")

    # ---- Step 3: Build datasets ----
    print()
    print("=" * 60)
    print("STEP 3  Building datasets")
    print("=" * 60)

    # File-level datasets
    file_train = LIDFileDataset(
        train_files, chunk_sec=args.chunk_sec,
        augment=True, samples_per_epoch=args.samples)
    val_ds = LIDFileDataset(
        val_files, chunk_sec=args.chunk_sec,
        stride_sec=args.stride_sec, augment=False,
        samples_per_epoch=None)

    # Code-switched synthetic dataset (only for training)
    hi_train_paths = [f for f, _ in hi_train]
    en_train_paths = [f for f, _ in en_train]
    cs_train = CodeSwitchedDataset(
        hi_train_paths, en_train_paths,
        n_samples=args.cs_samples,
        chunk_sec=args.chunk_sec,
        augment=True)

    train_ds = ConcatDataset([file_train, cs_train])

    print(f"  File-level train : {len(file_train):,} samples/epoch")
    print(f"  Code-switched    : {len(cs_train):,} samples/epoch")
    print(f"  Total train      : {len(train_ds):,} samples/epoch")
    print(f"  Val              : {len(val_ds):,} windows")

    # ---- Step 4: Train ----
    print()
    print("=" * 60)
    print("STEP 4  Training MultiHeadLIDModel")
    print("=" * 60)

    model    = MultiHeadLIDModel()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}\n")

    run_training(model, train_ds, val_ds,
                 epochs=args.epochs, lr=args.lr,
                 batch_size=args.batch,
                 save_path=args.output, device=device)

    # ---- Step 5: Sanity check ----
    print()
    print("=" * 60)
    print("STEP 5  Inference sanity check")
    print("=" * 60)
    sanity_check(args.output, 'original_segment.wav')

    print()
    print("Training complete.")
    print(f"  Model saved to: {args.output}")


if __name__ == '__main__':
    main()
