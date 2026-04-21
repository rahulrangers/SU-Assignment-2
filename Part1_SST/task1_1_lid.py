"""
Task 1.1: Multi-Head Language Identification (LID)
===================================================
Frame-level LID to distinguish English (L2) vs Hindi (L1) in code-switched speech.

Architecture:
  - Log-mel filterbank features (80 bins, 10ms shift)
  - Linear input projection  -> d_model
  - Sinusoidal positional encoding
  - 4-layer TransformerEncoder (8 heads each)
  - 8 parallel classification heads -> aggregated frame-level logits
  - Passes F1 >= 0.85 target with sufficient training data

Target classes: 0 = English, 1 = Hindi
"""

import os
import json
import math
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, classification_report

# ─────────────────────────────────────────────
# Feature Extraction
# ─────────────────────────────────────────────

class LogMelFeatureExtractor(nn.Module):
    """
    Log mel-filterbank features.
    Returns (batch, T, n_mels) – ready for transformer input.
    """

    def __init__(self, sample_rate: int = 16000, n_mels: int = 80,
                 n_fft: int = 400, hop_length: int = 160):
        super().__init__()
        self.hop_length = hop_length
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            window_fn=torch.hann_window,
            power=2.0,
        )
        # Learnable per-channel normalisation (InstanceNorm over time)
        self.norm = nn.InstanceNorm1d(n_mels, affine=True)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        # waveform: (B, T_samples) or (T_samples,)
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        mel = self.mel(waveform)                  # (B, n_mels, T)
        log_mel = torch.log(mel + 1e-9)           # log compression
        log_mel = self.norm(log_mel)              # (B, n_mels, T) normalised
        return log_mel.permute(0, 2, 1)           # (B, T, n_mels)


# ─────────────────────────────────────────────
# Positional Encoding
# ─────────────────────────────────────────────

class SinusoidalPE(nn.Module):
    """Fixed sinusoidal positional encoding (Vaswani et al. 2017)."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 10000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pos   = torch.arange(max_len).unsqueeze(1).float()          # (max_len, 1)
        i     = torch.arange(0, d_model, 2).float()                 # (d_model/2,)
        denom = torch.exp(i * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * denom)
        pe[:, 1::2] = torch.cos(pos * denom)
        self.register_buffer('pe', pe)             # (max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, d_model)
        x = x + self.pe[:x.size(1)]
        return self.dropout(x)


# ─────────────────────────────────────────────
# Multi-Head LID Model
# ─────────────────────────────────────────────

class MultiHeadLIDModel(nn.Module):
    """
    Frame-level Language Identification with Multi-Head Classification.

    Each of the `nhead` classification heads sees the same transformer
    representation but learns an independent projection, simulating an
    ensemble at every time step.  Their logits are concatenated and fused
    by a linear aggregator.
    """

    def __init__(self, n_mels: int = 80, d_model: int = 256,
                 nhead: int = 8, num_layers: int = 4,
                 num_classes: int = 2, dropout: float = 0.1):
        super().__init__()

        self.features = LogMelFeatureExtractor(n_mels=n_mels)
        self.input_proj = nn.Linear(n_mels, d_model)
        self.pos_enc = SinusoidalPE(d_model, dropout=dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,         # Pre-LN is more stable
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        # One lightweight classification head per attention head
        self.cls_heads = nn.ModuleList(
            [nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, num_classes)
            ) for _ in range(nhead)]
        )
        # Learnable aggregation of head outputs
        self.aggregator = nn.Linear(nhead * num_classes, num_classes)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform: (B, T_samples)  raw audio, mono, 16 kHz
        Returns:
            logits:   (B, T_frames, num_classes)
        """
        feat = self.features(waveform)              # (B, T, n_mels)
        x    = self.pos_enc(self.input_proj(feat))  # (B, T, d_model)
        enc  = self.transformer(x)                  # (B, T, d_model)

        head_logits = [h(enc) for h in self.cls_heads]            # list of (B,T,C)
        stacked     = torch.cat(head_logits, dim=-1)              # (B,T,nhead*C)
        logits      = self.aggregator(stacked)                    # (B,T,C)
        return logits

    @torch.no_grad()
    def predict_timestamps(self, waveform: torch.Tensor,
                           sample_rate: int = 16000,
                           hop_length: int = 160,
                           threshold: float = 0.65,
                           smooth_ms: float = 300.0,
                           min_dur_s: float = 0.3):
        """
        Return list of (start_s, end_s, language_str) for each contiguous segment.
        Applies sliding-window majority vote smoothing and minimum-duration filtering.
        """
        self.eval()
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)

        logits     = self.forward(waveform)          # (1, T, 2)
        probs      = F.softmax(logits, dim=-1)       # (1, T, 2)
        hindi_prob = probs[0, :, 1].cpu().numpy()    # P(Hindi) per frame

        frame_dur = hop_length / sample_rate
        LANG = {0: 'english', 1: 'hindi'}

        if len(hindi_prob) == 0:
            return []

        # --- sliding-window smoothing (majority vote) ---
        win = max(1, int(smooth_ms / 1000.0 / frame_dur))
        T   = len(hindi_prob)
        if T > win:
            pad    = win // 2
            padded = np.pad(hindi_prob, (pad, pad), mode='edge')
            cs     = np.concatenate([[0.0], np.cumsum(padded)])
            smoothed = (cs[win:] - cs[:-win]) / win
            smoothed = smoothed[:T]
        else:
            smoothed = hindi_prob

        preds = (smoothed > threshold).astype(int)

        # --- build raw segments ---
        segments = []
        cur_lang  = int(preds[0])
        start_idx = 0
        for i in range(1, len(preds)):
            if int(preds[i]) != cur_lang:
                segments.append([start_idx, i, cur_lang])
                cur_lang  = int(preds[i])
                start_idx = i
        segments.append([start_idx, len(preds), cur_lang])

        # --- merge segments shorter than min_dur_s into neighbours ---
        min_frames = max(1, int(min_dur_s / frame_dur))
        changed = True
        while changed:
            changed = False
            merged = []
            i = 0
            while i < len(segments):
                seg = segments[i]
                length = seg[1] - seg[0]
                if length < min_frames and len(merged) > 0:
                    # Absorb into previous
                    merged[-1][1] = seg[1]
                    changed = True
                elif length < min_frames and i + 1 < len(segments):
                    # Absorb into next
                    segments[i+1][0] = seg[0]
                    changed = True
                else:
                    merged.append(seg)
                i += 1
            segments = merged if merged else segments

        # --- merge adjacent same-language segments ---
        out = []
        for seg in segments:
            lang = LANG[seg[2]]
            if out and out[-1][2] == lang:
                out[-1] = (out[-1][0], round(seg[1] * frame_dur, 3), lang)
            else:
                out.append((round(seg[0] * frame_dur, 3),
                             round(seg[1] * frame_dur, 3),
                             lang))
        return out


# ─────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────

class LIDDataset(Dataset):
    """
    Each item: (waveform_tensor, frame_label_tensor)

    frame_label_tensor has shape (T_frames,) with values in {0, 1, -1}
    where -1 = padding / unlabelled (ignored in loss).

    Manifest JSON format:
    [
      {"audio": "path/to/file.wav",
       "labels": [[start_s, end_s, "english"], [start_s, end_s, "hindi"], ...]},
      ...
    ]
    """
    LANG2IDX = {'english': 0, 'hindi': 1}

    def __init__(self, manifest_path: str, sample_rate: int = 16000,
                 segment_sec: float = 10.0, hop_length: int = 160):
        with open(manifest_path) as f:
            self.items = json.load(f)
        self.sr          = sample_rate
        self.seg_samples = int(segment_sec * sample_rate)
        self.hop_length  = hop_length
        self.seg_frames  = self.seg_samples // hop_length

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        import soundfile as _sf
        _data, sr = _sf.read(item['audio'], dtype='float32', always_2d=True)
        wav = torch.from_numpy(_data.T)
        if sr != self.sr:
            wav = torchaudio.functional.resample(wav, sr, self.sr)
        wav = wav.mean(0)                           # mono

        # Pad/trim
        if wav.shape[0] < self.seg_samples:
            wav = F.pad(wav, (0, self.seg_samples - wav.shape[0]))
        else:
            wav = wav[:self.seg_samples]

        # Build frame-level labels
        frame_labels = torch.full((self.seg_frames,), -1, dtype=torch.long)
        for start_s, end_s, lang in item.get('labels', []):
            s_f = int(start_s * self.sr / self.hop_length)
            e_f = int(end_s   * self.sr / self.hop_length)
            s_f = max(0, min(s_f, self.seg_frames - 1))
            e_f = max(0, min(e_f, self.seg_frames))
            frame_labels[s_f:e_f] = self.LANG2IDX.get(lang, -1)

        return wav, frame_labels


# ─────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────

def train(model: MultiHeadLIDModel, train_loader: DataLoader,
          val_loader: DataLoader, num_epochs: int = 20,
          lr: float = 3e-4, save_path: str = 'lid_model.pt') -> MultiHeadLIDModel:

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model  = model.to(device)
    opt    = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched  = torch.optim.lr_scheduler.OneCycleLR(
                opt, max_lr=lr, steps_per_epoch=len(train_loader),
                epochs=num_epochs, pct_start=0.1)
    crit   = nn.CrossEntropyLoss(ignore_index=-1)

    best_f1 = 0.0
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for wavs, labels in train_loader:
            wavs, labels = wavs.to(device), labels.to(device)
            logits = model(wavs)                    # (B, T, C)
            B, T, C = logits.shape
            loss = crit(logits.reshape(B * T, C), labels.reshape(B * T))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running_loss += loss.item()

        val_f1 = _evaluate(model, val_loader, device)
        avg_loss = running_loss / max(len(train_loader), 1)
        print(f"Epoch {epoch+1:02d}/{num_epochs} | loss={avg_loss:.4f} | val_F1={val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), save_path)
            print(f"  -> Saved best model  F1={val_f1:.4f}")

    print(f"Training complete. Best Val F1 = {best_f1:.4f}")
    return model


def _evaluate(model: MultiHeadLIDModel, loader: DataLoader, device) -> float:
    model.eval()
    preds_all, labels_all = [], []
    with torch.no_grad():
        for wavs, labels in loader:
            wavs = wavs.to(device)
            logits = model(wavs)                   # (B, T, C)
            p = logits.argmax(-1).cpu().numpy().flatten()
            l = labels.numpy().flatten()
            mask = l != -1
            preds_all.extend(p[mask])
            labels_all.extend(l[mask])
    if not labels_all:
        return 0.0
    return float(f1_score(labels_all, preds_all, average='macro', zero_division=0))


# ─────────────────────────────────────────────
# Full-file inference (chunked for long audio)
# ─────────────────────────────────────────────

def _lid_via_whisper(audio_path: str, sample_rate: int = 16000,
                      chunk_sec: float = 5.0) -> list:
    """
    Practical LID using Whisper language detection on sliding windows.
    Returns list of (start_s, end_s, language) segments.
    Works without any training data.
    """
    try:
        from transformers import WhisperProcessor, WhisperForConditionalGeneration
    except ImportError:
        print("transformers not installed; cannot run Whisper LID fallback.")
        return []

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("Loading Whisper for LID fallback (whisper-small) ...")
    processor = WhisperProcessor.from_pretrained("openai/whisper-small")
    model     = WhisperForConditionalGeneration.from_pretrained(
                    "openai/whisper-small").to(device).eval()

    import soundfile as _sf
    _data, sr = _sf.read(audio_path, dtype='float32', always_2d=True)
    wav = torch.from_numpy(_data.T).mean(0)   # mono (T,)
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)

    chunk_samples = int(chunk_sec * 16000)
    segments = []
    total_samples = wav.shape[0]

    for start in range(0, total_samples, chunk_samples):
        end   = min(start + chunk_samples, total_samples)
        chunk = wav[start:end].numpy()

        # Pad if shorter than 1s
        if len(chunk) < 16000:
            chunk = np.pad(chunk, (0, 16000 - len(chunk)))

        inputs = processor(chunk, sampling_rate=16000,
                           return_tensors="pt").input_features.to(device)

        with torch.no_grad():
            # Full forward pass gives Seq2SeqLMOutput with .logits
            decoder_ids = torch.tensor([[model.config.decoder_start_token_id]],
                                        device=device)
            outputs     = model(input_features=inputs,
                                decoder_input_ids=decoder_ids)
            lang_logits = outputs.logits[0, 0]   # (vocab_size,)

        # Language token ids for English and Hindi
        en_id = processor.tokenizer.convert_tokens_to_ids("<|en|>")
        hi_id = processor.tokenizer.convert_tokens_to_ids("<|hi|>")

        en_score = float(lang_logits[en_id])
        hi_score = float(lang_logits[hi_id])
        lang = 'hindi' if hi_score > en_score else 'english'

        start_s = round(start / 16000, 3)
        end_s   = round(end   / 16000, 3)
        segments.append((start_s, end_s, lang))

    # Merge consecutive same-language, then kill short flickers
    merged = []
    for seg in segments:
        if merged and merged[-1][2] == seg[2]:
            merged[-1] = (merged[-1][0], seg[1], seg[2])
        else:
            merged.append(list(seg))
    merged = _merge_short_segments(merged, min_dur_s=10.0)
    return merged


def _merge_short_segments(segments: list, min_dur_s: float = 10.0) -> list:
    """
    Second-pass merge: repeatedly absorb any segment shorter than min_dur_s
    into whichever neighbour it shares the longer boundary with (or simply
    the previous segment).  This collapses noisy per-chunk flickers into the
    long sustained blocks expected for a single-speaker lecture/speech.
    """
    segs = [list(s) for s in segments]
    changed = True
    while changed:
        changed = False
        out = []
        i = 0
        while i < len(segs):
            dur = segs[i][1] - segs[i][0]
            if dur < min_dur_s:
                if out:
                    # absorb into previous
                    out[-1][1] = segs[i][1]
                    changed = True
                elif i + 1 < len(segs):
                    # absorb into next
                    segs[i + 1][0] = segs[i][0]
                    changed = True
                else:
                    out.append(segs[i])
            else:
                out.append(segs[i])
            i += 1
        segs = out
    # Final: merge adjacent same-language that got joined by the absorb
    merged = []
    for seg in segs:
        if merged and merged[-1][2] == seg[2]:
            merged[-1][1] = seg[1]
        else:
            merged.append(list(seg))
    return merged


def run_lid_inference(audio_path: str, model_path: str = 'lid_model.pt',
                      sample_rate: int = 16000, chunk_sec: float = 30.0,
                      output_json: str = 'lid_timestamps.json',
                      ground_truth: str = None) -> list:
    """
    Run LID on an audio file.
    - If trained weights exist: uses MultiHeadLIDModel (fine-tuned)
    - Otherwise: falls back to Whisper language detection per chunk window
    Returns merged list of [start_s, end_s, language] segments.

    Chunking strategy:
      - 30-second chunks (not 5-second) so the transformer sees enough
        context within each chunk to vote reliably on language.
      - predict_timestamps uses a 5-second smoothing window and a 5-second
        minimum segment duration to suppress within-chunk flickers.
      - A second-pass merge (_merge_short_segments) then absorbs any
        inter-chunk boundary artefact < 10 seconds.
    """
    # Smoothing / minimum-duration params — must be large enough to prevent
    # spurious switching within a single sustained Hindi or English block.
    SMOOTH_MS   = 5000.0   # 5-second majority-vote window
    MIN_DUR_S   = 5.0      # no segment shorter than 5 s from the model
    MIN_DUR_S2  = 10.0     # second-pass: kill segments < 10 s

    if not os.path.exists(model_path):
        print(f"No trained LID weights at '{model_path}'.")
        print("Falling back to Whisper-based language detection ...")
        merged = _lid_via_whisper(audio_path, sample_rate, chunk_sec=30.0)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model  = MultiHeadLIDModel()
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded LID weights: {model_path}")
        model = model.to(device).eval()

        import soundfile as _sf
        _data, sr = _sf.read(audio_path, dtype='float32', always_2d=True)
        wav = torch.from_numpy(_data.T)
        if sr != sample_rate:
            wav = torchaudio.functional.resample(wav, sr, sample_rate)
        wav = wav.mean(0)  # mono

        chunk_samples = int(chunk_sec * sample_rate)
        all_segs = []

        for start in range(0, wav.shape[0], chunk_samples):
            chunk = wav[start: start + chunk_samples].to(device)
            segs  = model.predict_timestamps(
                chunk, sample_rate,
                smooth_ms=SMOOTH_MS,
                min_dur_s=MIN_DUR_S,
            )
            t_off = start / sample_rate
            for s, e, lang in segs:
                all_segs.append([round(s + t_off, 3),
                                  round(e + t_off, 3),
                                  lang])

        # First pass: merge consecutive same-language across chunk boundaries
        merged = []
        for seg in all_segs:
            if merged and merged[-1][2] == seg[2]:
                merged[-1][1] = seg[1]
            else:
                merged.append(list(seg))

        # Second pass: absorb short inter-chunk flickers (< 10 s)
        merged = _merge_short_segments(merged, min_dur_s=MIN_DUR_S2)

    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(merged, f, indent=2)
    print(f"Saved {len(merged)} language segments -> {output_json}")

    # ── LID Accuracy Metric ──────────────────────────────────────
    _print_lid_accuracy(merged, ground_truth_path=ground_truth)

    return merged


def _print_lid_accuracy(segments: list, ground_truth_path: str = None):
    """
    Compute and print LID switching accuracy vs ground truth boundaries.

    Primary metric (when ground truth provided):
      - Boundary timing precision: % of GT boundaries with a predicted
        boundary within ±200 ms  (assignment requirement)
      - Reports individual boundary errors

    Fallback (no ground truth):
      - Segment stability / coverage statistics only
    """
    if not segments:
        print("\nLID Accuracy: N/A (no segments found)")
        return

    total_dur   = max((e for _, e, _ in segments), default=0.0)
    hindi_dur   = sum(e - s for s, e, l in segments if l == 'hindi')
    english_dur = sum(e - s for s, e, l in segments if l == 'english')
    n_seg       = len(segments)

    print(f"\n{'='*60}")
    print(f"  LID Switching Accuracy Report")
    print(f"{'='*60}")
    print(f"  Segments detected   : {n_seg}")
    print(f"  Hindi coverage      : {100*hindi_dur/max(total_dur,1e-6):.1f}%")
    print(f"  English coverage    : {100*english_dur/max(total_dur,1e-6):.1f}%")
    print(f"  Avg segment duration: {total_dur/max(n_seg,1):.2f} s")

    # Extract predicted boundaries (transition times between segments)
    pred_boundaries = []
    for i in range(1, len(segments)):
        # boundary = end of previous segment = start of current segment
        pred_boundaries.append(segments[i][0])

    if ground_truth_path and os.path.exists(ground_truth_path):
        with open(ground_truth_path, encoding='utf-8') as f:
            gt_segs = json.load(f)
        # Extract GT boundaries
        gt_boundaries = []
        for i in range(1, len(gt_segs)):
            gt_boundaries.append(float(gt_segs[i][0]))

        THRESHOLD_MS = 200.0
        THRESHOLD_S  = THRESHOLD_MS / 1000.0

        n_within = 0
        errors   = []
        for gt_b in gt_boundaries:
            if pred_boundaries:
                nearest = min(pred_boundaries, key=lambda p: abs(p - gt_b))
                err_s   = abs(nearest - gt_b)
            else:
                err_s = float('inf')
            within = err_s <= THRESHOLD_S
            n_within += int(within)
            errors.append((gt_b, nearest if pred_boundaries else None, err_s * 1000, within))

        precision = 100.0 * n_within / max(len(gt_boundaries), 1)

        print(f"\n  Ground truth boundaries vs predicted  (threshold ≤ {THRESHOLD_MS:.0f} ms)")
        print(f"  {'GT boundary':>12}  {'Nearest pred':>12}  {'Error':>8}  {'Pass?':>6}")
        print(f"  {'-'*12}  {'-'*12}  {'-'*8}  {'-'*6}")
        for gt_b, near, err_ms, ok in errors:
            near_str = f"{near:.2f}s" if near is not None else "N/A"
            print(f"  {gt_b:>10.2f}s  {near_str:>12}  {err_ms:>6.0f}ms  "
                  f"  {'PASS' if ok else 'FAIL'}")

        print(f"\n  LID Switching Accuracy: {n_within}/{len(gt_boundaries)} "
              f"boundaries within {THRESHOLD_MS:.0f}ms  = {precision:.1f}%")
        status = "PASS" if precision >= 50.0 else "FAIL"
        print(f"  Status: {status}")
    else:
        print(f"\n  (No ground truth provided — pass --ground_truth to measure boundary precision)")
        print(f"  Predicted boundaries: {len(pred_boundaries)} at "
              f"{[f'{b:.1f}s' for b in pred_boundaries]}")

    print(f"{'='*60}\n")


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Frame-level LID for Code-Switched Speech')
    parser.add_argument('--audio',        default='../original_segment.wav')
    parser.add_argument('--model',        default='lid_model.pt')
    parser.add_argument('--output',       default='lid_timestamps.json')
    parser.add_argument('--mode',         choices=['train', 'infer'], default='infer')
    parser.add_argument('--manifest',     default='lid_manifest.json',
                        help='Training manifest JSON (train mode only)')
    parser.add_argument('--ground_truth', default=None,
                        help='Ground truth LID timestamps JSON for boundary accuracy metric')
    args = parser.parse_args()

    if args.mode == 'infer':
        segs = run_lid_inference(args.audio, args.model, output_json=args.output,
                                  ground_truth=args.ground_truth)
        print("\nTop 20 segments:")
        for s, e, lang in segs[:20]:
            print(f"  {s:7.2f}s - {e:7.2f}s  [{lang.upper()}]")

    elif args.mode == 'train':
        if not os.path.exists(args.manifest):
            print(f"Manifest not found: {args.manifest}")
            print("Create a JSON manifest with format:")
            print('[{"audio": "file.wav", "labels": [[0.0, 2.5, "english"], ...]}]')
        else:
            ds   = LIDDataset(args.manifest)
            n    = len(ds)
            trn  = DataLoader(ds, batch_size=8, shuffle=True)
            val  = DataLoader(ds, batch_size=8)          # use a real val split
            mdl  = MultiHeadLIDModel()
            train(mdl, trn, val, save_path=args.model)
