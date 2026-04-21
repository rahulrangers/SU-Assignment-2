"""
pipeline.py – Full End-to-End Pipeline
=======================================
Speech Understanding – Programming Assignment 2

Runs all four parts in sequence:

  Part 1 → Denoising → LID → Constrained Transcription
  Part 2 → IPA Conversion → Maithili Translation
  Part 3 → Voice Embedding → Synthesis → Prosody Warp
  Part 4 → Anti-Spoofing → Adversarial Attack

Usage:
  python pipeline.py                    # full run with defaults
  python pipeline.py --part 1           # only Part 1
  python pipeline.py --part 3 --skip_warp  # Part 3 without DTW warp
  python pipeline.py --help             # all options
"""

import os
import sys
import json
import argparse
import time
import torch

# ─── path setup ────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
for subdir in ['Part1_STT', 'Part2_Phonetic', 'Part3_TTS', 'Part4_Adversarial']:
    sys.path.insert(0, os.path.join(ROOT, subdir))

# ─── default paths ─────────────────────────────────────────────────────────────
DEFAULTS = {
    'original_audio':    os.path.join(ROOT, 'original_segment.wav'),
    'student_voice':     os.path.join(ROOT, 'student_voice_ref.wav'),

    # Part 1 outputs
    'denoised_audio':    os.path.join(ROOT, 'Part1_STT', 'denoised_segment.wav'),
    'lid_timestamps':    os.path.join(ROOT, 'Part1_STT', 'lid_timestamps.json'),
    'lid_model':         os.path.join(ROOT, 'Part1_STT', 'lid_model.pt'),
    'transcript_json':   os.path.join(ROOT, 'Part1_STT', 'transcript.json'),
    'ngram_lm':          os.path.join(ROOT, 'Part1_STT', 'ngram_lm.pkl'),

    # Part 2 outputs
    'ipa_transcript':    os.path.join(ROOT, 'Part2_Phonetic', 'ipa_transcript.txt'),
    'maithili_text':     os.path.join(ROOT, 'Part2_Phonetic', 'maithili_translation.txt'),

    # Part 3 outputs
    'speaker_embedding': os.path.join(ROOT, 'Part3_TTS', 'speaker_embedding.npy'),
    'raw_synthesis':     os.path.join(ROOT, 'Part3_TTS', 'raw_synthesis.wav'),
    'output_cloned':     os.path.join(ROOT, 'output_LRL_cloned.wav'),

    # Part 4 outputs
    'cm_model':          os.path.join(ROOT, 'Part4_Adversarial', 'cm_model.pt'),
    'adv_results':       os.path.join(ROOT, 'Part4_Adversarial', 'adversarial_results.json'),
}


# ─────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────

def banner(title: str):
    line = '─' * 60
    print(f"\n{line}\n  {title}\n{line}")


def step_timer(name: str):
    class _Timer:
        def __enter__(self):
            self.t0 = time.time()
            return self
        def __exit__(self, *_):
            elapsed = time.time() - self.t0
            print(f"  [Done] {name}  ({elapsed:.1f}s)")
    return _Timer()


def save_metrics(metrics: dict,
                 path: str = os.path.join(ROOT, 'pipeline_metrics.json')):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"\nMetrics saved → {path}")


# ─────────────────────────────────────────────
# Part 1
# ─────────────────────────────────────────────

def run_part1(args, metrics: dict):
    banner("Part 1 – Robust Code-Switched Transcription (STT)")

    # Task 1.3 – Denoising
    banner("Task 1.3 – Audio Denoising & Normalisation")
    from task1_3_denoising import AudioPreprocessor
    with step_timer("Denoising"):
        preprocessor = AudioPreprocessor(
            sample_rate=16000,
            use_deepfilternet=not args.no_dfn,
        )
        preprocessor.process(DEFAULTS['original_audio'], DEFAULTS['denoised_audio'])

    audio_for_asr = DEFAULTS['denoised_audio']

    # Task 1.1 – LID
    banner("Task 1.1 – Multi-Head Language Identification")
    from task1_1_lid import run_lid_inference
    with step_timer("LID inference"):
        lid_segs = run_lid_inference(
            audio_for_asr,
            model_path=DEFAULTS['lid_model'],
            output_json=DEFAULTS['lid_timestamps'],
        )
    metrics['lid_n_segments'] = len(lid_segs)
    en_segs = [s for s in lid_segs if s[2] == 'english']
    hi_segs = [s for s in lid_segs if s[2] == 'hindi']
    metrics['lid_english_segments'] = len(en_segs)
    metrics['lid_hindi_segments']   = len(hi_segs)
    print(f"  English segments: {len(en_segs)}")
    print(f"  Hindi segments:   {len(hi_segs)}")

    # Task 1.2 – Constrained transcription
    banner("Task 1.2 – Constrained Decoding (Whisper + N-gram LM)")
    from task1_2_constrained_decoding import transcribe_with_constraints
    with step_timer("Transcription"):
        transcript = transcribe_with_constraints(
            audio_path=audio_for_asr,
            model_name=args.whisper_model,
            ngram_path=DEFAULTS['ngram_lm'],
            output_json=DEFAULTS['transcript_json'],
            lm_lambda=args.lm_lambda,
            term_bonus=args.term_bonus,
        )
    metrics['transcript_chars'] = len(transcript)
    print(f"  Transcript length: {len(transcript)} chars")


# ─────────────────────────────────────────────
# Part 2
# ─────────────────────────────────────────────

def run_part2(args, metrics: dict):
    banner("Part 2 – Phonetic Mapping & Translation")

    # Task 2.1 – IPA
    banner("Task 2.1 – IPA Conversion (Hinglish → IPA)")
    from task2_1_ipa_conversion import HinglishToIPA
    with step_timer("IPA conversion"):
        converter = HinglishToIPA(
            use_lid_timestamps=True,
            lid_timestamps_path=DEFAULTS['lid_timestamps'],
        )
        ipa_text = converter.convert_from_json(
            DEFAULTS['transcript_json'],
            DEFAULTS['ipa_transcript'],
        )
    metrics['ipa_chars'] = len(ipa_text)

    # Task 2.2 – Translation
    banner("Task 2.2 – Semantic Translation (Hinglish → Maithili)")
    from task2_2_translation import HinglishToMaithili
    with step_timer("Maithili translation"):
        translator = HinglishToMaithili(model_path=args.indic_model)
        translator.translate_from_json(
            DEFAULTS['transcript_json'],
            lid_json=DEFAULTS['lid_timestamps'],
            output_path=DEFAULTS['maithili_text'],
        )
    with open(DEFAULTS['maithili_text'], encoding='utf-8') as f:
        mai_text = f.read()
    metrics['maithili_chars'] = len(mai_text)
    print(f"  Maithili text length: {len(mai_text)} chars")


# ─────────────────────────────────────────────
# Part 3
# ─────────────────────────────────────────────

def run_part3(args, metrics: dict):
    banner("Part 3 – Zero-Shot Cross-Lingual Voice Cloning (TTS)")

    # Task 3.1 – Speaker embedding
    banner("Task 3.1 – Voice Embedding Extraction")
    from task3_1_voice_embedding import extract_embedding_chunked
    with step_timer("Embedding extraction"):
        emb = extract_embedding_chunked(
            DEFAULTS['student_voice'],
            chunk_sec=5.0,
            backend=args.embed_backend,
            save_path=DEFAULTS['speaker_embedding'],
        )
    metrics['embedding_dim'] = int(emb.shape[0])
    print(f"  Embedding dimension: {emb.shape[0]}")

    # Task 3.3 – Synthesis (+ prosody warp in Task 3.2)
    banner("Task 3.3 – Voice Cloning Synthesis")
    from task3_3_synthesis import VoiceCloningTTS
    with step_timer("TTS synthesis"):
        tts = VoiceCloningTTS(
            ref_wav=DEFAULTS['student_voice'],
            speaker_emb_path=DEFAULTS['speaker_embedding'],
            backend=args.tts_backend,
        )
        tts.run(
            text_path=DEFAULTS['maithili_text'],
            output_path=DEFAULTS['output_cloned'],
            apply_prosody_warp=not args.skip_warp,
            source_ref_path=DEFAULTS['original_audio'],
        )

    if os.path.exists(DEFAULTS['output_cloned']):
        import torchaudio
        info = torchaudio.info(DEFAULTS['output_cloned'])
        dur  = info.num_frames / info.sample_rate
        metrics['output_duration_s']  = round(dur, 1)
        metrics['output_sample_rate'] = info.sample_rate
        print(f"  Output duration: {dur:.1f}s @ {info.sample_rate}Hz")

    # MCD
    if os.path.exists('Part3_TTS/mcd_result.json'):
        with open('Part3_TTS/mcd_result.json') as f:
            mcd_data = json.load(f)
        metrics['mcd_db'] = mcd_data.get('mcd_db')
        print(f"  MCD: {metrics['mcd_db']:.2f} dB  (target < 8.0 dB)")


# ─────────────────────────────────────────────
# Part 4
# ─────────────────────────────────────────────

def run_part4(args, metrics: dict):
    banner("Part 4 – Adversarial Robustness & Anti-Spoofing")

    # Task 4.1 – Anti-spoofing classifier
    banner("Task 4.1 – Anti-Spoofing Countermeasure")
    from task4_1_anti_spoofing import (build_manifest, train_anti_spoofing,
                                        classify_audio)

    bona_fide_files = [DEFAULTS['student_voice']]
    spoof_files     = [DEFAULTS['output_cloned']] if os.path.exists(
                       DEFAULTS['output_cloned']) else []

    if spoof_files:
        manifest = build_manifest(
            bona_fide_files, spoof_files,
            out_path=os.path.join(ROOT, 'Part4_Adversarial', 'spoof_manifest.json'))

        if args.train_cm:
            with step_timer("CM training"):
                train_anti_spoofing(
                    manifest, manifest,
                    feature='lfcc',
                    n_epochs=args.cm_epochs,
                    save_path=DEFAULTS['cm_model'],
                )

        # Inference demo
        for fpath, desc in [(DEFAULTS['student_voice'], 'bona fide reference'),
                             (DEFAULTS['output_cloned'],  'cloned speech')]:
            if os.path.exists(fpath):
                result = classify_audio(fpath, DEFAULTS['cm_model'])
                print(f"  {desc:30s} → {result['label']:12s}  "
                      f"(spoof_score={result['spoof_score']:.3f})")
    else:
        print("  Skipping CM: cloned audio not found yet (run Part 3 first).")

    # Task 4.2 – Adversarial noise
    banner("Task 4.2 – FGSM Adversarial Perturbation")
    from task1_1_lid import MultiHeadLIDModel
    from task4_2_adversarial_noise import FGSMAttack, extract_hindi_segment

    device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    lid_model = MultiHeadLIDModel().to(device)
    if os.path.exists(DEFAULTS['lid_model']):
        lid_model.load_state_dict(
            torch.load(DEFAULTS['lid_model'], map_location=device))
    lid_model.eval()

    with step_timer("FGSM attack"):
        segment = extract_hindi_segment(
            DEFAULTS['denoised_audio'] if os.path.exists(DEFAULTS['denoised_audio'])
            else DEFAULTS['original_audio'],
            lid_json=DEFAULTS['lid_timestamps'],
            seg_duration=5.0,
        )
        attacker = FGSMAttack(lid_model, min_snr_db=40.0)
        adv_results = attacker.find_minimum_epsilon(
            segment,
            eps_min=1e-5, eps_max=1e-1,
            n_steps=args.adv_steps,
            output_dir=os.path.join(ROOT, 'Part4_Adversarial'),
        )

    if adv_results.get('success'):
        metrics['adv_min_epsilon'] = adv_results['epsilon_min']
        metrics['adv_snr_db']      = adv_results['snr_db']
    else:
        metrics['adv_min_epsilon'] = None
        metrics['adv_snr_db']      = None


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Speech Understanding PA2 – Full Pipeline')

    # ── scope ──────────────────────────────────────────────────────────────────
    parser.add_argument('--part', type=int, choices=[1, 2, 3, 4], default=None,
                        help='Run only a specific part (default: all)')

    # ── Part 1 ─────────────────────────────────────────────────────────────────
    parser.add_argument('--whisper_model', default='openai/whisper-large-v3',
                        help='Whisper model name')
    parser.add_argument('--lm_lambda',     type=float, default=0.5)
    parser.add_argument('--term_bonus',    type=float, default=2.0)
    parser.add_argument('--no_dfn',        action='store_true',
                        help='Disable DeepFilterNet (use spectral subtraction)')

    # ── Part 2 ─────────────────────────────────────────────────────────────────
    parser.add_argument('--indic_model',
                        default='ai4bharat/indictrans2-indic-indic-1B')

    # ── Part 3 ─────────────────────────────────────────────────────────────────
    parser.add_argument('--embed_backend', choices=['xvector', 'dvector', 'ecapa'],
                        default='xvector')
    parser.add_argument('--tts_backend',   choices=['auto', 'mms', 'coqui'],
                        default='auto')
    parser.add_argument('--skip_warp',     action='store_true',
                        help='Disable DTW prosody warping')

    # ── Part 4 ─────────────────────────────────────────────────────────────────
    parser.add_argument('--train_cm',      action='store_true',
                        help='Train anti-spoofing CM model')
    parser.add_argument('--cm_epochs',     type=int, default=20)
    parser.add_argument('--adv_steps',     type=int, default=20,
                        help='Binary search steps for FGSM')

    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  Speech Understanding – Programming Assignment 2")
    print("  Target LRL: Maithili (mai)")
    print(f"  Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print("=" * 60)

    metrics  = {}
    t_global = time.time()

    parts_to_run = [args.part] if args.part else [1, 2, 3, 4]

    for part in parts_to_run:
        if part == 1:
            run_part1(args, metrics)
        elif part == 2:
            run_part2(args, metrics)
        elif part == 3:
            run_part3(args, metrics)
        elif part == 4:
            run_part4(args, metrics)

    total_time = time.time() - t_global
    metrics['total_time_s'] = round(total_time, 1)

    save_metrics(metrics)

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print(f"  Total time: {total_time:.0f}s")
    print("=" * 60)
    print("\nOutput files:")
    print(f"  Denoised audio:      {DEFAULTS['denoised_audio']}")
    print(f"  LID timestamps:      {DEFAULTS['lid_timestamps']}")
    print(f"  Transcript:          {DEFAULTS['transcript_json']}")
    print(f"  IPA transcript:      {DEFAULTS['ipa_transcript']}")
    print(f"  Maithili text:       {DEFAULTS['maithili_text']}")
    print(f"  Speaker embedding:   {DEFAULTS['speaker_embedding']}")
    print(f"  Final cloned audio:  {DEFAULTS['output_cloned']}")
    print(f"  Adv. results:        {DEFAULTS['adv_results']}")
    print(f"  Metrics:             {os.path.join(ROOT, 'pipeline_metrics.json')}")


if __name__ == '__main__':
    main()
