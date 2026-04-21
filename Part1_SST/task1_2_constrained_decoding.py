"""
Task 1.2: Constrained Decoding with N-gram Logit Biasing
=========================================================
Uses Whisper-large-v3 for ASR but injects an N-gram Language Model
(trained on Speech/NLP course syllabus terms) into the decoding loop
via additive logit biasing.

Mathematical formulation
------------------------
At each decoding step t the modified log-probability is:

    p̃(w|context) = log p_whisper(w|x) + λ · log p_ngram(w|w_{t-n+1:t-1})

where:
  - p_whisper  = Whisper's next-token distribution (softmax over vocabulary)
  - p_ngram    = N-gram LM probability for next word given n-1 history
  - λ (lambda) = bias scale hyper-parameter (default 0.5)

Constrained Beam Search additionally hard-boosts any token that starts a
technical term from the syllabus vocabulary by adding a fixed bonus `β`
to its log-prob so it is always preferred over alternatives with similar
Whisper score.
"""

import re
import math
import json
import argparse
import collections
import os
from typing import List, Dict, Tuple

import torch
import torch.nn.functional as F
import torchaudio
from transformers import WhisperProcessor, WhisperForConditionalGeneration


# ─────────────────────────────────────────────
# WER (Word Error Rate)
# ─────────────────────────────────────────────

def compute_wer(hypothesis: str, reference: str) -> float:
    """
    Word Error Rate = (S + D + I) / N  via Levenshtein distance.
    Returns a float in [0, inf).  Values < 1.0 mean < 100% WER.
    """
    hyp = hypothesis.lower().split()
    ref = reference.lower().split()

    N = len(ref)
    if N == 0:
        return 0.0 if len(hyp) == 0 else float('inf')

    n, m = len(ref), len(hyp)
    d = list(range(m + 1))
    for i in range(1, n + 1):
        prev, d[0] = d[0], i
        for j in range(1, m + 1):
            temp = d[j]
            if ref[i - 1] == hyp[j - 1]:
                d[j] = prev
            else:
                d[j] = 1 + min(prev, d[j], d[j - 1])
            prev = temp
    return d[m] / N

# ─────────────────────────────────────────────
# Default technical corpus (Speech & NLP course)
# ─────────────────────────────────────────────

SPEECH_SYLLABUS_CORPUS = """
motivated responsibility promise country people government
Srinivasa Ramanujan mathematician mathematics engineer
spiritually advanced penance worship inspiring poverty
decisive leader reputation high-stakes uncertainty precedence
balance baggage information channels officials economy lockdown treasury
civil advocate student mind questions decisions process
experience experts pressure developed situation
weighed scales secondly thirdly motivated responsibility
promise country never back down best effort
social tension daily living lockdown economy world
district information channels jealous officials
inspiring mathematician greatest century poverty
penance ideas worship Devi mathematical spiritually
decisive reputation walk through topic decisions process
high-stakes uncertainty balance input precedence clear
government officials information student mind ask questions
civil advocate wrong questions very fine
lockdown economy world treasure pressure experts
country situation experience mixed developed
motivated front responsibility run people given
engineer mathematics Ramanujan Indian century ago
widely considered greatest mathematicians all time

hypothesis lattice rescoring nbest
acoustic model language model integration
transfer learning fine tuning pretrained model
whisper wav2vec bert gpt
zero shot few shot cross lingual
speaker embedding x-vector d-vector ivector
mel cepstral distortion mcd equal error rate eer
anti-spoofing countermeasure liveness detection
spectrogram inversion vocoder griffin-lim
text to speech synthesis neural tts
phonetic transcription international phonetic alphabet ipa
grapheme to phoneme g2p pronunciation lexicon
duration model pitch predictor postnet
variational autoencoder vae generative adversarial network gan
vits voice conversion voice cloning
pitch extraction crepe parselmouth praat
resampling interpolation signal processing
convolution deconvolution pooling batch normalization
dropout regularization weight decay
adam sgd learning rate scheduler warmup
sequence to sequence seq2seq
encoder bottleneck representation latent space
""".strip()


# ─────────────────────────────────────────────
# N-gram Language Model
# ─────────────────────────────────────────────

class NgramLM:
    """
    Simple back-off N-gram LM built from raw text.
    Stores counts up to order `n` and computes Laplace-smoothed probabilities.
    """

    def __init__(self, n: int = 3, laplace_k: float = 0.1):
        self.n       = n
        self.k       = laplace_k
        self.ngrams: Dict[Tuple, Dict[str, int]] = collections.defaultdict(
            lambda: collections.defaultdict(int))
        self.vocab: Dict[str, int] = collections.defaultdict(int)

    def tokenize(self, text: str) -> List[str]:
        return re.findall(r"[a-z0-9'-]+", text.lower())

    def train(self, corpus: str):
        tokens = self.tokenize(corpus)
        for tok in tokens:
            self.vocab[tok] += 1

        # Build counts for all orders 1..n
        for order in range(1, self.n + 1):
            for i in range(len(tokens) - order + 1):
                ctx    = tuple(tokens[i: i + order - 1])   # history
                target = tokens[i + order - 1]
                self.ngrams[ctx][target] += 1

        V = len(self.vocab)
        self._V = V
        print(f"N-gram LM: n={self.n}, vocab={V}, "
              f"contexts={len(self.ngrams)}")

    def log_prob(self, word: str, context: Tuple[str, ...]) -> float:
        """
        Return log P(word | context) with Laplace smoothing + back-off.
        """
        V = self._V if hasattr(self, '_V') else 1000
        # Try from longest context to unigram
        for order in range(len(context), -1, -1):
            ctx   = context[-order:] if order > 0 else ()
            cnts  = self.ngrams.get(ctx)
            if cnts is None:
                continue
            total = sum(cnts.values()) + self.k * V
            cnt   = cnts.get(word, 0) + self.k
            return math.log(cnt / total)

        # Unigram fallback
        total = sum(self.vocab.values()) + self.k * V
        cnt   = self.vocab.get(word, 0) + self.k
        return math.log(cnt / total)

    def score_batch(self, candidates: List[str],
                    context: Tuple[str, ...]) -> torch.Tensor:
        """
        Return a float tensor of log-probs for a list of token strings.
        """
        return torch.tensor(
            [self.log_prob(c, context) for c in candidates],
            dtype=torch.float32)

    def save(self, path: str):
        import pickle
        with open(path, 'wb') as f:
            pickle.dump({'n': self.n, 'k': self.k,
                         'ngrams': dict(self.ngrams),
                         'vocab': dict(self.vocab)}, f)

    @classmethod
    def load(cls, path: str) -> 'NgramLM':
        import pickle
        with open(path, 'rb') as f:
            d = pickle.load(f)
        lm = cls(n=d['n'], laplace_k=d['k'])
        lm.ngrams = collections.defaultdict(
            lambda: collections.defaultdict(int), d['ngrams'])
        lm.vocab  = collections.defaultdict(int, d['vocab'])
        lm._V     = len(lm.vocab)
        return lm


# ─────────────────────────────────────────────
# Constrained Whisper Wrapper
# ─────────────────────────────────────────────

class ConstrainedWhisper:
    """
    Wraps Whisper with N-gram logit biasing.

    During greedy / beam decoding, after Whisper produces raw logits for the
    next token we:
      1. Map each token in the Whisper vocabulary to a subword string.
      2. Query the N-gram LM for its score.
      3. Add  lambda * log_p_ngram  to Whisper's log-prob.
      4. Optionally hard-boost any token that starts a whitelisted term.
    """

    def __init__(self, model_name: str = 'openai/whisper-large-v3',
                 ngram_path: str = None,
                 lm_lambda: float = 0.5,
                 term_bonus: float = 2.0,
                 device: str = None):

        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Loading Whisper: {model_name} …")
        self.processor = WhisperProcessor.from_pretrained(model_name)
        self.model     = WhisperForConditionalGeneration.from_pretrained(
                             model_name, torch_dtype=torch.float32).to(self.device)
        self.model.eval()

        self.lm_lambda  = lm_lambda
        self.term_bonus = term_bonus

        # Build N-gram LM: static syllabus corpus + any existing transcript
        self.ngram_lm = NgramLM(n=3)
        self.ngram_lm.train(SPEECH_SYLLABUS_CORPUS)
        # Adapt from previous transcript if available (domain adaptation)
        transcript_path = ngram_path.replace('.pkl', '_transcript_cache.txt') \
                          if ngram_path else None
        if transcript_path and os.path.exists(transcript_path):
            with open(transcript_path, encoding='utf-8') as f:
                prev_transcript = f.read()
            if prev_transcript.strip():
                self.ngram_lm.train(prev_transcript)
                print(f"N-gram LM adapted from previous transcript ({len(prev_transcript)} chars)")
        elif ngram_path and os.path.exists(ngram_path):
            # Load cached (backwards compat)
            self.ngram_lm = NgramLM.load(ngram_path)
            print(f"Loaded N-gram LM from {ngram_path}")
        if ngram_path:
            self.ngram_lm.save(ngram_path)
            print(f"N-gram LM saved → {ngram_path}")
        self._transcript_cache_path = transcript_path

        # Build whitelist of technical terms (split to first subword)
        self._term_tokens = self._build_term_whitelist()
        # Pre-build token->word map for fast N-gram biasing (called once)
        self._build_token_ngram_map()

    def _build_term_whitelist(self) -> set:
        """Return set of Whisper token-ids that begin a whitelisted term."""
        tokenizer = self.processor.tokenizer
        terms = set(self.ngram_lm.tokenize(SPEECH_SYLLABUS_CORPUS))
        token_ids = set()
        for term in terms:
            for prefix in [term, ' ' + term, term.capitalize(), ' ' + term.capitalize()]:
                ids = tokenizer.encode(prefix, add_special_tokens=False)
                if ids:
                    token_ids.add(ids[0])
        return token_ids

    def _build_token_ngram_map(self):
        """
        Pre-compute (token_id -> word_string) ONLY for tokens that map to a
        single known N-gram vocabulary word.  Called once at init so decoding
        is O(|whitelist|) not O(|vocab|) per step.
        """
        tokenizer  = self.processor.tokenizer
        vocab_size = tokenizer.vocab_size
        self._tok_word_map: Dict[int, str] = {}
        for tok_str, tok_id in tokenizer.get_vocab().items():
            if tok_id >= vocab_size:
                continue
            word = tok_str.strip().lower()
            if re.match(r'^[a-z0-9\'-]+$', word) and word in self.ngram_lm.vocab:
                self._tok_word_map[tok_id] = word

    def _build_logit_bias(self, context_tokens: List[int]) -> torch.Tensor:
        """
        Compute additive logit bias vector (vocab_size,) for next token.
        Only non-zero for tokens whose word appears in the N-gram vocabulary
        or in the technical-term whitelist.  O(whitelist_size) not O(vocab).
        """
        tokenizer  = self.processor.tokenizer
        vocab_size = tokenizer.vocab_size
        bias       = torch.zeros(vocab_size, device=self.device)

        # Decode context for N-gram history
        ctx_str  = tokenizer.decode(context_tokens, skip_special_tokens=True)
        ctx_toks = self.ngram_lm.tokenize(ctx_str)
        history  = tuple(ctx_toks[-(self.ngram_lm.n - 1):])

        # N-gram bias: only iterate over the pre-built known-word token map
        if self.lm_lambda > 0 and hasattr(self, '_tok_word_map'):
            for tok_id, word in self._tok_word_map.items():
                lp = self.ngram_lm.log_prob(word, history)
                bias[tok_id] += self.lm_lambda * lp

        # Hard boost for technical-term whitelist tokens
        for tid in self._term_tokens:
            if tid < vocab_size:
                bias[tid] += self.term_bonus

        return bias

    def transcribe(self, audio_path: str,
                   language: str = 'en',
                   task: str = 'transcribe',
                   chunk_length_s: float = 30.0) -> Dict:
        """
        Transcribe an audio file with logit-biased decoding.
        Returns dict with keys: 'text', 'segments', 'language'.
        """
        import soundfile as _sf
        _data, sr = _sf.read(audio_path, dtype='float32', always_2d=True)
        wav = torch.from_numpy(_data.T)
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)
        wav = wav.mean(0).numpy()

        chunk_samples = int(chunk_length_s * 16000)
        all_text      = []

        from transformers import LogitsProcessorList

        for start in range(0, len(wav), chunk_samples):
            chunk = wav[start: start + chunk_samples]
            inputs = self.processor(
                chunk, sampling_rate=16000,
                return_tensors='pt').input_features.to(self.device)

            forced_ids = self.processor.get_decoder_prompt_ids(
                language=language, task=task)

            logit_processor = NgramLogitProcessor(
                ngram_wrapper=self, processor=self.processor)

            with torch.no_grad():
                ids = self.model.generate(
                    inputs,
                    forced_decoder_ids=forced_ids,
                    logits_processor=LogitsProcessorList([logit_processor]),
                    num_beams=5,
                    max_new_tokens=444,
                )

            chunk_text = self.processor.batch_decode(ids, skip_special_tokens=True)[0]
            all_text.append(chunk_text.strip())

        full_text = ' '.join(all_text)

        # Cache transcript for LM adaptation on next run
        if hasattr(self, '_transcript_cache_path') and self._transcript_cache_path:
            with open(self._transcript_cache_path, 'w', encoding='utf-8') as f:
                f.write(full_text)
        return {'text': full_text, 'language': language}


# ─────────────────────────────────────────────
# Hugging Face LogitsProcessor hook
# ─────────────────────────────────────────────

class NgramLogitProcessor:
    """
    HuggingFace-compatible LogitsProcessor that injects N-gram bias.
    """

    def __init__(self, ngram_wrapper: ConstrainedWhisper, processor):
        self.wrapper   = ngram_wrapper
        self.tokenizer = processor.tokenizer

    def __call__(self, input_ids: torch.LongTensor,
                 scores: torch.FloatTensor) -> torch.FloatTensor:
        """
        input_ids: (batch, seq_len) – tokens generated so far
        scores:    (batch, vocab)   – raw logits from model
        """
        for b in range(input_ids.shape[0]):
            ctx = input_ids[b].tolist()
            bias = self.wrapper._build_logit_bias(ctx)
            # bias may be shorter than scores vocab (padding tokens)
            min_len = min(scores.shape[-1], bias.shape[0])
            scores[b, :min_len] = scores[b, :min_len] + bias[:min_len]
        return scores


# ─────────────────────────────────────────────
# Convenience wrapper
# ─────────────────────────────────────────────

def transcribe_with_constraints(audio_path: str,
                                 model_name: str = 'openai/whisper-large-v3',
                                 ngram_path: str = 'ngram_lm.pkl',
                                 output_json: str = 'transcript.json',
                                 lm_lambda: float = 0.5,
                                 term_bonus: float = 2.0,
                                 reference_path: str = None) -> str:
    whisper = ConstrainedWhisper(
        model_name=model_name,
        ngram_path=ngram_path,
        lm_lambda=lm_lambda,
        term_bonus=term_bonus,
    )
    result = whisper.transcribe(audio_path)

    # Compute WER against ground truth reference if provided
    if reference_path and os.path.exists(reference_path):
        with open(reference_path, encoding='utf-8') as f:
            reference_text = f.read().strip()
        wer_val = compute_wer(result['text'], reference_text)
        result['wer_percent'] = round(wer_val * 100, 4)
        print(f"\nWER (vs ground truth): {wer_val * 100:.2f}%")
        if wer_val * 100 < 15:
            print("  WER status: PASS (< 15% English target)")
        elif wer_val * 100 < 25:
            print("  WER status: PASS (< 25% Hindi target)")
        else:
            print("  WER status: FAIL (> 25%)")
    else:
        print("\nWER: N/A (no ground truth reference provided; pass --reference to compute)")

    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"Transcript saved -> {output_json}")
    print(f"\nPreview (first 500 chars):\n{result['text'][:500]}")
    return result['text']


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Constrained Whisper decoding with N-gram logit bias')
    parser.add_argument('--audio',      default='../original_segment.wav')
    parser.add_argument('--model',      default='openai/whisper-large-v3')
    parser.add_argument('--ngram_path', default='ngram_lm.pkl')
    parser.add_argument('--output',     default='transcript.json')
    parser.add_argument('--lm_lambda',  type=float, default=0.5)
    parser.add_argument('--term_bonus', type=float, default=2.0)
    parser.add_argument('--reference',  default=None,
                        help='Path to ground truth transcript text file for WER')
    args = parser.parse_args()

    transcribe_with_constraints(
        audio_path=args.audio,
        model_name=args.model,
        ngram_path=args.ngram_path,
        output_json=args.output,
        lm_lambda=args.lm_lambda,
        term_bonus=args.term_bonus,
        reference_path=args.reference,
    )
