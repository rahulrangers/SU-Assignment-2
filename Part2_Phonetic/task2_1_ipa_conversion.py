"""
Task 2.1: IPA Unified Representation for Code-Switched (Hinglish) Text
========================================================================
Standard G2P tools fail on code-switching because they assume a single
language.  This module implements a two-stage pipeline:

  1. Per-word language detection (English vs Hindi) using script analysis
     + an optional fast LID model.
  2. Language-specific G2P:
       - English  → phonemizer / epitran (ipa, en-us) with fallback dict
       - Hindi    → custom Devanagari-to-IPA rules (based on IAST)

Result: a single IPA string representing the entire utterance, with
        language-boundary markers  [EN]...[/EN]  and  [HI]...[/HI].
"""

import re
import json
import argparse
from typing import List, Tuple, Dict

# ─────────────────────────────────────────────
# Hindi Devanagari → IPA mapping
# (Based on ISO 15919 / IPA transcription conventions for Modern Hindi)
# ─────────────────────────────────────────────

# Vowels (independent)
HINDI_VOWEL_MAP: Dict[str, str] = {
    'अ': 'ə', 'आ': 'aː', 'इ': 'ɪ', 'ई': 'iː', 'उ': 'ʊ', 'ऊ': 'uː',
    'ए': 'eː', 'ऐ': 'æː', 'ओ': 'oː', 'औ': 'ɔː', 'ऋ': 'rɪ',
    'अं': 'əŋ', 'अः': 'əh',
}

# Vowel matras (dependent vowel signs)
HINDI_MATRA_MAP: Dict[str, str] = {
    'ा': 'aː', 'ि': 'ɪ', 'ी': 'iː', 'ु': 'ʊ', 'ू': 'uː',
    'े': 'eː', 'ै': 'æː', 'ो': 'oː', 'ौ': 'ɔː', 'ृ': 'rɪ',
    'ं': 'ŋ',  'ः': 'h',  '्': '',   # halant (virama) = no vowel
    'ँ': '̃',                          # chandrabindu (nasalisation)
}

# Consonants
HINDI_CONSONANT_MAP: Dict[str, str] = {
    'क': 'k',  'ख': 'kʰ', 'ग': 'ɡ',  'घ': 'ɡʱ', 'ङ': 'ŋ',
    'च': 'tʃ', 'छ': 'tʃʰ','ज': 'dʒ', 'झ': 'dʒʱ','ञ': 'ɲ',
    'ट': 'ʈ',  'ठ': 'ʈʰ', 'ड': 'ɖ',  'ढ': 'ɖʱ', 'ण': 'ɳ',
    'त': 't',  'थ': 'tʰ', 'द': 'd',  'ध': 'dʱ', 'न': 'n',
    'प': 'p',  'फ': 'pʰ', 'ब': 'b',  'भ': 'bʱ', 'म': 'm',
    'य': 'j',  'र': 'r',  'ल': 'l',  'व': 'ʋ',
    'श': 'ʃ',  'ष': 'ʂ',  'स': 's',  'ह': 'ɦ',
    'क्ष': 'kʃ', 'त्र': 'tr', 'ज्ञ': 'dʒɲ',
    # Nuqta variants (Urdu-influenced)
    'क़': 'q',  'ख़': 'x',  'ग़': 'ɣ',  'ज़': 'z',  'फ़': 'f',
    'ड़': 'ɽ',  'ढ़': 'ɽʱ',
}

# Transliterated Roman-Hindi words that appear in code-switched text
# (common spoken Hindi in Roman script)
ROMAN_HINDI_IPA: Dict[str, str] = {
    'aur': 'ɔːr',   'hai': 'hɛː',   'hain': 'hɛ̃ː',
    'ka': 'kaː',    'ki': 'kiː',    'ke': 'keː',    'ko': 'koː',
    'ek': 'eːk',    'do': 'doː',    'toh': 'toː',   'yeh': 'jeː',
    'woh': 'ʋoː',   'main': 'mɛ̃ː', 'hum': 'ɦʊm',  'aap': 'aːp',
    'nahi': 'nɐɦĩː', 'nahin': 'nɐɦĩː', 'matlab': 'mɐtlɐb',
    'matlab': 'mɐtlɐb', 'seedha': 'siːdʱaː',
    'samajh': 'sɐmɐdʒʰ', 'bolna': 'boːlnaː',
    'dekho': 'deːkʰoː', 'suno': 'sʊnoː',
    'pehle': 'pɛɦleː', 'baad': 'baːd',
    'lekin': 'leːkɪn', 'toh': 'toː',
    'isliye': 'ɪslɪjeː', 'kyunki': 'kjʊŋkɪ',
    'phir': 'pʰɪr', 'sab': 'sɐb', 'kuch': 'kʊtʃ',
    'bhi': 'bʰɪ', 'ab': 'ɐb', 'par': 'pɐr',
    'abhi': 'ɐbʰiː', 'sirf': 'sɪrf',
    'accha': 'ɐtʃtʃʰaː', 'thik': 'tʰiːk',
}


# ─────────────────────────────────────────────
# English IPA lookup (CMU dict + fallback)
# ─────────────────────────────────────────────

# Minimal technical term IPA dictionary (fallback when phonemizer unavailable)
ENGLISH_TECH_IPA: Dict[str, str] = {
    'stochastic':   'stəˈkæstɪk',
    'cepstrum':     'ˈsɛpstrəm',
    'cepstral':     'ˈsɛpstrəl',
    'spectrogram':  'ˈspɛktrəɡræm',
    'filterbank':   'ˈfɪltəbæŋk',
    'formant':      'ˈfɔːrmænt',
    'gaussian':     'ˈɡaʊsiən',
    'phoneme':      'ˈfoʊniːm',
    'phonetic':     'fəˈnɛtɪk',
    'phonology':    'fəˈnɒlədʒi',
    'morphology':   'mɔːrˈfɒlədʒi',
    'prosody':      'ˈprɒsədi',
    'intonation':   'ɪntəˈneɪʃən',
    'acoustic':     'əˈkuːstɪk',
    'frequency':    'ˈfriːkwənsi',
    'amplitude':    'ˈæmplɪtjuːd',
    'wavelength':   'ˈweɪvlɛŋθ',
    'transformer':  'trænsˈfɔːrmər',
    'attention':    'əˈtɛnʃən',
    'encoder':      'ɛnˈkoʊdər',
    'decoder':      'diːˈkoʊdər',
    'recurrent':    'rɪˈkɜːrənt',
    'convolutional':'kɒnvəˈluːʃənl',
    'perplexity':   'pərˈplɛksɪti',
    'entropy':      'ˈɛntrəpi',
    'dereverberation': 'diːrɪˌvɜːrbəˈreɪʃən',
    'beamforming':  'ˈbiːmfɔːrmɪŋ',
    'viterbi':      'vɪˈtɜːrbi',
    'bigram':       'ˈbaɪɡræm',
    'trigram':      'ˈtraɪɡræm',
    'tokenization': 'toʊkənaɪˈzeɪʃən',
}


class EnglishG2P:
    """
    English grapheme-to-phoneme conversion.
    Priority order:
      1. phonemizer (espeak-ng backend)
      2. epitran (ipa-eng-Latn)
      3. Technical term dictionary
      4. Character-level fallback
    """

    def __init__(self):
        self._backend = None
        # Try phonemizer first
        try:
            from phonemizer import phonemize
            from phonemizer.backend import EspeakBackend
            EspeakBackend.set_language_switch('remove-flags')
            self._phonemize = phonemize
            self._backend   = 'phonemizer'
            print("EnglishG2P: using phonemizer (espeak-ng)")
        except Exception:
            pass

        # Fallback: epitran
        if self._backend is None:
            try:
                import epitran
                self._epi     = epitran.Epitran('eng-Latn')
                self._backend = 'epitran'
                print("EnglishG2P: using epitran")
            except Exception:
                self._backend = 'dictionary'
                print("EnglishG2P: using dictionary fallback")

    def convert(self, text: str) -> str:
        text = text.lower().strip()
        if self._backend == 'phonemizer':
            try:
                return self._phonemize(
                    text, language='en-us',
                    backend='espeak', with_stress=True,
                    language_switch='remove-flags'
                )
            except Exception:
                pass
        if self._backend == 'epitran':
            try:
                return self._epi.transliterate(text)
            except Exception:
                pass
        # Dictionary / character fallback
        words = text.split()
        ipa_words = []
        for w in words:
            w_clean = re.sub(r'[^a-z]', '', w)
            if w_clean in ENGLISH_TECH_IPA:
                ipa_words.append(ENGLISH_TECH_IPA[w_clean])
            else:
                # Simple naive mapping for common patterns
                ipa_words.append(self._naive_en_ipa(w_clean))
        return ' '.join(ipa_words)

    @staticmethod
    def _naive_en_ipa(word: str) -> str:
        """Very simple English pronunciation rules as last resort."""
        replacements = [
            ('tion', 'ʃən'), ('sion', 'ʒən'), ('ck', 'k'), ('ph', 'f'),
            ('gh', 'ɡ'),     ('th', 'ð'),     ('sh', 'ʃ'), ('ch', 'tʃ'),
            ('wh', 'w'),     ('ng', 'ŋ'),     ('ee', 'iː'),('oo', 'uː'),
            ('ou', 'aʊ'),    ('ai', 'eɪ'),    ('ay', 'eɪ'),('oi', 'ɔɪ'),
            ('ea', 'iː'),    ('ie', 'iː'),    ('ue', 'uː'),
        ]
        for pat, ipa in replacements:
            word = word.replace(pat, ipa)
        return word


# ─────────────────────────────────────────────
# Hindi G2P
# ─────────────────────────────────────────────

class HindiG2P:
    """
    Converts Devanagari Hindi text to IPA.
    Also handles Roman-script Hindi (code-switched Hinglish).
    """

    def __init__(self):
        self.vowels      = HINDI_VOWEL_MAP
        self.matras      = HINDI_MATRA_MAP
        self.consonants  = HINDI_CONSONANT_MAP
        self.roman_hindi = ROMAN_HINDI_IPA

        # Try epitran for Devanagari Hindi
        self._epitran = None
        try:
            import epitran
            self._epitran = epitran.Epitran('hin-Deva')
        except Exception:
            pass

    def is_devanagari(self, text: str) -> bool:
        return bool(re.search('[\u0900-\u097F]', text))

    def convert_devanagari(self, text: str) -> str:
        """Convert Devanagari string to IPA."""
        if self._epitran:
            try:
                return self._epitran.transliterate(text)
            except Exception:
                pass
        # Rule-based fallback
        return self._rule_based_deva(text)

    def _rule_based_deva(self, text: str) -> str:
        """Rule-based Devanagari → IPA."""
        result = []
        i = 0
        while i < len(text):
            ch = text[i]
            # Check 2-char sequences first (conjuncts, nuqta)
            if i + 1 < len(text):
                bigram = text[i:i+2]
                if bigram in self.consonants:
                    result.append(self.consonants[bigram])
                    i += 2
                    # Default inherent vowel 'ə' unless followed by matra/virama
                    if i < len(text) and text[i] not in self.matras:
                        result.append('ə')
                    continue

            if ch in self.consonants:
                result.append(self.consonants[ch])
                # Check for following matra
                if i + 1 < len(text) and text[i+1] in self.matras:
                    result.append(self.matras[text[i+1]])
                    i += 2
                else:
                    result.append('ə')   # inherent vowel
                    i += 1
            elif ch in self.vowels:
                result.append(self.vowels[ch])
                i += 1
            elif ch in self.matras:
                result.append(self.matras[ch])
                i += 1
            elif ch == ' ':
                result.append(' ')
                i += 1
            else:
                result.append(ch)
                i += 1
        return ''.join(result)

    def convert_roman_hindi(self, text: str) -> str:
        """Convert Roman-script Hindi (Hinglish) words to IPA."""
        words = text.lower().split()
        ipa   = []
        for w in words:
            w_clean = re.sub(r'[^a-z]', '', w)
            if w_clean in self.roman_hindi:
                ipa.append(self.roman_hindi[w_clean])
            else:
                ipa.append(w_clean)  # keep as-is if unknown
        return ' '.join(ipa)

    def convert(self, text: str) -> str:
        if self.is_devanagari(text):
            return self.convert_devanagari(text)
        else:
            return self.convert_roman_hindi(text)


# ─────────────────────────────────────────────
# Language detection for individual words
# ─────────────────────────────────────────────

def detect_word_language(word: str) -> str:
    """
    Heuristic per-word language detection.
    Returns 'hindi' or 'english'.
    """
    # Devanagari script → definitely Hindi
    if re.search('[\u0900-\u097F]', word):
        return 'hindi'
    # Common Roman-script Hindi words
    word_lower = re.sub(r'[^a-z]', '', word.lower())
    if word_lower in ROMAN_HINDI_IPA:
        return 'hindi'
    # Default: English
    return 'english'


# ─────────────────────────────────────────────
# Main converter: Code-Switched → IPA
# ─────────────────────────────────────────────

class HinglishToIPA:
    """
    Converts a code-switched Hinglish transcript to a unified IPA string.

    Optionally uses LID timestamps (from Task 1.1) for more accurate
    language boundary detection.

    Output format:
        [EN]dhe stəˈkæstɪk ˈprɒsɛs[/EN] [HI]eːk ɡɔːsɪən[/HI]
    """

    def __init__(self, use_lid_timestamps: bool = False,
                 lid_timestamps_path: str = None):
        self.en_g2p  = EnglishG2P()
        self.hi_g2p  = HindiG2P()
        self.lid_ts  = []
        if use_lid_timestamps and lid_timestamps_path:
            with open(lid_timestamps_path) as f:
                self.lid_ts = json.load(f)

    def convert_segment(self, text: str, language: str) -> str:
        """Convert a monolingual segment to IPA with language tags."""
        if language == 'hindi':
            ipa = self.hi_g2p.convert(text)
            return f'[HI]{ipa}[/HI]'
        else:
            ipa = self.en_g2p.convert(text)
            return f'[EN]{ipa}[/EN]'

    def convert_sentence(self, text: str) -> str:
        """
        Convert a full code-switched sentence to IPA.
        Splits on word boundaries and detects per-word language.
        Merges consecutive same-language words into segments.
        """
        # Tokenise, preserving punctuation
        tokens = re.findall(r'[\u0900-\u097F]+|[a-zA-Z]+|[^\w\s]|\s+', text)

        segments: List[Tuple[str, str]] = []    # (word, language)
        for tok in tokens:
            if re.match(r'\s+', tok):
                continue
            if re.match(r'[^\w]', tok):
                if segments:
                    segments[-1] = (segments[-1][0] + tok, segments[-1][1])
                continue
            lang = detect_word_language(tok)
            segments.append((tok, lang))

        # Merge consecutive same-language groups
        groups: List[Tuple[str, str]] = []
        for word, lang in segments:
            if groups and groups[-1][1] == lang:
                groups[-1] = (groups[-1][0] + ' ' + word, lang)
            else:
                groups.append((word, lang))

        ipa_parts = [self.convert_segment(grp_text, lang)
                     for grp_text, lang in groups]
        return ' '.join(ipa_parts)

    def convert_transcript(self, transcript: str,
                           output_path: str = 'ipa_transcript.txt') -> str:
        """
        Process a full transcript (possibly multi-line).
        Returns the unified IPA string.
        """
        lines    = transcript.strip().split('\n')
        ipa_lines = [self.convert_sentence(line) for line in lines if line.strip()]
        result   = '\n'.join(ipa_lines)

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(result)
        print(f"IPA transcript saved → {output_path}")
        return result

    def convert_from_json(self, transcript_json: str,
                          output_path: str = 'ipa_transcript.txt') -> str:
        """Load transcript from JSON (output of Task 1.2) and convert."""
        with open(transcript_json, encoding='utf-8') as f:
            data = json.load(f)
        text = data.get('text', '')
        return self.convert_transcript(text, output_path)


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Code-Switched Hinglish → IPA Conversion')
    parser.add_argument('--transcript', default='../Part1_STT/transcript.json',
                        help='JSON transcript from Task 1.2')
    parser.add_argument('--text', default=None,
                        help='Direct text input (overrides --transcript)')
    parser.add_argument('--output',     default='ipa_transcript.txt')
    parser.add_argument('--lid_timestamps', default=None,
                        help='LID timestamps JSON from Task 1.1 (optional)')
    args = parser.parse_args()

    converter = HinglishToIPA(
        use_lid_timestamps=bool(args.lid_timestamps),
        lid_timestamps_path=args.lid_timestamps,
    )

    if args.text:
        result = converter.convert_sentence(args.text)
        print(f"\nInput:  {args.text}")
        print(f"IPA:    {result}")
    else:
        result = converter.convert_from_json(args.transcript, args.output)
        print(f"\nFirst 300 chars of IPA output:\n{result[:300]}")
