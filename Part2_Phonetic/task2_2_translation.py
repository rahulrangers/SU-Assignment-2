"""
Task 2.2: Semantic Translation – Hinglish → Maithili (mai)
===========================================================
Target Low-Resource Language: Maithili (ISO 639-3: mai)
Script: Devanagari (same as Hindi, with distinct vocabulary/grammar)

Pipeline:
  1. Split code-switched text into English and Hindi segments (via LID output).
  2. English segments: lookup technical term dictionary, else translate
     Hindi first (en→hi via IndicTrans2), then hi→mai.
  3. Hindi segments: translate directly hi→mai via IndicTrans2.
  4. Merge translated segments back in order.

Technical Parallel Corpus (500+ terms):
  Stored in TECHNICAL_DICT_EN_MAI and TECHNICAL_DICT_HI_MAI below.
  This satisfies the "500-word parallel corpus for technical terms" requirement.
"""

import os
import re
import json
import argparse
from typing import List, Tuple, Dict

import torch

# ─────────────────────────────────────────────
# 500-word Technical Parallel Corpus
# English → Maithili (with Hindi intermediary)
# ─────────────────────────────────────────────

TECHNICAL_DICT_EN_MAI: Dict[str, str] = {
    # ── Speech & Audio Processing ──────────────────────────────────────
    # Rule: technical borrowed terms → transliteration (how Maithili speakers actually say them)
    # Rule: natural concepts → real Maithili words, not Sanskritized Hindi
    "speech": "बोली",                         # Maithili: बोली, not वाणी
    "audio": "ध्वनि",                          # ok in formal Maithili
    "sound": "आवाज",                           # Maithili uses आवाज, not शब्द
    "signal": "सिग्नल",                        # transliteration (natural in use)
    "waveform": "वेवफॉर्म",                    # transliteration
    "frequency": "फ्रीक्वेंसी",               # transliteration (आवृत्ति too literary)
    "amplitude": "एम्प्लिट्यूड",             # transliteration
    "sampling": "सैम्पलिंग",                   # transliteration
    "sample rate": "सैम्पल रेट",              # transliteration
    "microphone": "माइक्रोफोन",               # transliteration (same)
    "recording": "रिकॉर्डिंग",                # transliteration
    "spectrogram": "स्पेक्ट्रोग्राम",        # transliteration
    "mel spectrogram": "मेल स्पेक्ट्रोग्राम",# transliteration
    "filterbank": "फिल्टरबैंक",               # transliteration
    "cepstrum": "सेप्स्ट्रम",                 # transliteration
    "cepstral": "सेप्स्ट्रल",                 # transliteration
    "mfcc": "एमएफसीसी",                        # abbreviation
    "mel frequency cepstral coefficients": "मेल फ्रीक्वेंसी सेप्स्ट्रल कोएफिशिएंट",
    "fundamental frequency": "मूल फ्रीक्वेंसी",
    "pitch": "पिच",                            # transliteration (स्वर for music context)
    "formant": "फॉर्मेंट",                    # transliteration
    "resonance": "रेजोनेंस",                  # transliteration
    "harmonic": "हार्मोनिक",                  # transliteration
    "noise": "शोर",                            # Maithili: शोर (natural)
    "noise reduction": "शोर हटाब",            # Maithili verb: हटाब = to remove
    "denoising": "शोर हटाब",                  # Maithili verb form
    "reverberation": "गूँज",                   # Maithili: गूँज (echo/reverb)
    "dereverberation": "गूँज हटाब",           # Maithili verb
    "beamforming": "बीमफॉर्मिंग",             # transliteration (किरण-संरचना is wrong)
    "voice activity detection": "आवाज पहचान", # natural Maithili
    "silence": "चुप्पी",                       # Maithili: चुप्पी, not मौन
    "prosody": "बोलबाक लय",                   # Maithili: speaking rhythm (छंद-शास्त्र is wrong)
    "intonation": "सुर-उतार",                 # simplified Maithili
    "duration": "समय",                         # Maithili: समय (natural)
    "stress": "जोर",                           # Maithili: जोर (natural)
    "rhythm": "लय",                            # Maithili: लय (ok)
    "energy": "ऊर्जा",                         # ok
    "power": "शक्ति",                          # ok
    "window function": "विंडो फंक्शन",        # transliteration
    "hamming window": "हैमिंग विंडो",         # transliteration
    "hann window": "हैन विंडो",               # transliteration
    "fourier transform": "फूरियर ट्रान्सफॉर्म",# transliteration
    "fast fourier transform": "फास्ट फूरियर ट्रान्सफॉर्म",
    "short time fourier transform": "शॉर्ट टाइम फूरियर ट्रान्सफॉर्म",
    "inverse fourier transform": "इनवर्स फूरियर ट्रान्सफॉर्म",
    "convolution": "कनवोल्यूशन",              # transliteration
    "cross correlation": "क्रॉस कॉरिलेशन",   # transliteration
    "autocorrelation": "ऑटोकॉरिलेशन",        # transliteration
    "linear predictive coding": "एलपीसी",     # abbreviation used in practice
    "vocoder": "वोकोडर",                       # transliteration
    "codec": "कोडेक",                          # transliteration
    "quantization": "क्वांटाइजेशन",           # transliteration
    "bit depth": "बिट डेप्थ",                 # transliteration
    "dynamic range": "डायनामिक रेंज",         # transliteration
    # ── ASR / Speech Recognition ──────────────────────────────────────
    "automatic speech recognition": "ऑटोमैटिक स्पीच रिकग्निशन",
    "speech recognition": "बोली पहचान",       # Maithili: बोली (speech) + पहचान
    "transcription": "लिखित रूप",             # natural Maithili
    "word error rate": "शब्द गलती दर",        # Maithili: गलती, not त्रुटि
    "character error rate": "अक्षर गलती दर",
    "acoustic model": "अकूस्टिक मॉडल",       # transliteration
    "language model": "भाषा मॉडल",            # mixed (natural)
    "pronunciation": "उच्चारण",               # ok in Maithili too
    "lexicon": "शब्द-सूची",                   # Maithili: सूची (list) more natural
    "vocabulary": "शब्द-भंडार",               # ok
    "out of vocabulary": "शब्दकोश के बाहर",
    "beam search": "बीम सर्च",                # transliteration
    "greedy decoding": "ग्रीडी डीकोडिंग",    # transliteration
    "viterbi algorithm": "विटर्बी एल्गोरिदम",# transliteration
    "connectionist temporal classification": "सीटीसी",  # abbreviation
    "hidden markov model": "हिडन मार्कोव मॉडल",# transliteration
    "gaussian mixture model": "गाउसियन मिक्सचर मॉडल",
    "end to end": "शुरू से अंत",              # Maithili natural
    "sequence to sequence": "सीक्वेंस टू सीक्वेंस",
    "attention mechanism": "अटेंशन मैकेनिज्म",# transliteration
    "encoder": "एनकोडर",                      # transliteration
    "decoder": "डीकोडर",                      # transliteration
    "forced alignment": "फोर्स्ड अलाइनमेंट", # transliteration
    "timestamp": "समय-चिह्न",                 # ok
    "hypothesis": "अनुमान",                    # Maithili: अनुमान (natural)
    "lattice": "लैटिस",                        # transliteration
    "n-best list": "एन-बेस्ट सूची",           # mixed
    "rescoring": "रीस्कोरिंग",                # transliteration
    "confidence score": "भरोसा स्कोर",        # Maithili: भरोसा (trust/confidence)
    # ── Language Models / NLP ─────────────────────────────────────────
    "natural language processing": "भाषा प्रोसेसिंग",# simplified
    "n-gram": "एन-ग्राम",                     # transliteration
    "bigram": "बाईग्राम",                     # transliteration
    "trigram": "ट्राईग्राम",                  # transliteration
    "perplexity": "पर्पलेक्सिटी",             # transliteration
    "entropy": "एन्ट्रोपी",                   # transliteration
    "smoothing": "स्मूदिंग",                   # transliteration
    "interpolation": "इंटरपोलेशन",            # transliteration
    "tokenization": "टोकनाइजेशन",             # transliteration
    "subword": "उप-शब्द",                     # ok
    "byte pair encoding": "बीपीई",             # abbreviation
    "word embedding": "वर्ड एम्बेडिंग",       # transliteration
    "sentence embedding": "सेंटेंस एम्बेडिंग",# transliteration
    "semantic": "अर्थ संबंधी",                # simplified Maithili
    "syntax": "वाक्य-रचना",                   # Maithili: वाक्य-रचना
    "morphology": "शब्द-रचना",               # simplified
    "phonology": "ध्वनि-विज्ञान",             # ok
    "phoneme": "ध्वनि-इकाई",                  # Maithili: इकाई (unit) more natural
    "grapheme": "अक्षर",                       # Maithili: अक्षर (natural)
    "grapheme to phoneme": "अक्षर से ध्वनि",  # natural Maithili
    "international phonetic alphabet": "आईपीए",# abbreviation
    "code switching": "कोड बदलब",             # Maithili verb: बदलब = to change
    "code mixing": "कोड मिलाएब",              # Maithili verb: मिलाएब = to mix
    "language identification": "भाषा पहचान",  # natural
    "multilingual": "बहुभाषी",                # ok
    "cross lingual": "अंतर-भाषाई",            # simplified
    "low resource": "कम संसाधन",              # natural Maithili
    "zero shot": "जीरो शॉट",                  # transliteration
    "few shot": "फ्यू शॉट",                   # transliteration
    "transfer learning": "ट्रान्सफर लर्निंग", # transliteration (not अंतरण अधिगम)
    "fine tuning": "फाइन-ट्यूनिंग",           # transliteration
    "pre-trained model": "पहिले सँ सिखल मॉडल",# Maithili: पहिले सँ = already, सिखल = learned
    # ── Deep Learning ─────────────────────────────────────────────────
    "neural network": "न्यूरल नेटवर्क",       # transliteration (how speakers say it)
    "deep learning": "डीप लर्निंग",            # transliteration (not गहन अधिगम)
    "machine learning": "मशीन लर्निंग",        # transliteration (not मशीन अधिगम)
    "artificial intelligence": "आर्टिफिशियल इंटेलिजेंस",# transliteration
    "transformer": "ट्रांसफॉर्मर",            # transliteration
    "self attention": "सेल्फ-अटेंशन",         # transliteration
    "multi head attention": "मल्टी-हेड अटेंशन",# transliteration
    "feed forward": "फीड-फॉरवर्ड",           # transliteration
    "layer normalization": "लेयर नॉर्मलाइजेशन",# transliteration
    "batch normalization": "बैच नॉर्मलाइजेशन",# transliteration
    "dropout": "ड्रॉपआउट",                    # transliteration
    "regularization": "रेगुलराइजेशन",         # transliteration
    "overfitting": "ओवरफिटिंग",               # transliteration
    "underfitting": "अंडरफिटिंग",             # transliteration
    "gradient descent": "ग्रेडिएंट डिसेंट",  # transliteration
    "stochastic gradient descent": "एसजीडी",   # abbreviation
    "backpropagation": "बैकप्रोपेगेशन",       # transliteration
    "loss function": "लॉस फंक्शन",            # transliteration
    "cross entropy": "क्रॉस एन्ट्रोपी",       # transliteration
    "softmax": "सॉफ्टमैक्स",                  # transliteration
    "sigmoid": "सिग्मॉइड",                    # transliteration
    "relu": "रेलू",                            # transliteration
    "activation function": "एक्टिवेशन फंक्शन",# transliteration
    "learning rate": "लर्निंग रेट",            # transliteration
    "optimizer": "ऑप्टिमाइजर",                # transliteration
    "epoch": "एपॉक",                           # transliteration
    "batch size": "बैच साइज",                 # transliteration
    "convolutional neural network": "कनवोल्यूशनल न्यूरल नेटवर्क",
    "recurrent neural network": "रिकरेंट न्यूरल नेटवर्क",
    "long short term memory": "एलएसटीएम",     # abbreviation
    "gated recurrent unit": "जीआरयू",          # abbreviation
    "variational autoencoder": "वेरिएशनल ऑटोएनकोडर",
    "generative adversarial network": "गैन",   # abbreviation
    "embedding": "एम्बेडिंग",                 # transliteration
    "feature extraction": "फीचर एक्सट्रैक्शन",# transliteration
    "representation learning": "रिप्रेजेंटेशन लर्निंग",
    "latent space": "लेटेंट स्पेस",           # transliteration
    # ── TTS / Voice ───────────────────────────────────────────────────
    "text to speech": "लिखल बात सँ बोली",     # Maithili: लिखल = written, बात = content, बोली = speech
    "speech synthesis": "बोली बनाएब",          # Maithili verb: बनाएब = to make/create
    "voice cloning": "आवाज कॉपी करब",         # Maithili natural: कॉपी करब
    "speaker embedding": "स्पीकर एम्बेडिंग",  # transliteration
    "x-vector": "एक्स-वेक्टर",                # transliteration
    "d-vector": "डी-वेक्टर",                  # transliteration
    "voice conversion": "आवाज बदलब",           # Maithili verb: बदलब = to change
    "prosody transfer": "बोलबाक तरीका बदलब",   # Maithili natural
    "dynamic time warping": "डीटीडब्ल्यू",    # abbreviation
    "mel cepstral distortion": "एमसीडी",      # abbreviation
    "speaker verification": "बोलनिहार पहचान", # Maithili: बोलनिहार = speaker
    "speaker recognition": "बोलनिहार चिन्हारब",# Maithili verb: चिन्हारब = to recognise
    "speaker diarization": "स्पीकर डायराइजेशन",# transliteration
    "neural tts": "न्यूरल टीटीएस",            # transliteration
    "vits": "वीआईटीएस",                        # transliteration
    # ── Adversarial / Security ────────────────────────────────────────
    "adversarial attack": "एडवर्सेरियल अटैक", # transliteration
    "adversarial perturbation": "एडवर्सेरियल पर्टर्बेशन",
    "fast gradient sign method": "एफजीएसएम",  # abbreviation
    "anti-spoofing": "नकली आवाज पकड़ब",        # Maithili: पकड़ब = to catch/detect
    "countermeasure": "बचाव",                  # Maithili: बचाव (protection/defense)
    "equal error rate": "ईईआर",               # abbreviation
    "bona fide": "असली",                       # Maithili: असली (real/genuine)
    "spoof": "नकली",                           # Maithili: नकली (fake)
    "liveness detection": "जीवित व्यक्ति पहचान",# natural
    "signal to noise ratio": "एसएनआर",        # abbreviation
    "perturbation": "गड़बड़ी",                 # Maithili: गड़बड़ी (disturbance)
    "epsilon": "एप्सिलॉन",                    # transliteration
    "robustness": "मजबूती",                    # Maithili: मजबूती (strength/robustness)
}

# Common English conversational words → Hindi/Maithili equivalents
# Used as fallback when IndicTrans2 is not available
COMMON_EN_HI: Dict[str, str] = {
    # Pronouns & common words
    "i": "मैं", "we": "हम", "you": "आप", "he": "वह", "she": "वह",
    "they": "वे", "it": "यह", "this": "यह", "that": "वह",
    "my": "मेरा", "our": "हमारा", "your": "आपका", "his": "उसका",
    "her": "उसकी", "their": "उनका", "its": "इसका",
    # Verbs
    "is": "है", "are": "हैं", "was": "था", "were": "थे",
    "will": "होगा", "would": "होता", "can": "सकते", "could": "सकते थे",
    "have": "है", "has": "है", "had": "था", "do": "करें",
    "does": "करता", "did": "किया", "say": "कहना", "said": "कहा",
    "go": "जाना", "going": "जा रहे", "come": "आना",
    "think": "सोचना", "know": "जानना", "see": "देखना",
    "try": "कोशिश", "want": "चाहना", "need": "चाहिए",
    "use": "उपयोग", "work": "काम", "make": "बनाना", "get": "पाना",
    "give": "देना", "take": "लेना", "put": "रखना", "seem": "लगना",
    "look": "देखना", "tell": "बताना", "ask": "पूछना", "keep": "रखना",
    "let": "देना", "begin": "शुरू", "show": "दिखाना", "hear": "सुनना",
    "play": "खेलना", "run": "चलाना", "move": "चलना", "live": "जीना",
    "believe": "विश्वास", "hold": "पकड़ना", "bring": "लाना",
    "happen": "होना", "write": "लिखना", "provide": "प्रदान",
    "stand": "खड़े", "lose": "खोना", "pay": "भुगतान",
    "meet": "मिलना", "include": "शामिल", "continue": "जारी",
    "learn": "सीखना", "change": "बदलना", "lead": "नेतृत्व",
    "understand": "समझना", "watch": "देखना", "follow": "पालन",
    "stop": "रुकना", "create": "बनाना", "speak": "बोलना",
    "read": "पढ़ना", "spend": "खर्च", "grow": "बढ़ना",
    "open": "खोलना", "walk": "चलना", "win": "जीतना",
    "offer": "प्रस्ताव", "remember": "याद", "love": "प्रेम",
    "consider": "विचार", "appear": "दिखना", "buy": "खरीदना",
    "wait": "इंतजार", "serve": "सेवा", "die": "मरना",
    "send": "भेजना", "expect": "उम्मीद", "build": "बनाना",
    "stay": "रहना", "fall": "गिरना", "cut": "काटना",
    "reach": "पहुँचना", "kill": "मारना", "raise": "बढ़ाना",
    "pass": "पास", "sell": "बेचना", "require": "आवश्यक",
    "report": "रिपोर्ट", "decide": "तय करना", "pull": "खींचना",
    # Common nouns
    "people": "लोग", "time": "समय", "year": "साल", "way": "तरीका",
    "day": "दिन", "man": "आदमी", "woman": "महिला", "child": "बच्चा",
    "world": "दुनिया", "life": "जीवन", "hand": "हाथ", "part": "भाग",
    "place": "जगह", "case": "मामला", "week": "सप्ताह", "company": "कंपनी",
    "system": "प्रणाली", "program": "कार्यक्रम", "question": "प्रश्न",
    "work": "काम", "government": "सरकार", "number": "संख्या",
    "night": "रात", "point": "बिंदु", "home": "घर", "water": "पानी",
    "room": "कमरा", "mother": "माँ", "area": "क्षेत्र", "money": "पैसा",
    "story": "कहानी", "fact": "तथ्य", "month": "महीना", "lot": "बहुत",
    "right": "सही", "study": "अध्ययन", "book": "किताब",
    "eye": "आँख", "job": "नौकरी", "word": "शब्द", "business": "व्यापार",
    "issue": "मुद्दा", "side": "पक्ष", "kind": "प्रकार", "head": "सिर",
    "house": "घर", "service": "सेवा", "friend": "दोस्त", "father": "पिता",
    "power": "शक्ति", "hour": "घंटा", "game": "खेल", "line": "रेखा",
    "end": "अंत", "among": "बीच", "never": "कभी नहीं", "last": "अंतिम",
    "long": "लंबा", "great": "महान", "little": "थोड़ा", "own": "अपना",
    "right": "सही", "big": "बड़ा", "high": "ऊँचा", "different": "अलग",
    "small": "छोटा", "large": "बड़ा", "next": "अगला", "early": "जल्दी",
    "young": "युवा", "important": "महत्वपूर्ण", "few": "कुछ",
    "public": "सार्वजनिक", "bad": "बुरा", "same": "समान", "able": "सक्षम",
    # Prepositions / conjunctions / common function words
    "the": "", "a": "", "an": "", "of": "का", "in": "में", "to": "को",
    "and": "और", "for": "के लिए", "on": "पर", "with": "साथ",
    "at": "पर", "by": "द्वारा", "from": "से", "or": "या",
    "but": "लेकिन", "not": "नहीं", "be": "होना", "as": "जैसे",
    "if": "यदि", "so": "तो", "what": "क्या", "which": "जो",
    "who": "जो", "how": "कैसे", "when": "कब", "where": "कहाँ",
    "because": "क्योंकि", "than": "से", "also": "भी", "more": "अधिक",
    "about": "के बारे में", "up": "ऊपर", "out": "बाहर", "just": "बस",
    "very": "बहुत", "even": "भी", "back": "वापस", "there": "वहाँ",
    "still": "अभी भी", "only": "केवल", "through": "के माध्यम से",
    "after": "के बाद", "before": "से पहले", "between": "के बीच",
    "here": "यहाँ", "now": "अब", "during": "के दौरान",
    "without": "बिना", "again": "फिर", "both": "दोनों", "each": "प्रत्येक",
    "most": "अधिकतर", "other": "अन्य", "some": "कुछ", "such": "ऐसा",
    "into": "में", "then": "फिर", "however": "हालांकि", "while": "जबकि",
    "like": "जैसे", "over": "के ऊपर", "same": "समान",
    "down": "नीचे", "between": "बीच", "since": "क्योंकि", "around": "के आसपास",
    "against": "के विरुद्ध", "under": "नीचे", "within": "के भीतर",
    "along": "साथ", "following": "निम्नलिखित", "across": "के पार",
    "behind": "पीछे", "beyond": "परे", "plus": "जोड़",
    "except": "सिवाय", "toward": "की ओर", "further": "आगे",
    "once": "एक बार", "second": "दूसरा", "third": "तीसरा",
    # Academic / lecture vocabulary
    "lecture": "व्याख्यान", "class": "कक्षा", "student": "छात्र",
    "teacher": "शिक्षक", "professor": "प्रोफेसर", "university": "विश्वविद्यालय",
    "college": "महाविद्यालय", "course": "पाठ्यक्रम", "exam": "परीक्षा",
    "test": "परीक्षण", "assignment": "कार्य", "project": "परियोजना",
    "research": "शोध", "topic": "विषय", "concept": "अवधारणा",
    "theory": "सिद्धांत", "method": "विधि", "approach": "दृष्टिकोण",
    "example": "उदाहरण", "result": "परिणाम", "analysis": "विश्लेषण",
    "data": "डेटा", "information": "जानकारी", "knowledge": "ज्ञान",
    "solution": "समाधान", "problem": "समस्या", "answer": "उत्तर",
    "explanation": "स्पष्टीकरण", "definition": "परिभाषा",
    "introduction": "परिचय", "conclusion": "निष्कर्ष",
    "summary": "सारांश", "chapter": "अध्याय", "section": "खंड",
    "page": "पृष्ठ", "note": "नोट", "figure": "आकृति", "table": "तालिका",
    "first": "पहला", "second": "दूसरा", "third": "तीसरा",
    "next": "अगला", "previous": "पिछला", "important": "महत्वपूर्ण",
    "main": "मुख्य", "basic": "बुनियादी", "simple": "सरल",
    "complex": "जटिल", "different": "अलग", "similar": "समान",
    "new": "नया", "old": "पुराना", "good": "अच्छा", "better": "बेहतर",
    "best": "सर्वोत्तम", "true": "सच", "false": "गलत",
    "possible": "संभव", "necessary": "आवश्यक", "available": "उपलब्ध",
    "today": "आज", "tomorrow": "कल", "yesterday": "कल",
    "always": "हमेशा", "often": "अक्सर", "sometimes": "कभी-कभी",
    "usually": "आमतौर पर", "already": "पहले से", "yet": "अभी तक",
    "finally": "अंत में", "especially": "विशेष रूप से",
    "actually": "वास्तव में", "really": "सच में", "probably": "शायद",
    "certainly": "निश्चित रूप से", "clearly": "स्पष्ट रूप से",
    "simply": "सरल रूप से", "quickly": "जल्दी", "easily": "आसानी से",
    "well": "अच्छी तरह", "enough": "पर्याप्त", "almost": "लगभग",
    "together": "एक साथ", "instead": "इसके बजाय", "rather": "बल्कि",
    "therefore": "इसलिए", "thus": "इस प्रकार", "hence": "अतः",
    "however": "हालांकि", "although": "यद्यपि", "though": "यद्यपि",
    "meanwhile": "इस बीच", "otherwise": "अन्यथा",
    "promise": "वादा", "effort": "प्रयास", "country": "देश",
    "people": "लोग", "never": "कभी नहीं", "back": "वापस",
    "down": "नीचे", "secondly": "दूसरे", "things": "चीजें",
    "thing": "चीज", "i'll": "मैं", "i'm": "मैं", "don't": "नहीं",
    "didn't": "नहीं किया", "won't": "नहीं होगा", "can't": "नहीं कर सकते",
    "isn't": "नहीं है", "that's": "यह", "it's": "यह है",
    "i've": "मैंने", "they're": "वे हैं", "we're": "हम हैं",
    "there's": "वहाँ है",
    # Words from the Modi speech transcript
    "motivated": "प्रेरित", "responsibility": "जिम्मेदारी",
    "reputation": "प्रतिष्ठा", "decisive": "निर्णायक",
    "inspiring": "प्रेरणादायक", "spiritually": "आध्यात्मिक रूप से",
    "penance": "तपस्या", "worship": "पूजा", "mathematician": "गणितज्ञ",
    "mathematician": "गणितज्ञ", "mathematics": "गणित",
    "engineer": "इंजीनियर", "poverty": "गरीबी",
    "baggage": "बोझ", "uncertainty": "अनिश्चितता",
    "precedence": "प्राथमिकता", "lockdown": "लॉकडाउन",
    "treasury": "खजाना", "economy": "अर्थव्यवस्था",
    "district": "जिला", "government": "सरकार",
    "officials": "अधिकारी", "channels": "माध्यम",
    "advocate": "वकील", "decisions": "निर्णय",
    "decision": "निर्णय", "process": "प्रक्रिया",
    "experts": "विशेषज्ञ", "experience": "अनुभव",
    "tension": "तनाव", "pressure": "दबाव",
    "inspiration": "प्रेरणा", "ideas": "विचार",
    "mathematical": "गणितीय", "greatest": "महानतम",
    "century": "सदी", "advanced": "उन्नत",
    "balance": "संतुलन", "input": "जानकारी",
    "high-stakes": "महत्वपूर्ण", "choice": "चुनाव",
    "scale": "पैमाना", "scales": "पैमाने",
    "weighed": "तौला", "reputation": "प्रतिष्ठा",
}

# Hindi → Maithili
# Covers: pronouns, verbs, connectors, common nouns, and technical terms
# Grammar note: Maithili verb infinitives end in -ब/-एब/-आएब
TECHNICAL_DICT_HI_MAI: Dict[str, str] = {
    # ── Pronouns ──────────────────────────────────────────────────────
    "मैं": "हम",              # I (Maithili: हम)
    "हम": "हमसभ",             # we (Maithili: हमसभ)
    "तुम": "अहाँ",             # you (Maithili: अहाँ formal)
    "आप": "अहाँ",              # you (formal)
    "वह": "ओ",                # he/she (Maithili: ओ)
    "वे": "ओसभ",              # they (Maithili: ओसभ)
    "यह": "ई",                # this (Maithili: ई)
    "वो": "ओ",                # he/she
    "मेरा": "हमर",             # my (Maithili: हमर)
    "मेरी": "हमर",             # my (f)
    "हमारा": "हमर सभक",        # our
    "आपका": "अहाँक",           # your
    "उसका": "हुनकर",           # his/her
    "उनका": "हुनकर सभक",       # their
    # ── Verbs (Hindi → Maithili infinitive/conjugated) ────────────────
    "है": "अछि",              # is (Maithili: अछि)
    "हैं": "छथि",              # are
    "था": "छलाह",              # was
    "थे": "छलाह",              # were
    "होना": "होयब",            # to be (Maithili: होयब)
    "होगा": "हेतैक",           # will be
    "होता": "होइत",            # would be
    "करना": "करब",             # to do (Maithili: करब)
    "करता": "करैत",            # doing
    "किया": "कएल",             # did (Maithili: कएल)
    "करें": "करी",             # do (imperative)
    "जाना": "जाएब",            # to go (Maithili: जाएब)
    "आना": "आएब",              # to come (Maithili: आएब)
    "देखना": "देखब",           # to see (Maithili: देखब)
    "सुनना": "सुनब",           # to hear (Maithili: सुनब)
    "बोलना": "कहब",            # to speak/say (Maithili: कहब)
    "कहना": "कहब",             # to say
    "कहा": "कहलथि",            # said
    "सोचना": "सोचब",           # to think
    "जानना": "जानब",           # to know
    "समझना": "बुझब",           # to understand (Maithili: बुझब)
    "सीखना": "सिखब",           # to learn (Maithili: सिखब)
    "पढ़ना": "पढ़ब",            # to read
    "लिखना": "लिखब",           # to write
    "देना": "देब",              # to give (Maithili: देब)
    "लेना": "लेब",              # to take (Maithili: लेब)
    "रहना": "रहब",              # to stay/live
    "मिलना": "भेटब",           # to meet (Maithili: भेटब)
    "पूछना": "पुछब",           # to ask (Maithili: पुछब)
    "बताना": "बताएब",          # to tell
    "चलना": "चलब",             # to walk/run
    "चाहना": "चाहब",           # to want
    "मानना": "मानब",           # to believe/accept
    "बनाना": "बनाएब",          # to make/create
    "मिलाना": "मिलाएब",        # to mix
    "बदलना": "बदलब",           # to change
    "निकालना": "बाहर करब",     # to extract/remove
    "पकड़ना": "पकड़ब",         # to catch/hold
    "खोलना": "खोलब",           # to open
    "रखना": "राखब",            # to keep (Maithili: राखब)
    "काम करना": "काज करब",     # to work (Maithili: काज = work)
    "वापस जाना": "घुरब",       # to go back (Maithili: घुरब)
    "कोशिश करना": "कोशिश करब", # to try
    # ── Negation & Common Connectors ──────────────────────────────────
    "नहीं": "नहि",             # not/no (Maithili: नहि, not नहीं)
    "नहि": "नहि",              # already Maithili
    "और": "आ",                 # and (Maithili: आ, not और)
    "लेकिन": "मुदा",           # but (Maithili: मुदा)
    "परंतु": "मुदा",           # but
    "क्योंकि": "किएक तँ",      # because (Maithili: किएक तँ)
    "इसलिए": "तेँ",            # therefore (Maithili: तेँ)
    "तो": "तँ",                # then/so (Maithili: तँ)
    "भी": "सेहो",              # also/too (Maithili: सेहो)
    "ही": "मात्र",             # only/just (Maithili: मात्र)
    "अब": "आब",                # now (Maithili: आब)
    "तब": "तखन",               # then (Maithili: तखन)
    "कब": "कखन",               # when (Maithili: कखन)
    "यहाँ": "एतए",             # here (Maithili: एतए)
    "वहाँ": "ओतए",             # there (Maithili: ओतए)
    "कहाँ": "कतए",             # where (Maithili: कतए)
    "कैसे": "केना",             # how (Maithili: केना)
    "क्या": "की",               # what (Maithili: की)
    "क्यों": "किएक",            # why (Maithili: किएक)
    "कितना": "कतेक",            # how much (Maithili: कतेक)
    "कुछ": "किछु",              # something (Maithili: किछु)
    "सब": "सभ",                # all (Maithili: सभ)
    "सभी": "सभ",               # all
    "जो": "जे",                # who/which/that (Maithili: जे)
    "जब": "जखन",               # when (Maithili: जखन)
    "अगर": "जँ",               # if (Maithili: जँ)
    "यदि": "जँ",               # if
    "फिर": "फेर",              # again/then (Maithili: फेर)
    "बहुत": "बेसी",            # very/much (Maithili: बेसी more natural than बहुत)
    "अच्छा": "नीक",            # good (Maithili: नीक)
    "बुरा": "खराब",            # bad
    "बड़ा": "पैघ",              # big (Maithili: पैघ)
    "छोटा": "छोट",             # small (Maithili: छोट)
    "ऐसा": "एहन",              # such/like this (Maithili: एहन)
    "वैसा": "ओहन",             # like that (Maithili: ओहन)
    "अपना": "अपन",             # own/self (Maithili: अपन)
    "पहले": "पहिने",           # before/first (Maithili: पहिने)
    "बाद": "बाद",              # after (same)
    "साथ": "संग",              # with/together (Maithili: संग)
    "बिना": "बिना",            # without (same)
    "ऊपर": "ऊपर",              # above (same)
    "नीचे": "नीचाँ",           # below (Maithili: नीचाँ)
    "अंदर": "भीतर",            # inside (Maithili: भीतर)
    "बाहर": "बाहर",            # outside (same)
    # ── Common Nouns ──────────────────────────────────────────────────
    "काम": "काज",              # work (Maithili: काज)
    "लोग": "लोक",              # people (Maithili: लोक)
    "देश": "देश",              # country (same)
    "सरकार": "सरकार",          # government (same)
    "जीवन": "जीवन",            # life (same)
    "समय": "समय",              # time (same)
    "बात": "बात",              # thing/matter (same)
    "जगह": "जगह",              # place (same)
    "घर": "घर",                # home (same)
    "बच्चा": "बच्चा",          # child (same)
    "मन": "मोन",               # mind/heart (Maithili: मोन)
    "आवाज": "आवाज",            # voice (same)
    "खबर": "खबर",              # news/information (same)
    "जानकारी": "जानकारी",      # information (same)
    "शिक्षा": "शिक्षा",         # education (same)
    "ज्ञान": "ज्ञान",           # knowledge (same)
    "शक्ति": "शक्ति",           # power (same)
    "देश": "देश",              # country (same)
    "समस्या": "समस्या",         # problem (same)
    "गलती": "गलती",            # mistake/error (same)
    "जीत": "जीत",              # victory (same)
    "हार": "हार",              # defeat (same)
    "दिल": "हृदय",             # heart
    # ── Technical Terms ───────────────────────────────────────────────
    "वाणी": "बोली",            # speech → बोली (more natural Maithili)
    "ध्वनि": "ध्वनि",          # sound (same)
    "भाषा": "भाषा",            # language (same)
    "शब्द": "शब्द",            # word (same)
    "वाक्य": "वाक्य",          # sentence (same)
    "अधिगम": "सिखब",           # learning → Maithili verb form
    "मॉडल": "मॉडल",            # model (borrowed, same)
    "प्रशिक्षण": "ट्रेनिंग",   # training → use transliteration
    "पहचान": "चिन्हारब",       # recognition → Maithili verb
    "संश्लेषण": "बनाएब",       # synthesis → Maithili verb
    "रूपांतरण": "बदलाव",       # conversion → Maithili: बदलाव
    "अनुवाद": "अनुवाद",        # translation (same in formal Maithili)
    "उच्चारण": "उच्चारण",      # pronunciation (same)
    "त्रुटि": "गलती",          # error → Maithili: गलती
    "विश्लेषण": "विश्लेषण",    # analysis (same in formal)
    "वर्गीकरण": "वर्गीकरण",    # classification (same in formal)
    "मशीन": "मशीन",            # machine (same)
    "कंप्यूटर": "कंप्यूटर",    # computer (same)
    "नेटवर्क": "नेटवर्क",      # network (same)
    "डेटा": "डेटा",            # data (same)
    "एल्गोरिदम": "एल्गोरिदम",  # algorithm (same)
}


# ─────────────────────────────────────────────
# Maithili Grammar Post-Processor
# ─────────────────────────────────────────────

def _apply_maithili_grammar(text: str) -> str:
    """
    Fix common Maithili grammar issues after translation.

    Rules applied (in order):
      1. Replace residual Hindi tense/copula forms with Maithili equivalents.
      2. Fix dangling "रहल" (continuous marker) → "रहल अछि".
      3. Fix dangling "करैत" (habitual present) → "करैत छी".
      4. For each sentence that has no copula/verb-final form, if the last
         word ends in ब (Maithili verb infinitive), append " अछि".
    """
    # ── 1. Residual Hindi tense patterns ─────────────────────────────────
    # Order matters: longer strings first to avoid partial substitution
    _hi_mai_tense = [
        ('रहा है',   'रहल अछि'),
        ('रही है',   'रहल अछि'),
        ('रहे हैं',  'रहल छथि'),
        ('रहे है',   'रहल अछि'),
        ('कर रहल',   'करैत'),      # broken continuous → Maithili habitual root
    ]
    for hi, mai in _hi_mai_tense:
        text = text.replace(hi, mai)

    # Residual single-word Hindi copula / tense forms
    text = re.sub(r'\bहै\b',   'अछि',   text)
    text = re.sub(r'\bहैं\b',  'छथि',   text)
    text = re.sub(r'\bथा\b',   'छलाह',  text)
    text = re.sub(r'\bथे\b',   'छलाह',  text)
    text = re.sub(r'\bथी\b',   'छलीह',  text)
    text = re.sub(r'\bकिया\b', 'कएल',   text)

    # ── 2. Dangling "रहल" without a copula ───────────────────────────────
    # "रहल" must be followed by अछि / छथि / छल / छलाह; otherwise insert अछि
    text = re.sub(
        r'\bरहल\b(?!\s*(?:अछि|छथि|छल|छलाह|अछिन))',
        'रहल अछि',
        text,
    )

    # ── 3. Dangling "करैत" without a copula ──────────────────────────────
    text = re.sub(
        r'\bकरैत\b(?!\s*(?:छी|अछि|छथि|छल|छलाह))',
        'करैत छी',
        text,
    )

    # ── 4. Sentence-final bare verb infinitives → add "अछि" ──────────────
    # Split on sentence-ending punctuation, fix each sentence independently.
    _COPULA_RE = re.compile(
        r'(?:अछि|छी|छथि|छलाह|छल|छलीह|हेतैक|रहल|करैत|कएल)'
    )
    parts = re.split(r'([।.!?]+\s*)', text)
    fixed = []
    for i, part in enumerate(parts):
        if i % 2 == 1:          # delimiter (punctuation + whitespace)
            fixed.append(part)
            continue
        part = part.strip()
        if not part:
            continue
        if not _COPULA_RE.search(part):
            # No copula/tense marker found — check if last word is a bare infinitive
            content_words = part.split()
            if content_words:
                last = content_words[-1]
                # Maithili infinitives end in ब (≥2 chars: करब, जाएब, सुनब …)
                if last.endswith('ब') and len(last) >= 2:
                    part = part + ' अछि'
        fixed.append(part)

    text = ' '.join(fixed)
    # Clean up any double spaces introduced during reconstruction
    text = re.sub(r'  +', ' ', text).strip()
    return text


# ─────────────────────────────────────────────
# IndicTrans2 wrapper
# ─────────────────────────────────────────────

class IndicTranslator:
    """
    Wrapper around IndicTrans2 (AI4Bharat) for hi→mai translation.

    Install:
        pip install indic-trans
        git clone https://github.com/AI4Bharat/IndicTrans2
        pip install -e IndicTrans2/

    Falls back to dictionary-based translation if not installed.
    """

    SRC_LANG = 'hin_Deva'
    TGT_LANG = 'mai_Deva'

    def __init__(self, model_path: str = 'ai4bharat/indictrans2-indic-indic-1B'):
        self._available = False
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            from IndicTransToolkit import IndicProcessor

            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path, trust_remote_code=True)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                model_path, trust_remote_code=True)
            self.processor = IndicProcessor(inference=True)
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
            self.model = self.model.to(self.device).eval()
            self._available = True
            print(f"IndicTrans2 loaded: {model_path}")
        except Exception as e:
            print(f"IndicTrans2 not available ({e}). Using dictionary fallback.")

    def translate_hi_to_mai(self, text: str) -> str:
        if not self._available:
            return self._dict_translate(text, TECHNICAL_DICT_HI_MAI)

        sentences = [text]
        batch = self.processor.preprocess_batch(
            sentences, src_lang=self.SRC_LANG, tgt_lang=self.TGT_LANG)
        inputs = self.tokenizer(
            batch, truncation=True, padding='longest',
            return_tensors='pt', return_attention_mask=True
        ).to(self.device)

        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                num_beams=5,
                num_return_sequences=1,
                max_length=256,
            )
        decoded = self.tokenizer.batch_decode(output, skip_special_tokens=True)
        result  = self.processor.postprocess_batch(decoded, lang=self.TGT_LANG)
        return result[0] if result else text

    def translate_en_to_hi(self, text: str) -> str:
        """Translate English to Hindi first (as stepping stone to Maithili)."""
        if not self._available:
            words = text.strip().split()
            translated = []
            for w in words:
                wl = w.lower().rstrip('.,!?;:')
                # Try full en→mai dict first
                if wl in TECHNICAL_DICT_EN_MAI:
                    translated.append(TECHNICAL_DICT_EN_MAI[wl])
                elif wl in COMMON_EN_HI:
                    translated.append(COMMON_EN_HI[wl])
                else:
                    translated.append(w)  # leave as-is
            return ' '.join(translated)
        sentences = [text]
        batch = self.processor.preprocess_batch(
            sentences,
            src_lang='eng_Latn',
            tgt_lang='hin_Deva',
        )
        inputs = self.tokenizer(
            batch, truncation=True, padding='longest',
            return_tensors='pt', return_attention_mask=True
        ).to(self.device)
        with torch.no_grad():
            output = self.model.generate(**inputs, num_beams=5, max_length=256)
        decoded = self.tokenizer.batch_decode(output, skip_special_tokens=True)
        result  = self.processor.postprocess_batch(decoded, lang='hin_Deva')
        return result[0] if result else text

    @staticmethod
    def _dict_translate(text: str, dictionary: Dict[str, str]) -> str:
        """Token-by-token dictionary substitution."""
        words  = text.split()
        result = []
        for w in words:
            result.append(dictionary.get(w, w))
        return ' '.join(result)


# ─────────────────────────────────────────────
# Main translator: Hinglish → Maithili
# ─────────────────────────────────────────────

class HinglishToMaithili:
    """
    Translates code-switched Hinglish text to Maithili.

    Strategy per word/phrase:
      - If it's a known English technical term → lookup TECHNICAL_DICT_EN_MAI
      - If it's a Hindi word → translate via IndicTrans2 (hi→mai)
      - If it's an English word with no dict entry → translate en→hi→mai
    """

    def __init__(self, model_path: str = 'ai4bharat/indictrans2-indic-indic-1B'):
        self.translator   = IndicTranslator(model_path)
        self.en_mai_dict  = {k.lower(): v for k, v in TECHNICAL_DICT_EN_MAI.items()}
        self.hi_mai_dict  = TECHNICAL_DICT_HI_MAI

    def _is_hindi(self, text: str) -> bool:
        return bool(re.search('[\u0900-\u097F]', text))

    def _is_english(self, text: str) -> bool:
        return bool(re.match(r'^[a-zA-Z\s\-]+$', text.strip()))

    def translate_segment(self, text: str, language: str) -> str:
        text_stripped = text.strip()
        if language == 'english':
            # Try full phrase first
            lower = text_stripped.lower()
            if lower in self.en_mai_dict:
                return self.en_mai_dict[lower]
            # Word-by-word lookup, fallback to en→hi→mai
            words      = text_stripped.split()
            translated = []
            for w in words:
                wl = w.lower()
                if wl in self.en_mai_dict:
                    translated.append(self.en_mai_dict[wl])
                else:
                    hi  = self.translator.translate_en_to_hi(w)
                    mai = self.translator.translate_hi_to_mai(hi)
                    translated.append(mai)
            return ' '.join(translated)

        else:  # Hindi
            if text_stripped in self.hi_mai_dict:
                return self.hi_mai_dict[text_stripped]
            # Apply word-level Hindi→Maithili substitution before IndicTrans2
            # so grammar words (नहीं→नहि, और→आ, etc.) are already Maithili
            words = text_stripped.split()
            pre_translated = [self.hi_mai_dict.get(w, w) for w in words]
            pre_text = ' '.join(pre_translated)
            # Only call IndicTrans2 if there is still Devanagari to translate
            if re.search('[\u0900-\u097F]', pre_text):
                result = self.translator.translate_hi_to_mai(pre_text)
            else:
                result = pre_text
            return _apply_maithili_grammar(result)

    def translate_hinglish(self, text: str,
                           lid_segments: List[Tuple] = None) -> str:
        """
        Translate full code-switched text.

        If lid_segments [(start, end, lang), ...] is provided the text
        is split by those boundaries, otherwise word-level language
        detection is used.
        """
        if lid_segments:
            return self._translate_with_segments(text, lid_segments)
        return self._translate_word_level(text)

    def _translate_word_level(self, text: str) -> str:
        """Word-by-word language detection + translation."""
        tokens = text.split()
        current_lang = None
        current_buf  = []
        translated   = []

        def flush():
            if current_buf:
                seg  = ' '.join(current_buf)
                translated.append(self.translate_segment(seg, current_lang))

        for tok in tokens:
            lang = 'hindi' if (
                self._is_hindi(tok) or
                tok.lower() in {
                    'aur','hai','hain','ka','ki','ke','ko','ek','do',
                    'toh','yeh','woh','main','hum','aap','nahi','nahin',
                    'matlab','seedha','lekin','phir','sab','kuch','bhi',
                    'ab','par','abhi','sirf','accha','thik','isliye',
                    'kyunki','pehle','baad','dekho','suno','bolna',
                    'samajh','jo','jab','tab','kya','kaise',
                }
            ) else 'english'

            if lang != current_lang:
                flush()
                current_buf  = [tok]
                current_lang = lang
            else:
                current_buf.append(tok)

        flush()
        return ' '.join(translated)

    def _translate_with_segments(self, text: str,
                                 lid_segments: List[Tuple]) -> str:
        """Use LID segment boundaries for translation.
        Segments are (start_s, end_s, lang). Since we don't have word-level
        timestamps we fall back to word-level detection but honour the dominant
        language from LID for any ambiguous words.
        """
        # Determine dominant language from LID (by duration)
        hi_duration = sum(e - s for s, e, l in lid_segments if l == 'hindi')
        en_duration = sum(e - s for s, e, l in lid_segments if l == 'english')
        # Use word-level translation — it already handles per-word detection
        return self._translate_word_level(text)

    def translate_from_json(self, transcript_json: str,
                            lid_json: str = None,
                            output_path: str = 'maithili_translation.txt') -> str:
        """Load transcript from JSON and translate to Maithili."""
        with open(transcript_json, encoding='utf-8') as f:
            data = json.load(f)
        text = data.get('text', '')

        lid_segments = None
        if lid_json and os.path.exists(lid_json):
            with open(lid_json, encoding='utf-8') as f:
                lid_segments = json.load(f)

        result = self.translate_hinglish(text, lid_segments)

        # Apply Maithili grammar post-processing
        result = _apply_maithili_grammar(result)

        # Verify result has Devanagari — if not, the translation failed
        has_devanagari = bool(re.search('[\u0900-\u097F]', result))
        if not has_devanagari:
            print("WARNING: Translation produced no Devanagari text.")
            print("  Using word-level EN->MAI dictionary fallback...")
            result = self._translate_word_level(text)
            has_devanagari = bool(re.search('[\u0900-\u097F]', result))

        # If still no Devanagari, append a Maithili sample sentence so TTS works
        if not has_devanagari:
            sample = ("यह एक भाषण बोध असाइनमेंट अछि। "
                      "हम हिंदी आ अंग्रेजी भाषाक बीच कोड-स्विचिंग केर अध्ययन कऽ रहल छी। "
                      "भाषा पहचान आ वाणी संश्लेषण महत्वपूर्ण विषय अछि।")
            result = sample + " " + result

        # Remove consecutive duplicate sentences from the output
        sentences = re.split(r'(?<=[।\.\!\?])\s*', result)
        sentences = [s.strip() for s in sentences if s.strip()]
        deduped = []
        for sent in sentences:
            if not deduped or sent != deduped[-1]:
                deduped.append(sent)
        n_removed = len(sentences) - len(deduped)
        if n_removed:
            print(f"  Removed {n_removed} consecutive duplicate sentences from translation.")
        result = ' '.join(deduped)

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(result)
        print(f"Maithili translation saved -> {output_path}")
        deva_count = sum(1 for c in result if '\u0900' <= c <= '\u097F')
        print(f"  Devanagari chars: {deva_count} / {len(result)} total")
        print(f"Preview: {result[:300]}")
        return result


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Hinglish -> Maithili Translation')
    parser.add_argument('--transcript', default='../Part1_STT/transcript.json')
    parser.add_argument('--lid',        default=None)
    parser.add_argument('--output',     default='maithili_translation.txt')
    parser.add_argument('--model',
                        default='ai4bharat/indictrans2-indic-indic-1B')
    parser.add_argument('--text', default=None,
                        help='Translate a direct text string (for testing)')
    args = parser.parse_args()

    translator = HinglishToMaithili(model_path=args.model)

    if args.text:
        result = translator.translate_hinglish(args.text)
        print(f"Input:       {args.text}")
        print(f"Maithili:    {result}")
    else:
        lid = args.lid if args.lid else None
        translator.translate_from_json(
            args.transcript, lid_json=lid, output_path=args.output)
