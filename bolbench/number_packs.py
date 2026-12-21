"""Conservative starter vocabulary. Script identifies candidates, not languages."""

import re
import unicodedata

from bolbench.scoring import ascii_digits

ALIASES = dict(zip(
    ['english', 'hindi', 'urdu', 'punjabi', 'marathi', 'gujarati', 'tamil',
     'telugu', 'kannada', 'malayalam', 'bengali', 'odia'],
    ['en', 'hi', 'ur', 'pa', 'mr', 'gu', 'ta', 'te', 'kn', 'ml', 'bn', 'or']))
SCRIPTS = {'DEVANAGARI': ['hi', 'mr'], 'ARABIC': ['ur'], 'GURMUKHI': ['pa'],
           'GUJARATI': ['gu'], 'TAMIL': ['ta'], 'TELUGU': ['te'], 'KANNADA': ['kn'],
           'MALAYALAM': ['ml'], 'BENGALI': ['bn'], 'ORIYA': ['or']}


def choose_packs(clip, config):
    for field in ['detected_language', 'language', 'source_config']:
        raw = str(clip.get(field, '')).casefold().replace('_', '-').split('-')[0]
        code = ALIASES.get(raw, raw)
        if code in ALIASES.values():
            return sorted(set([code, *config['always_available']])), field
    scripts = {unicodedata.name(c, '').split(' ')[0] for c in clip['transcript']}
    packs = {p for script in scripts for p in SCRIPTS.get(script, [])}
    if packs:
        return sorted(packs | set(config['always_available'])), 'script_candidates'
    packs = config['regions'].get(clip['region'], {}).get('packs', [])
    return sorted(set(packs + config['always_available'])), 'region_fallback'


def vocabulary_rules(packs, vocabulary):
    rules = {}
    for pack in packs:
        vocab = vocabulary[pack]
        for n, word in enumerate(vocab['zero_to_ten']):
            # Supplied Telugu entry for seven needs native-speaker correction.
            if pack == 'te' and n == 7:
                continue
            rules[word] = str(n)
        for number, words in vocab['key_values'].items():
            rules.update({word: number for word in words})
    return rules


def normalize_numbers(text, rules):
    text = ascii_digits(unicodedata.normalize('NFC', text)).casefold()
    pattern = r'(?<!\w)(?:' + '|'.join(re.escape(w) for w in sorted(rules, key=len, reverse=True)) + r')(?!\w)'
    hits = list(re.finditer(pattern, text)) if rules else []
    flags = []
    # Conservative: any neighboring numeric words require composition review.
    compound = any(not text[a.end():b.start()].strip() for a, b in zip(hits, hits[1:]))
    protected = bool(re.search(r'\d', text))
    ambiguous = any(rules[m.group()] == '1' for m in hits)
    if compound:
        flags.append('compound_number_needs_review')
    if ambiguous:
        flags.append('one_or_article_needs_review')
    if protected and hits:
        flags.append('mixed_digits_and_words_needs_review')
    # Leave uncertain phrases intact rather than turn two hundred into 2 100.
    if not flags:
        text = re.sub(pattern, lambda m: rules[m.group()], text) if hits else text
    return text, flags, bool(hits)
