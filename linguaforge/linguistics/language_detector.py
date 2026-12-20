"""Language identification from Unicode scripts and character statistics.

1. Script detection: maps characters to Unicode scripts; scripts used by a
   single language (Thai, Georgian, Hangul, ...) decide it directly.
2. Language scoring within a script: distinctive characters, frequent
   n-grams and negative markers.
3. Regional vocabulary cues for the top language: spelling (colour/color)
   and forms like vosotros or voseo. These are cues, not dialect ID.

The rules are hand-written and unreliable on very short text. Measured
accuracy by text length is in results/language_id.json.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


#  Unicode script ranges
#  Each tuple: (start_codepoint, end_codepoint, script_name)

SCRIPT_RANGES: list[tuple[int, int, str]] = [
    # Latin
    (0x0041, 0x005A, "Latin"),
    (0x0061, 0x007A, "Latin"),
    (0x00C0, 0x00D6, "Latin"),
    (0x00D8, 0x00F6, "Latin"),
    (0x00F8, 0x024F, "Latin"),
    (0x0250, 0x02AF, "Latin"),
    (0x1D00, 0x1DBF, "Latin"),
    (0x1E00, 0x1EFF, "Latin"),
    (0xA720, 0xA7FF, "Latin"),
    (0xAB30, 0xAB6F, "Latin"),
    # Cyrillic
    (0x0400, 0x04FF, "Cyrillic"),
    (0x0500, 0x052F, "Cyrillic"),
    (0x2DE0, 0x2DFF, "Cyrillic"),
    (0xA640, 0xA69F, "Cyrillic"),
    # Greek
    (0x0370, 0x03FF, "Greek"),
    (0x1F00, 0x1FFF, "Greek"),
    # Armenian
    (0x0530, 0x058F, "Armenian"),
    (0xFB00, 0xFB17, "Armenian"),
    # Georgian
    (0x10A0, 0x10FF, "Georgian"),
    (0x2D00, 0x2D2F, "Georgian"),
    (0x1C90, 0x1CBF, "Georgian"),
    # Hebrew
    (0x0590, 0x05FF, "Hebrew"),
    (0xFB1D, 0xFB4F, "Hebrew"),
    # Arabic
    (0x0600, 0x06FF, "Arabic"),
    (0x0750, 0x077F, "Arabic"),
    (0x08A0, 0x08FF, "Arabic"),
    (0x0870, 0x089F, "Arabic"),
    (0xFB50, 0xFDFF, "Arabic"),
    (0xFE70, 0xFEFF, "Arabic"),
    # Syriac
    (0x0700, 0x074F, "Syriac"),
    # Thaana (Maldivian/Dhivehi)
    (0x0780, 0x07BF, "Thaana"),
    # N'Ko
    (0x07C0, 0x07FF, "NKo"),
    # Samaritan
    (0x0800, 0x083F, "Samaritan"),
    # Devanagari (Hindi, Marathi, Nepali, Sanskrit, Konkani, Dogri, Maithili, Bodo, Sindhi)
    (0x0900, 0x097F, "Devanagari"),
    (0xA8E0, 0xA8FF, "Devanagari"),
    (0x1CD0, 0x1CFF, "Devanagari"),
    # Bengali/Bangla
    (0x0980, 0x09FF, "Bengali"),
    # Gurmukhi (Punjabi)
    (0x0A00, 0x0A7F, "Gurmukhi"),
    # Gujarati
    (0x0A80, 0x0AFF, "Gujarati"),
    # Oriya/Odia
    (0x0B00, 0x0B7F, "Oriya"),
    # Tamil
    (0x0B80, 0x0BFF, "Tamil"),
    # Telugu
    (0x0C00, 0x0C7F, "Telugu"),
    # Kannada
    (0x0C80, 0x0CFF, "Kannada"),
    # Malayalam
    (0x0D00, 0x0D7F, "Malayalam"),
    # Sinhala
    (0x0D80, 0x0DFF, "Sinhala"),
    # Thai
    (0x0E00, 0x0E7F, "Thai"),
    # Lao
    (0x0E80, 0x0EFF, "Lao"),
    # Tibetan
    (0x0F00, 0x0FFF, "Tibetan"),
    # Myanmar/Burmese
    (0x1000, 0x109F, "Myanmar"),
    (0xA9E0, 0xA9FF, "Myanmar"),
    (0xAA60, 0xAA7F, "Myanmar"),
    # Tagalog / Baybayin
    (0x1700, 0x171F, "Tagalog"),
    # Hangul (Korean)
    (0xAC00, 0xD7AF, "Hangul"),
    (0x1100, 0x11FF, "Hangul"),
    (0xA960, 0xA97F, "Hangul"),
    (0xD7B0, 0xD7FF, "Hangul"),
    (0x3130, 0x318F, "Hangul"),
    # CJK Unified Ideographs (Chinese, Japanese Kanji, Korean Hanja)
    (0x4E00, 0x9FFF, "CJK"),
    (0x3400, 0x4DBF, "CJK"),
    (0xF900, 0xFAFF, "CJK"),
    (0x2F800, 0x2FA1F, "CJK"),
    (0x3000, 0x303F, "CJK"),
    # Hiragana (Japanese)
    (0x3040, 0x309F, "Hiragana"),
    # Katakana (Japanese)
    (0x30A0, 0x30FF, "Katakana"),
    (0x31F0, 0x31FF, "Katakana"),
    (0xFF65, 0xFF9F, "Katakana"),
    # Bopomofo (Chinese phonetic)
    (0x02EA, 0x02EB, "Bopomofo"),
    (0x3105, 0x312F, "Bopomofo"),
    # Yi (Sichuan, China)
    (0xA000, 0xA48F, "Yi"),
    # Ethiopic (Amharic, Tigrinya, Oromo, Somali written in Ethiopic)
    (0x1200, 0x137F, "Ethiopic"),
    (0x1380, 0x139F, "Ethiopic"),
    (0x2D80, 0x2DDF, "Ethiopic"),
    (0xAB01, 0xAB2F, "Ethiopic"),
    # Khmer (Cambodian)
    (0x1780, 0x17FF, "Khmer"),
    (0x19E0, 0x19FF, "Khmer"),
    # Mongolian
    (0x1800, 0x18AF, "Mongolian"),
    (0x11660, 0x1166F, "Mongolian"),
    # Cherokee
    (0x13A0, 0x13FF, "Cherokee"),
    (0xAB70, 0xABBF, "Cherokee"),
    # Canadian Aboriginal Syllabics
    (0x1400, 0x167F, "CanadianSyllabics"),
    # Runic
    (0x16A0, 0x16FF, "Runic"),
    # Ogham (Old Irish)
    (0x1680, 0x169F, "Ogham"),
    # Linear B (ancient Greek)
    (0x10000, 0x1007F, "LinearB"),
    # Coptic
    (0x2C80, 0x2CFF, "Coptic"),
    # Bamum (Cameroon)
    (0xA6A0, 0xA6FF, "Bamum"),
    # Tifinagh (Berber languages)
    (0x2D30, 0x2D7F, "Tifinagh"),
    # Vai (Liberia)
    (0xA500, 0xA63F, "Vai"),
    # N'Ko (West Africa)
    (0x07C0, 0x07FF, "NKo"),
    # Mandaic
    (0x0840, 0x085F, "Mandaic"),
    # Adlam (Fulani)
    (0x1E900, 0x1E95F, "Adlam"),
    # Javanese
    (0xA980, 0xA9DF, "Javanese"),
    # Balinese
    (0x1B00, 0x1B7F, "Balinese"),
    # Sundanese
    (0x1B80, 0x1BBF, "Sundanese"),
    # Batak (Sumatra)
    (0x1BC0, 0x1BFF, "Batak"),
    # Cham
    (0xAA00, 0xAA5F, "Cham"),
    # Rejang
    (0xA930, 0xA95F, "Rejang"),
    # Lisu
    (0xA4D0, 0xA4FF, "Lisu"),
    # Miao/Pollard (SW China)
    (0x16F00, 0x16F9F, "Miao"),
    # Pahawh Hmong
    (0x16B00, 0x16B8F, "PahawnHmong"),
]

# Build an interval-lookup structure for O(log n) script detection
_SORTED_RANGES: list[tuple[int, int, str]] = sorted(SCRIPT_RANGES, key=lambda x: x[0])


def codepoint_to_script(cp: int) -> str:
    """Return the script name for a single Unicode codepoint."""
    lo, hi = 0, len(_SORTED_RANGES) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        start, end, name = _SORTED_RANGES[mid]
        if cp < start:
            hi = mid - 1
        elif cp > end:
            lo = mid + 1
        else:
            return name
    # Digits 0-9 and punctuation are script-agnostic
    if 0x0030 <= cp <= 0x0039:
        return "Digit"
    if cp < 0x0080:
        return "ASCII"
    return "Unknown"


#  Language database
#  106 languages plus 42 regional or script variants (tests/test_language_id.py
#  checks these counts). Regional vocabulary cues live in REGIONAL_CUES below.


@dataclass
class LangDef:
    """Definition of one language or dialect."""

    name: str
    script: str
    # Characters virtually unique to this language (boosts score strongly)
    unique_chars: str = ""
    # Characters common but not unique (moderate boost)
    common_chars: str = ""
    # Frequent digraphs/trigraphs (as a string of space-separated entries)
    grams: str = ""
    # Parent code if this is a regional or script variant
    dialect_of: Optional[str] = None
    # Word patterns typical of this language (common short words)
    word_markers: list[str] = field(default_factory=list)


# Core language database: ISO 639-1 codes + BCP 47 dialect codes
LANG_DB: dict[str, LangDef] = {
    # English
    "en": LangDef(
        "English",
        "Latin",
        grams="the and with have from this that not are you as hello my name",
        word_markers=[
            "the",
            "and",
            "is",
            "of",
            "to",
            "in",
            "it",
            "that",
            "was",
            "for",
            "are",
            "with",
            "as",
            "do",
            "hello",
            "hi",
            "hey",
            "my",
            "name",
            "am",
            "yes",
            "no",
            "what",
            "how",
            "when",
            "who",
            "where",
            "your",
            "their",
            "our",
            "we",
            "they",
            "he",
            "she",
            "his",
            "her",
            "its",
            "have",
            "has",
            "had",
            "will",
            "would",
            "could",
            "should",
            "can",
            "may",
            "might",
        ],
    ),
    "en-US": LangDef(
        "English (US)",
        "Latin",
        dialect_of="en",
    ),
    "en-GB": LangDef(
        "English (UK)",
        "Latin",
        dialect_of="en",
    ),
    "en-AU": LangDef(
        "English (Australia)",
        "Latin",
        dialect_of="en",
    ),
    "en-CA": LangDef(
        "English (Canada)",
        "Latin",
        dialect_of="en",
    ),
    "en-IN": LangDef(
        "English (India)",
        "Latin",
        dialect_of="en",
    ),
    "en-ZA": LangDef(
        "English (South Africa)",
        "Latin",
        dialect_of="en",
    ),
    "en-NZ": LangDef(
        "English (New Zealand)",
        "Latin",
        dialect_of="en",
    ),
    # Spanish
    # ¿ and ¡ are orthographically unique to Spanish — no other major language uses them.
    "es": LangDef(
        "Spanish",
        "Latin",
        unique_chars="ñ¿¡",
        common_chars="áéíóúü",
        grams="de la el en que es un con del para por una ción mente",
        word_markers=[
            "que",
            "de",
            "la",
            "en",
            "el",
            "por",
            "con",
            "puede",
            "alguien",
            "cómo",
            "también",
            "pero",
            "como",
            "para",
            "los",
            "las",
            "una",
            "muy",
            "más",
            "este",
            "esta",
            "está",
            "estás",
            "tengo",
            "tienes",
            "tiene",
            "usted",
            "nosotros",
            "ellos",
            "ellas",
            "cuando",
            "donde",
            "hola",
            "llamo",
            "llamas",
            "llama",
            "buenas",
            "buenos",
            "señor",
            "señora",
            "gracias",
            "favor",
            "mucho",
            "poco",
        ],
    ),
    "es-ES": LangDef(
        "Spanish (Spain)",
        "Latin",
        dialect_of="es",
    ),
    "es-MX": LangDef(
        "Spanish (Mexico)",
        "Latin",
        dialect_of="es",
    ),
    "es-AR": LangDef(
        "Spanish (Argentina)",
        "Latin",
        dialect_of="es",
    ),
    "es-CO": LangDef(
        "Spanish (Colombia)",
        "Latin",
        dialect_of="es",
    ),
    "es-CL": LangDef(
        "Spanish (Chile)",
        "Latin",
        dialect_of="es",
    ),
    "es-PE": LangDef(
        "Spanish (Peru)",
        "Latin",
        dialect_of="es",
    ),
    "es-VE": LangDef(
        "Spanish (Venezuela)",
        "Latin",
        dialect_of="es",
    ),
    # Portuguese
    "pt": LangDef(
        "Portuguese",
        "Latin",
        unique_chars="ãõ",
        common_chars="áéíóúâêô",
        grams="de do da em que os as um o a",
        word_markers=["que", "de", "do", "da", "em", "para", "os", "uma", "um", "o", "a"],
    ),
    "pt-BR": LangDef(
        "Portuguese (Brazil)",
        "Latin",
        dialect_of="pt",
    ),
    "pt-PT": LangDef(
        "Portuguese (Portugal)",
        "Latin",
        dialect_of="pt",
    ),
    "pt-AO": LangDef(
        "Portuguese (Angola)",
        "Latin",
        dialect_of="pt",
    ),
    # French
    "fr": LangDef(
        "French",
        "Latin",
        unique_chars="œ",
        common_chars="àâéèêëîïôùûüÿç",
        grams="de la le les des que en il une et pas avec vous bonjour",
        word_markers=[
            "le",
            "de",
            "la",
            "les",
            "que",
            "en",
            "il",
            "une",
            "est",
            "et",
            "pas",
            "avec",
            "vous",
            "bonjour",
            "comment",
            "merci",
            "oui",
            "non",
            "je",
            "tu",
            "nous",
            "ils",
            "elles",
            "mon",
            "ma",
            "mes",
        ],
    ),
    "fr-FR": LangDef(
        "French (France)",
        "Latin",
        dialect_of="fr",
    ),
    "fr-CA": LangDef(
        "French (Québécois)",
        "Latin",
        dialect_of="fr",
    ),
    "fr-BE": LangDef(
        "French (Belgium)",
        "Latin",
        dialect_of="fr",
    ),
    "fr-CH": LangDef(
        "French (Switzerland)",
        "Latin",
        dialect_of="fr",
    ),
    # Italian
    "it": LangDef(
        "Italian",
        "Latin",
        common_chars="àèéìíîòóùú",
        grams="di il la che in un per si come",
        word_markers=["che", "di", "il", "la", "in", "un", "per", "è", "si"],
    ),
    "it-IT": LangDef("Italian (Italy)", "Latin", dialect_of="it"),
    "it-CH": LangDef("Italian (Switzerland)", "Latin", dialect_of="it"),
    # Romanian
    "ro": LangDef(
        "Romanian",
        "Latin",
        unique_chars="ăâîșț",
        grams="de la cu în că și pentru",
        word_markers=["că", "de", "la", "cu", "în", "și", "este", "nu"],
    ),
    # German
    "de": LangDef(
        "German",
        "Latin",
        unique_chars="ß",
        common_chars="äöü",
        grams="der die das ist und in den von nicht wie geht",
        word_markers=[
            "der",
            "die",
            "das",
            "ist",
            "und",
            "in",
            "den",
            "von",
            "nicht",
            "wie",
            "geht",
            "ich",
            "sie",
            "wir",
            "ihr",
            "mein",
            "sein",
            "haben",
            "werden",
            "können",
            "bitte",
            "danke",
            "ihnen",
            "auch",
        ],
    ),
    "de-DE": LangDef(
        "German (Germany)",
        "Latin",
        dialect_of="de",
    ),
    "de-AT": LangDef(
        "German (Austria)",
        "Latin",
        dialect_of="de",
    ),
    "de-CH": LangDef(
        "German (Switzerland)",
        "Latin",
        dialect_of="de",
    ),
    # Dutch / Flemish
    "nl": LangDef(
        "Dutch",
        "Latin",
        common_chars="",
        grams="de het en van in dat is een op",
        word_markers=["de", "het", "en", "van", "in", "dat", "is", "een"],
    ),
    "nl-BE": LangDef(
        "Flemish (Belgium)",
        "Latin",
        dialect_of="nl",
    ),
    # Swedish
    "sv": LangDef(
        "Swedish",
        "Latin",
        unique_chars="",
        common_chars="åäö",
        grams="att och det är för den till av inte",
        word_markers=["att", "och", "det", "är", "för", "den", "till", "av", "inte"],
    ),
    # Norwegian
    "nb": LangDef(
        "Norwegian Bokmål",
        "Latin",
        common_chars="æøå",
        grams="og er at det i til for ikke den",
        word_markers=["og", "er", "at", "det", "til", "for", "ikke", "den"],
    ),
    "nn": LangDef(
        "Norwegian Nynorsk",
        "Latin",
        common_chars="æøå",
        grams="og er at det i til for ikkje den",
        word_markers=["og", "er", "at", "det", "til", "for", "ikkje", "dei", "me"],
    ),
    # Danish
    "da": LangDef(
        "Danish",
        "Latin",
        common_chars="æøå",
        grams="og er at det i til for ikke den",
        word_markers=["og", "er", "at", "det", "til", "for", "ikke", "den", "en"],
    ),
    # Finnish
    "fi": LangDef(
        "Finnish",
        "Latin",
        unique_chars="",
        common_chars="äö",
        grams="on ja että ei olla se kun kuin jonka",
        word_markers=["on", "ja", "että", "ei", "olla", "se", "kun", "olen", "kuin", "jonka"],
    ),
    # Estonian
    "et": LangDef(
        "Estonian",
        "Latin",
        unique_chars="õ",
        common_chars="äöüš",
        grams="ja on et ei ole",
        word_markers=["ja", "on", "et", "ei", "ole", "ning"],
    ),
    # Latvian
    "lv": LangDef(
        "Latvian",
        "Latin",
        unique_chars="āēīūļķņģ",
        grams="ir un ka no arī",
        word_markers=["ir", "un", "ka", "no", "arī", "viņš"],
    ),
    # Lithuanian
    "lt": LangDef(
        "Lithuanian",
        "Latin",
        unique_chars="ąčęėįšųūž",
        grams="ir kad ne bet jis",
        word_markers=["ir", "kad", "ne", "bet", "jis", "yra", "kaip"],
    ),
    # Polish
    "pl": LangDef(
        "Polish",
        "Latin",
        unique_chars="ąćęłńóśźż",
        grams="że jest się nie jak na",
        word_markers=["że", "jest", "się", "nie", "jak", "na", "do", "to", "w"],
    ),
    # Czech
    "cs": LangDef(
        "Czech",
        "Latin",
        unique_chars="ř",
        common_chars="áčďéěíňóšťúůýž",
        grams="je a se ne na to",
        word_markers=["je", "a", "se", "ne", "na", "to", "bylo", "jako", "jsem"],
    ),
    # Slovak
    "sk": LangDef(
        "Slovak",
        "Latin",
        unique_chars="ľĺ",
        common_chars="áäčéíóôšúýž",
        grams="je a sa nie na to",
        word_markers=["je", "a", "sa", "nie", "na", "to", "ako", "som"],
    ),
    # Hungarian
    "hu": LangDef(
        "Hungarian",
        "Latin",
        unique_chars="őű",
        common_chars="áéíóöü",
        grams="és az hogy nem a",
        word_markers=["és", "az", "hogy", "nem", "egy", "van", "is", "de"],
    ),
    # Croatian
    "hr": LangDef(
        "Croatian",
        "Latin",
        unique_chars="đ",
        common_chars="čšžć",
        grams="je i se da ne",
        word_markers=["je", "i", "se", "da", "ne", "su", "koja", "koji", "kao"],
    ),
    # Serbian (Latin)
    "sr-Latn": LangDef(
        "Serbian (Latin)",
        "Latin",
        unique_chars="đ",
        common_chars="čšž",
        grams="je i se da ne",
        word_markers=["je", "i", "se", "da", "ne", "su", "koja", "koji"],
    ),
    # Bosnian
    "bs": LangDef(
        "Bosnian",
        "Latin",
        common_chars="čšžćđ",
        grams="je i se da ne",
        word_markers=["je", "i", "se", "da", "ne", "su", "koji", "kao"],
    ),
    # Slovenian
    "sl": LangDef(
        "Slovenian",
        "Latin",
        common_chars="čšž",
        grams="je in se da ne",
        word_markers=["je", "in", "se", "da", "ne", "so", "ki", "pa", "ter"],
    ),
    # Albanian
    "sq": LangDef(
        "Albanian",
        "Latin",
        unique_chars="ë",
        grams="dhe është se për me",
        word_markers=["dhe", "është", "se", "për", "me", "në", "jo", "po", "si"],
    ),
    # Catalan
    "ca": LangDef(
        "Catalan",
        "Latin",
        unique_chars="·",
        common_chars="àèéíïòóúü",
        grams="de la el que en",
        word_markers=["que", "de", "la", "el", "en", "és", "per", "les", "dels"],
    ),
    # Galician
    "gl": LangDef(
        "Galician",
        "Latin",
        common_chars="áéíóú",
        grams="de o a que en",
        word_markers=["que", "de", "o", "a", "en", "é", "non", "un", "os", "as"],
    ),
    # Basque
    "eu": LangDef(
        "Basque",
        "Latin",
        unique_chars="",
        grams="eta da ez bat da",
        word_markers=["eta", "da", "ez", "bat", "zara", "naiz", "den", "zer"],
    ),
    # Welsh
    "cy": LangDef(
        "Welsh",
        "Latin",
        unique_chars="ŵŷ",
        common_chars="âêîôû",
        grams="y yr a ac yn",
        word_markers=["y", "yr", "a", "ac", "yn", "i", "ei", "ai", "yw", "ydy"],
    ),
    # Irish Gaelic
    "ga": LangDef(
        "Irish Gaelic",
        "Latin",
        unique_chars="",
        common_chars="áéíóú",
        grams="an na is agus",
        word_markers=["an", "na", "is", "agus", "go", "le", "ní", "den", "tá"],
    ),
    # Scottish Gaelic
    "gd": LangDef(
        "Scottish Gaelic",
        "Latin",
        common_chars="àèìòù",
        grams="agus an a tha",
        word_markers=["agus", "an", "a", "tha", "na", "is", "le", "air"],
    ),
    # Turkish
    "tr": LangDef(
        "Turkish",
        "Latin",
        unique_chars="ğ",
        common_chars="çışüö",
        grams="bir ve için de da",
        word_markers=["bir", "ve", "için", "de", "da", "bu", "ile", "ben", "sen"],
    ),
    "tr-TR": LangDef("Turkish (Turkey)", "Latin", dialect_of="tr"),
    "tr-CY": LangDef("Turkish (Cyprus)", "Latin", dialect_of="tr"),
    # Azerbaijani (Latin)
    "az": LangDef(
        "Azerbaijani",
        "Latin",
        unique_chars="ə",
        grams="və bir bu da",
        word_markers=["və", "bir", "bu", "da", "de", "ilə", "olan"],
    ),
    # Uzbek (Latin)
    "uz": LangDef(
        "Uzbek (Latin)",
        "Latin",
        common_chars="ʻ",
        grams="va bir bu ham",
        word_markers=["va", "bir", "bu", "ham", "uchun", "bilan"],
    ),
    # Maltese
    "mt": LangDef(
        "Maltese",
        "Latin",
        unique_chars="ħġ",
        common_chars="àèùż",
        grams="li il u ta",
        word_markers=["li", "il", "u", "ta", "din", "dan", "kif", "mhux"],
    ),
    # Indonesian
    "id": LangDef(
        "Indonesian",
        "Latin",
        grams="dan yang di ke pada adalah",
        word_markers=["dan", "yang", "di", "ke", "pada", "ini", "itu", "ada", "dengan", "adalah"],
    ),
    # Malay
    "ms": LangDef(
        "Malay",
        "Latin",
        grams="dan yang di ke pada",
        word_markers=["dan", "yang", "di", "ke", "pada", "ini", "itu", "ada", "dengan"],
    ),
    "ms-MY": LangDef(
        "Malay (Malaysia)",
        "Latin",
        dialect_of="ms",
    ),
    "ms-SG": LangDef(
        "Singlish/Malay (Singapore)",
        "Latin",
        dialect_of="ms",
    ),
    # Filipino / Tagalog
    "tl": LangDef(
        "Tagalog/Filipino",
        "Latin",
        grams="ng sa mga at",
        word_markers=["ang", "ng", "sa", "mga", "at", "ay", "na", "ko", "mo"],
    ),
    # Swahili
    "sw": LangDef(
        "Swahili",
        "Latin",
        grams="na ya wa ku",
        word_markers=["na", "ya", "wa", "ku", "ni", "katika", "kwa", "hii", "hiyo"],
    ),
    # Somali
    "so": LangDef(
        "Somali",
        "Latin",
        grams="iyo oo ka in",
        word_markers=["iyo", "oo", "ka", "in", "waa", "si", "ah", "ee"],
    ),
    # Yoruba
    "yo": LangDef(
        "Yoruba",
        "Latin",
        unique_chars="ẹọṣ",
        common_chars="",
        grams="ni ti ati fun",
        word_markers=["ni", "ti", "ati", "fun", "jẹ", "ọ", "ó"],
    ),
    # Igbo
    "ig": LangDef(
        "Igbo",
        "Latin",
        unique_chars="",
        common_chars="ụị",
        grams="na ya ọ n'",
        word_markers=["na", "ya", "ọ", "bụ", "nke", "ndi"],
    ),
    # Hausa
    "ha": LangDef(
        "Hausa",
        "Latin",
        unique_chars="ɓɗƙ",
        grams="da na a",
        word_markers=["da", "na", "a", "ba", "don", "sai", "mai"],
    ),
    # Zulu
    "zu": LangDef(
        "Zulu",
        "Latin",
        grams="uk' na ngob' uma",
        word_markers=["ukuthi", "nge", "uma", "noma", "futhi", "yebo"],
    ),
    # Afrikaans
    "af": LangDef(
        "Afrikaans",
        "Latin",
        grams="die en van is in",
        word_markers=["die", "en", "van", "is", "in", "dat", "nie", "het", "dit"],
    ),
    # Vietnamese
    "vi": LangDef(
        "Vietnamese",
        "Latin",
        unique_chars="đ",
        common_chars="àáâãèéêìíòóôõùúýăơưụịạậặẹệọộợựỵ",
        grams="của và để có",
        word_markers=["của", "và", "để", "có", "là", "tôi", "không", "được", "các"],
    ),
    # Yoruba, Igbo (covered above)
    # Esperanto
    "eo": LangDef(
        "Esperanto",
        "Latin",
        unique_chars="ĉĝĥĵŝŭ",
        grams="kaj estas en la",
        word_markers=["kaj", "estas", "en", "la", "ne", "de", "al", "mi"],
    ),
    # Cyrillic script
    # Russian
    "ru": LangDef(
        "Russian",
        "Cyrillic",
        unique_chars="",
        grams="что и в на не",
        word_markers=["что", "и", "в", "на", "не", "это", "он", "как", "я", "из"],
    ),
    # Ukrainian
    "uk": LangDef(
        "Ukrainian",
        "Cyrillic",
        unique_chars="іїєґ",
        grams="що і в на не",
        word_markers=["що", "і", "в", "на", "не", "це", "він", "як", "я", "із"],
    ),
    # Belarusian
    "be": LangDef(
        "Belarusian",
        "Cyrillic",
        unique_chars="ў",
        grams="і ў у на не",
        word_markers=["і", "ў", "у", "на", "не", "гэта", "як", "я", "ён"],
    ),
    # Bulgarian
    "bg": LangDef(
        "Bulgarian",
        "Cyrillic",
        unique_chars="",
        common_chars="ъ",
        grams="е и в на не да",
        word_markers=["е", "и", "в", "на", "не", "се", "от", "за", "с", "ще", "да"],
    ),
    # Serbian (Cyrillic)
    "sr": LangDef(
        "Serbian (Cyrillic)",
        "Cyrillic",
        unique_chars="ћђџљњ",
        grams="је и у на не",
        word_markers=["је", "и", "у", "на", "не", "се", "да", "су", "овај", "свет"],
    ),
    # Macedonian
    "mk": LangDef(
        "Macedonian",
        "Cyrillic",
        unique_chars="ѓѕјќ",
        grams="и на е во",
        word_markers=["и", "на", "е", "во", "не", "се", "да", "ги", "со", "кои"],
    ),
    # Kazakh (Cyrillic)
    "kk": LangDef(
        "Kazakh",
        "Cyrillic",
        unique_chars="әіңғүұқөһ",
        grams="және бар үшін",
        word_markers=["және", "бар", "үшін", "бұл", "жоқ", "деп"],
    ),
    # Mongolian (Cyrillic)
    "mn": LangDef(
        "Mongolian",
        "Cyrillic",
        unique_chars="өүё",
        grams="байна энэ нь",
        word_markers=["байна", "энэ", "нь", "болон", "гэж", "юм"],
    ),
    # Kyrgyz
    "ky": LangDef(
        "Kyrgyz",
        "Cyrillic",
        unique_chars="өүң",
        grams="жана бул да",
        word_markers=["жана", "бул", "да", "же", "болуп"],
    ),
    # Tajik
    "tg": LangDef(
        "Tajik",
        "Cyrillic",
        unique_chars="ғӣқӯҳҷ",
        grams="ва дар ин",
        word_markers=["ва", "дар", "ин", "ба", "ки"],
    ),
    # Arabic script
    # Modern Standard Arabic
    "ar": LangDef(
        "Arabic",
        "Arabic",
        grams="في من على إلى إن",
        word_markers=["في", "من", "على", "إلى", "هذا", "التي", "أن", "كان", "إن"],
    ),
    "ar-EG": LangDef(
        "Arabic (Egyptian)",
        "Arabic",
        dialect_of="ar",
    ),
    "ar-SA": LangDef(
        "Arabic (Saudi)",
        "Arabic",
        dialect_of="ar",
    ),
    "ar-LB": LangDef(
        "Arabic (Levantine)",
        "Arabic",
        dialect_of="ar",
    ),
    "ar-MA": LangDef(
        "Arabic (Moroccan Darija)",
        "Arabic",
        dialect_of="ar",
    ),
    "ar-IQ": LangDef(
        "Arabic (Iraqi)",
        "Arabic",
        dialect_of="ar",
    ),
    "ar-SY": LangDef(
        "Arabic (Syrian)",
        "Arabic",
        dialect_of="ar",
    ),
    # Persian / Farsi
    "fa": LangDef(
        "Persian (Farsi)",
        "Arabic",
        unique_chars="",
        common_chars="پچژگ",
        grams="است که در",
        word_markers=["است", "که", "در", "این", "را", "با", "به", "از", "او"],
    ),
    "fa-IR": LangDef("Persian (Iran)", "Arabic", dialect_of="fa"),
    "fa-AF": LangDef(
        "Dari (Afghanistan)",
        "Arabic",
        dialect_of="fa",
    ),
    # Urdu
    "ur": LangDef(
        "Urdu",
        "Arabic",
        unique_chars="ٹڈڑں",
        common_chars="ے",
        grams="کے اور ہے کہ",
        word_markers=["کے", "اور", "ہے", "کہ", "میں", "کی", "یہ", "ہیں", "نے"],
    ),
    # Pashto
    "ps": LangDef(
        "Pashto",
        "Arabic",
        unique_chars="ټډړښږ",
        grams="او د چې",
        word_markers=["او", "د", "چې", "دی", "کې", "چه", "ده"],
    ),
    # Sindhi
    "sd": LangDef(
        "Sindhi",
        "Arabic",
        unique_chars="ڄڃڂ",  # removed ج/ھ -- ordinary Arabic letters shared with ar/fa/ur, not Sindhi-specific
        grams="جي ۽ ان",
        word_markers=["جي", "۽", "ان", "آهي", "ڪيو"],
    ),
    # Kurdish (Arabic script)
    "ku": LangDef(
        "Kurdish (Sorani)",
        "Arabic",
        unique_chars="",
        grams="و له کہ",
        word_markers=["و", "له", "کہ", "بۆ", "هات", "دا", "ئه"],
    ),
    # Devanagari script
    "hi": LangDef(
        "Hindi",
        "Devanagari",
        grams="के और है कि",
        word_markers=["के", "और", "है", "कि", "में", "को", "से", "पर", "हैं"],
    ),
    "mr": LangDef(
        "Marathi",
        "Devanagari",
        unique_chars="ळ",
        grams="आणि आहे हे की",
        word_markers=["आणि", "आहे", "हे", "की", "मी", "त्या", "या", "ते"],
    ),
    "ne": LangDef(
        "Nepali",
        "Devanagari",
        grams="र छ को गर्न",
        word_markers=["र", "छ", "को", "यो", "त्यो", "मलाई", "भन्छ"],
    ),
    "sa": LangDef(
        "Sanskrit",
        "Devanagari",
        unique_chars="",
        grams="च एव तु",
        word_markers=["च", "एव", "तु", "वा", "न", "स्यात्", "अस्ति"],
    ),
    "kok": LangDef("Konkani", "Devanagari"),
    "mai": LangDef("Maithili", "Devanagari"),
    # Bengali script
    "bn": LangDef(
        "Bengali",
        "Bengali",
        grams="এবং যে তার",
        word_markers=["এবং", "যে", "তার", "আমি", "তুমি", "এই", "হয়", "থেকে"],
    ),
    "as": LangDef(
        "Assamese",
        "Bengali",
        unique_chars="ৱৰ",
        grams="আৰু যে তাৰ",
        word_markers=["আৰু", "যে", "তাৰ", "মই", "তুমি", "এই"],
    ),
    # Other Indian scripts
    "gu": LangDef(
        "Gujarati",
        "Gujarati",
        grams="અને કે ની",
        word_markers=["અને", "કે", "ની", "છે", "મારા", "તે", "પણ"],
    ),
    "pa": LangDef(
        "Punjabi (Gurmukhi)",
        "Gurmukhi",
        grams="ਅਤੇ ਕਿ ਦੇ",
        word_markers=["ਅਤੇ", "ਕਿ", "ਦੇ", "ਹੈ", "ਮੈਂ", "ਤੁਸੀਂ", "ਇਹ"],
    ),
    "or": LangDef(
        "Odia/Oriya",
        "Oriya",
        grams="ଏବଂ ଯେ ତାଙ୍କ",
        word_markers=["ଏବଂ", "ଯେ", "ତାଙ୍କ", "ଆମ", "ଏହି", "ସେ"],
    ),
    "ta": LangDef(
        "Tamil",
        "Tamil",
        grams="மற்றும் என்று அவர்",
        word_markers=["மற்றும்", "என்று", "அவர்", "இந்த", "என்", "ஆக", "அது"],
    ),
    "te": LangDef(
        "Telugu",
        "Telugu",
        grams="మరియు అని ఆ",
        word_markers=["మరియు", "అని", "ఆ", "ఈ", "అది", "నేను", "మీరు"],
    ),
    "kn": LangDef(
        "Kannada",
        "Kannada",
        grams="ಮತ್ತು ಎಂದು ಅವರ",
        word_markers=["ಮತ್ತು", "ಎಂದು", "ಅವರ", "ಈ", "ಅದು", "ನಾನು"],
    ),
    "ml": LangDef(
        "Malayalam",
        "Malayalam",
        unique_chars="ൺൾ",
        grams="ഒരു അതിന്‍ ഈ",
        word_markers=["ഒരു", "അതിന്", "ഈ", "ആ", "അവൻ", "ഞാൻ", "ഇത്"],
    ),
    "si": LangDef(
        "Sinhala", "Sinhala", grams="හා ද නම්", word_markers=["හා", "ද", "නම්", "ගේ", "ය", "ඔහු", "ඈ"]
    ),
    # East / Southeast Asian
    "zh": LangDef(
        "Chinese (Mandarin)",
        "CJK",
        grams="的 是 在 有 和",
        word_markers=["的", "是", "在", "有", "和", "我", "你", "他", "了", "们"],
    ),
    "zh-Hans": LangDef(
        "Chinese Simplified",
        "CJK",
        dialect_of="zh",
    ),
    "zh-Hant": LangDef(
        "Chinese Traditional",
        "CJK",
        dialect_of="zh",
    ),
    "yue": LangDef(
        "Cantonese",
        "CJK",
        dialect_of="zh",
    ),
    "ja": LangDef(
        "Japanese",
        "Hiragana",
        grams="は の を が で",
        word_markers=["は", "の", "を", "が", "で", "も", "と", "に", "です", "ます"],
    ),
    "ko": LangDef(
        "Korean",
        "Hangul",
        grams="이 가 을 은 는",
        word_markers=["이", "가", "을", "은", "는", "을", "와", "과", "도", "에서"],
    ),
    "th": LangDef(
        "Thai",
        "Thai",
        grams="ที่ ใน และ",
        word_markers=["ที่", "ใน", "และ", "ของ", "ว่า", "ไม่", "ให้", "ได้", "เป็น"],
    ),
    "lo": LangDef(
        "Lao", "Lao", grams="ທີ່ ແລະ ໃນ", word_markers=["ທີ່", "ແລະ", "ໃນ", "ຂອງ", "ວ່າ", "ບໍ່"]
    ),
    "my": LangDef(
        "Burmese/Myanmar",
        "Myanmar",
        grams="၏ ၌ နှင့်",
        word_markers=["၏", "ကို", "မှ", "နှင့်", "တွင်", "ဖြစ်", "သည်"],
    ),
    "km": LangDef(
        "Khmer/Cambodian",
        "Khmer",
        grams="នៃ ដែល ក្នុង",
        word_markers=["នៃ", "ដែល", "ក្នុង", "ជា", "ពី", "ទៅ", "មាន"],
    ),
    # Georgian / Armenian
    "ka": LangDef(
        "Georgian",
        "Georgian",
        grams="და რომ არ",
        word_markers=["და", "რომ", "არ", "ის", "მე", "ეს", "სე", "შე"],
    ),
    "hy": LangDef(
        "Armenian",
        "Armenian",
        grams="ն ի և",
        word_markers=["ն", "ի", "և", "է", "ոչ", "այն", "որ", "մ"],
    ),
    # Greek
    "el": LangDef(
        "Greek",
        "Greek",
        grams="και το τα",
        word_markers=["και", "το", "τα", "που", "για", "δεν", "ότι", "αν", "από"],
    ),
    # Hebrew
    "he": LangDef(
        "Hebrew",
        "Hebrew",
        grams="של בו ב",
        word_markers=["של", "בו", "בה", "לא", "כי", "את", "על", "הוא", "זה"],
    ),
    "yi": LangDef(
        "Yiddish", "Hebrew", grams="אויף פון", word_markers=["אויף", "פון", "אין", "אוי", "נישט"]
    ),
    # Ethiopian
    "am": LangDef(
        "Amharic",
        "Ethiopic",
        grams="እና ን ለ",
        word_markers=["እና", "ን", "ለ", "ነው", "ኧ", "ላይ", "ወደ", "እዚህ"],
    ),
    "ti": LangDef("Tigrinya", "Ethiopic", grams="ን ዝ ብ", word_markers=["ን", "ዝ", "ብ", "እዩ", "ኣለ"]),
    "om": LangDef(
        "Oromo", "Latin", grams="fi kan tti", word_markers=["fi", "kan", "tti", "dha", "moo", "ykn"]
    ),
    # Tibetan
    "bo": LangDef(
        "Tibetan", "Tibetan", grams="དང་ ལ་ ཀྱི་", word_markers=["དང་", "ལ་", "ཀྱི་", "ནི་", "ལས་", "ཡིན"]
    ),
    # Mongolian
    # (Cyrillic form covered above)
    # Other
    "tpi": LangDef(
        "Tok Pisin (Papua New Guinea)",
        "Latin",
        grams="na bilong long",
        word_markers=["na", "bilong", "long", "em", "ol", "wantaim", "mipela"],
    ),
    "haw": LangDef(
        "Hawaiian",
        "Latin",
        unique_chars="ʻ",  # okina (U+02BB) -- NOT the ASCII apostrophe used in English contractions
        grams="o ka a me",
        word_markers=["o", "ka", "a", "me", "no", "ke", "i", "ʻo"],
    ),
    "mi": LangDef(
        "Māori",
        "Latin",
        grams="ko te a o",
        word_markers=["ko", "te", "a", "o", "i", "ki", "he", "ngā", "tēnei"],
    ),
    "sm": LangDef(
        "Samoan",
        "Latin",
        grams="le a ma",
        word_markers=["le", "a", "ma", "o", "e", "i", "ua", "ia", "ona"],
    ),
    "fj": LangDef(
        "Fijian",
        "Latin",
        unique_chars="",
        grams="na ka me",
        word_markers=["na", "ka", "me", "o", "i", "e", "ko", "kei", "vaka"],
    ),
    "la": LangDef(
        "Latin (Classical)",
        "Latin",
        unique_chars="",
        grams="et in est ad",
        word_markers=["et", "in", "est", "ad", "non", "sed", "ut", "ex", "aut"],
    ),
    "oc": LangDef(
        "Occitan",
        "Latin",
        unique_chars="",
        common_chars="àèéòù",
        grams="de lo la que e",
        word_markers=["de", "lo", "la", "que", "e", "es", "per", "se"],
    ),
    "lmo": LangDef(
        "Lombard", "Latin", grams="de el la", word_markers=["de", "el", "la", "l'", "i", "e"]
    ),
    "vec": LangDef(
        "Venetian", "Latin", grams="de el la", word_markers=["de", "el", "la", "i", "e", "no", "xe"]
    ),
    "nap": LangDef(
        "Neapolitan", "Latin", grams="de e a", word_markers=["de", "e", "a", "è", "no", "ca"]
    ),
    "scn": LangDef(
        "Sicilian", "Latin", grams="di e lu", word_markers=["di", "e", "lu", "la", "e", "n", "s"]
    ),
}

# Build a quick lookup: script → set of language codes
_SCRIPT_LANGS: dict[str, list[str]] = defaultdict(list)
for code, defn in LANG_DB.items():
    _SCRIPT_LANGS[defn.script].append(code)

# Scripts written without spaces between words (scriptio continua) — word/gram
# markers can't be matched as whole tokens, so detection falls back to substring.
_NO_SPACE_SCRIPTS = {"CJK", "Hiragana", "Katakana", "Thai", "Lao", "Myanmar", "Khmer"}


#  Regional vocabulary cues (checked after the language is known)
#
# These are cues, not dialect identification. A word like "colour" or
# "vos" tells you the writer uses a spelling or form that is common in some
# regions. It doesn't tell you where the writer is from: people move, read
# other varieties and mix forms. So a cue list never names one variety unless
# several cues agree, and the strength label stops at "moderate".
#
# Each cue is (regex, weight, varieties). Weight guide:
#   1.5  distinctive grammatical form (vosotros, voseo verb forms)
#   1.0  regional word or spelling
#   0.5  regional but also heard elsewhere
# A cue shared by several varieties lists all of them, so it can't single one
# out on its own. Vulgar words and slurs are left out on purpose.

_COMMONWEALTH_EN = ("en-GB", "en-AU", "en-NZ", "en-IN", "en-ZA")
_VOSEO_ES = ("es-AR", "es-UY", "es-PY", "es-CR", "es-NI", "es-HN", "es-SV", "es-GT")
_RIOPLATENSE_ES = ("es-AR", "es-UY")

# Names for varieties that only appear as cue targets (not in LANG_DB).
REGION_NAMES: dict[str, str] = {
    "es-UY": "Spanish (Uruguay)",
    "es-PY": "Spanish (Paraguay)",
    "es-CR": "Spanish (Costa Rica)",
    "es-NI": "Spanish (Nicaragua)",
    "es-HN": "Spanish (Honduras)",
    "es-SV": "Spanish (El Salvador)",
    "es-GT": "Spanish (Guatemala)",
    "es-EC": "Spanish (Ecuador)",
    "ar-JO": "Arabic (Jordan)",
    "ar-PS": "Arabic (Palestine)",
    "ar-SD": "Arabic (Sudan)",
}

REGIONAL_CUES: dict[str, list[tuple[str, float, tuple[str, ...]]]] = {
    "en": [
        # US spelling and vocabulary (Canada shares some of it)
        (r"\b(?:color|honor|favor|labor|neighbor)s?\b", 1.0, ("en-US",)),
        (r"\b(?:center|theater)s?\b", 0.5, ("en-US",)),
        (r"\banalyz(?:e|ed|es|ing)\b", 1.0, ("en-US", "en-CA")),
        (r"\bgotten\b", 0.5, ("en-US", "en-CA")),
        (r"\bmath\b", 0.5, ("en-US", "en-CA")),
        (r"\b(?:elevator|apartment|gas station|sidewalk|trash can)\b", 0.5, ("en-US", "en-CA")),
        (r"\by'all\b", 1.0, ("en-US",)),
        # Commonwealth spelling: shared by the UK, Australia, New Zealand,
        # India and South Africa (Canada uses -our but usually -ize)
        (r"\b(?:colour|honour|favour|labour|neighbour)s?\b", 0.5, _COMMONWEALTH_EN + ("en-CA",)),
        (r"\b(?:centre|theatre)s?\b", 0.5, _COMMONWEALTH_EN + ("en-CA",)),
        (r"\banalys(?:e|ed|es|ing)\b", 0.5, _COMMONWEALTH_EN),
        (r"\b(?:maths|petrol|fortnight|whilst)\b", 0.5, _COMMONWEALTH_EN),
        (r"\b(?:telly|quid|cheeky)\b", 0.5, ("en-GB", "en-AU", "en-NZ")),
        (r"\b(?:arvo|servo|brekkie|footy)\b", 1.0, ("en-AU",)),
        (r"\b(?:heaps|yeah no)\b", 0.5, ("en-AU", "en-NZ")),
        (r"\b(?:jandals|chilly bin)\b", 1.0, ("en-NZ",)),
        (r"\b(?:toque|loonie|toonie|washroom|chesterfield)\b", 1.0, ("en-CA",)),
        (r"\b(?:prepone|do the needful|lakh|crore|tiffin)\b", 1.0, ("en-IN",)),
        (r"\b(?:braai|bakkie|howzit|lekker|eish)\b", 1.0, ("en-ZA",)),
    ],
    "es": [
        # vosotros and its verb forms: used in most of Spain
        (r"\bvosotr[oa]s\b", 1.5, ("es-ES",)),
        (r"\b\w+(?:áis|éis)\b", 1.0, ("es-ES",)),
        (r"\bos\b", 0.5, ("es-ES",)),
        (r"\b(?:ordenador|patatas|zumo|gafas|guay)\b", 1.0, ("es-ES",)),
        # voseo: standard in Argentina, Uruguay and Paraguay, and common in
        # much of Central America, so it doesn't point to one country
        (r"\bvos\b", 1.0, _VOSEO_ES),
        (
            r"\b(?:sos|tenés|querés|podés|sabés|hablás|vivís|decís|venís|mirá|vení|decime)\b",
            1.0,
            _VOSEO_ES,
        ),
        (r"\b(?:che|pibe|piba|laburo|laburar|copado|boliche)\b", 1.0, _RIOPLATENSE_ES),
        (r"\b(?:órale|chido|güero|mande|cuate|qué padre)\b", 1.0, ("es-MX",)),
        (r"\b(?:ahorita|chamba)\b", 0.5, ("es-MX", "es-PE", "es-GT", "es-HN")),
        (r"\b(?:parcero|bacano|dar papaya)\b", 1.0, ("es-CO",)),
        (r"\b(?:chévere|chevere)\b", 0.5, ("es-CO", "es-VE", "es-PE", "es-EC")),
        (r"\b(?:cachai|fome|pololo|polola|altiro)\b", 1.0, ("es-CL",)),
        (r"\b(?:jato|chibolo|chibola)\b", 1.0, ("es-PE",)),
        (r"\b(?:chamo|chama)\b", 1.0, ("es-VE",)),
        (r"\b(?:pana|vaina)\b", 0.5, ("es-VE", "es-CO", "es-EC")),
    ],
    "pt": [
        (r"\b(?:ônibus|geladeira|banheiro|celular|trem)\b", 1.0, ("pt-BR",)),
        (r"\b(?:você|a gente)\b", 0.5, ("pt-BR",)),
        # progressive: Brazil uses the gerund, Portugal uses a + infinitive
        (r"\b(?:estou|está|estamos|estão|estava|estavam) \w+ndo\b", 0.5, ("pt-BR",)),
        (r"\b(?:estou|estás|está|estamos|estão|estava|estavam) a \w+[aei]r\b", 1.0, ("pt-PT",)),
        (
            r"\b(?:autocarros?|casa de banho|frigorífico|telemóvel|equipa|comboio|pequeno-almoço)\b",
            1.0,
            ("pt-PT",),
        ),
        (r"\bfixe\b", 0.5, ("pt-PT",)),
    ],
    "fr": [
        (r"\b(?:magasiner|fin de semaine|dépanneur|tuque|chialer)\b", 1.0, ("fr-CA",)),
        (r"\b(?:courriel|char|chum)\b", 0.5, ("fr-CA",)),
        (r"\b(?:septante|nonante)\b", 1.0, ("fr-BE", "fr-CH")),
        (r"\bhuitante\b", 1.0, ("fr-CH",)),
        (r"\b(?:panosse|natel)\b", 1.0, ("fr-CH",)),
        (r"\bkot\b", 1.0, ("fr-BE",)),
    ],
    "de": [
        (r"\b(?:jänner|paradeiser|marille|sackerl)\b", 1.0, ("de-AT",)),
        (r"\b(?:heuer|erdäpfel|erdapfel|topfen)\b", 0.5, ("de-AT", "de-CH")),
        (r"\b(?:grüß gott|servus)\b", 0.5, ("de-AT",)),
        (r"\b(?:grüezi|znüni|natel|velo|güsel)\b", 1.0, ("de-CH",)),
    ],
    "nl": [
        (r"\b(?:gij|allez|goesting|plezant)\b", 1.0, ("nl-BE",)),
    ],
    "ar": [
        (r"\b(?:ازيك|كده|بتاع|إيه)\b", 1.0, ("ar-EG",)),
        (r"\b(?:فين|ليه)\b", 0.5, ("ar-EG", "ar-SD")),
        (r"\bمش\b", 0.5, ("ar-EG", "ar-LB", "ar-SY", "ar-JO", "ar-PS")),
        (r"\b(?:شو|هيك|هلق|منيح|بدي)\b", 1.0, ("ar-LB", "ar-SY", "ar-JO", "ar-PS")),
        (r"\b(?:واش|كيفاش|بزاف)\b", 1.0, ("ar-MA",)),
        (r"\b(?:شلون|شنو|هواي)\b", 1.0, ("ar-IQ",)),
        (r"\b(?:وش|ايش)\b", 0.5, ("ar-SA",)),
    ],
    "fa": [
        # Dari uses است- forms where Iranian Persian uses هست-
        (r"\b(?:استم|استی|استیم|استید)\b", 1.0, ("fa-AF",)),
    ],
    "zh": [
        # Cantonese-only characters (written Cantonese)
        (r"[嘅喺咗佢]", 1.0, ("yue",)),
        (r"[咩乜囉啫]", 0.5, ("yue",)),
        # Script variants, not dialects: Simplified vs Traditional characters
        (r"[个时来说为问样国]", 1.0, ("zh-Hans",)),
        (r"[個時來說為問樣國]", 1.0, ("zh-Hant",)),
    ],
}

# Kept for older imports: variety code -> [(regex, weight)].
DIALECT_PATTERNS: dict[str, list[tuple[str, float]]] = defaultdict(list)
for _cues in REGIONAL_CUES.values():
    for _pattern, _weight, _varieties in _cues:
        for _variety in _varieties:
            DIALECT_PATTERNS[_variety].append((_pattern, _weight))
DIALECT_PATTERNS = dict(DIALECT_PATTERNS)


def variety_name(code: str) -> str:
    """Readable name for a regional variety code."""
    defn = LANG_DB.get(code)
    return defn.name if defn else REGION_NAMES.get(code, code)


# A variety is named only if it reaches this score and leads the next one.
REGIONAL_CUE_THRESHOLD = 2.0
REGIONAL_CUE_NOTE = (
    "Regional vocabulary cues are words or forms that are more common in some "
    "regions. They do not identify where the writer is from."
)


#  Result dataclasses


@dataclass
class ScriptInfo:
    """Script composition of a text."""

    dominant: str  # most common script
    distribution: dict[str, float]  # script → fraction of characters
    is_mixed: bool  # True if ≥2 scripts each ≥10 %
    languages_for_script: list[str]  # candidate language codes


@dataclass
class LanguageMatch:
    code: str  # BCP 47 language code
    name: str  # human-readable name
    confidence: float
    is_dialect: bool
    dialect_of: Optional[str]


@dataclass
class DetectionResult:
    language: str  # top language code
    dialect: Optional[str]  # most specific dialect code, if detected
    name: str  # human-readable name of top match
    script: str  # dominant script
    confidence: float  # 0.0–1.0
    top: list[LanguageMatch]  # ranked list (up to top_n)
    is_mixed: bool  # True if multiple scripts detected
    # Regional vocabulary cues for the top language (see regional_cues())
    regional_cues: Optional[dict] = None


#  Core detector


class LanguageDetector:
    """Detects the language of a text and lists regional vocabulary cues.

    Uses three layers:
      1. Unicode script detection, which narrows the candidate set
      2. Distinctive characters, common words and n-grams per candidate
      3. Regional vocabulary cues for the top language (regional_cues())

    Measured accuracy on UD PUD sentences in 20 languages is in
    results/language_id.json (scripts/analysis/evaluate_language_id.py).
    It drops a lot on 1-3 word inputs; close pairs like Spanish, Galician
    and Portuguese are often confused.

    To improve accuracy, call fit() with labelled text samples.
    """

    def __init__(self) -> None:
        # Trained trigram profiles: lang_code → Counter of trigrams
        self._trigram_profiles: dict[str, Counter] = {}
        # Compiled regional cue regexes, per base language
        self._cue_re: dict[str, list[tuple[re.Pattern, float, tuple[str, ...]]]] = {
            lang: [(re.compile(pat, re.IGNORECASE), w, v) for pat, w, v in cues]
            for lang, cues in REGIONAL_CUES.items()
        }

    # Public API

    def detect_script(self, text: str) -> ScriptInfo:
        """Identify the Unicode scripts present in this text."""
        counts: Counter = Counter()
        total = 0
        for ch in text:
            script = codepoint_to_script(ord(ch))
            if script not in ("ASCII", "Digit", "Unknown"):
                counts[script] += 1
                total += 1
        if total == 0:
            return ScriptInfo("Latin", {"Latin": 1.0}, False, list(_SCRIPT_LANGS["Latin"]))

        dist = {s: c / total for s, c in counts.most_common()}
        dominant = counts.most_common(1)[0][0]
        is_mixed = sum(1 for v in dist.values() if v >= 0.10) >= 2

        # Language candidates for dominant script
        candidates = list(_SCRIPT_LANGS.get(dominant, []))

        # Special cases: Hiragana/Katakana → Japanese
        if "Hiragana" in dist or "Katakana" in dist:
            dominant = "Hiragana"
            candidates = ["ja"]
        # Hangul → Korean
        elif "Hangul" in dist:
            dominant = "Hangul"
            candidates = ["ko"]

        return ScriptInfo(dominant, dist, is_mixed, candidates)

    def detect(
        self,
        text: str,
        top_n: int = 5,
        min_chars: int = 3,
    ) -> DetectionResult:
        """Detect language and dialect.

        Returns a DetectionResult with ranked candidates.
        """
        if not text or len(text.strip()) < min_chars:
            return DetectionResult("und", None, "Undetermined", "Unknown", 0.0, [], False)

        # Layer 1: script
        script_info = self.detect_script(text)

        # Build candidate list: script-appropriate languages only
        candidates = self._get_candidates(text, script_info)

        if not candidates:
            return DetectionResult(
                "und", None, "Undetermined", script_info.dominant, 0.0, [], script_info.is_mixed
            )

        # Sort by score
        ranked = sorted(candidates.items(), key=lambda x: x[1], reverse=True)

        # Normalise to confidence in [0,1]
        top_score = ranked[0][1]
        bottom = ranked[-1][1] if len(ranked) > 1 else 0.0
        rng = top_score - bottom if top_score > bottom else 1.0

        top_matches: list[LanguageMatch] = []
        for code, score in ranked[:top_n]:
            defn = LANG_DB.get(code)
            if defn is None:
                continue
            conf = min(1.0, (score - bottom) / rng) if rng > 0 else 1.0
            top_matches.append(
                LanguageMatch(
                    code=code,
                    name=defn.name,
                    confidence=round(conf, 4),
                    is_dialect=defn.dialect_of is not None,
                    dialect_of=defn.dialect_of,
                )
            )

        if not top_matches:
            return DetectionResult(
                "und", None, "Undetermined", script_info.dominant, 0.0, [], False
            )

        best = top_matches[0]
        parent_code = best.dialect_of if best.is_dialect else best.code

        # Layer 3: regional vocabulary cues (on the top parent language)
        cues = self.regional_cues(text, parent_code)
        dialect = cues["variety"]

        # Build final confidence (penalise if margin over 2nd is small)
        raw_conf = best.confidence
        if len(top_matches) > 1:
            margin = best.confidence - top_matches[1].confidence
            raw_conf = min(1.0, raw_conf * (0.5 + margin))

        return DetectionResult(
            language=parent_code,
            dialect=dialect,
            name=LANG_DB.get(parent_code, LangDef("?", "?")).name,
            script=script_info.dominant,
            confidence=round(raw_conf, 4),
            top=top_matches,
            is_mixed=script_info.is_mixed,
            regional_cues=cues,
        )

    def detect_dialect(self, text: str, language_code: str) -> Optional[str]:
        """Given a known language, return the variety its regional cues point to, if any."""
        return self.regional_cues(text, language_code)["variety"]

    def regional_cues(self, text: str, language_code: str) -> dict:
        """Find regional vocabulary cues for a language that is already known.

        Returns the matched cues, a per-variety score and a strength label.
        "variety" is set only when the cues add up to REGIONAL_CUE_THRESHOLD
        and one variety leads the rest. Strength is "none", "weak" or
        "moderate"; a handful of words never makes it stronger than that.
        """
        base = language_code.split("-")[0]
        matched = []
        scores: dict[str, float] = defaultdict(float)
        for regex, weight, varieties in self._cue_re.get(base, []):
            forms = sorted({m.group(0).lower() for m in regex.finditer(text)})[:3]
            if not forms:
                continue
            matched.append({"forms": forms, "weight": weight, "varieties": list(varieties)})
            for variety in varieties:
                scores[variety] += weight * len(forms)
        ranked = sorted(scores.items(), key=lambda item: -item[1])
        # Varieties tied at the top score. Shared cues (voseo, Commonwealth
        # spelling) give a tie, which is reported as a group of regions.
        leaders: list[str] = []
        if ranked and ranked[0][1] >= REGIONAL_CUE_THRESHOLD:
            best = ranked[0][1]
            leaders = [code for code, score in ranked if score == best]
            others = [score for _, score in ranked if score < best]
            if others and best - others[0] < 0.5:
                leaders = []
        variety = leaders[0] if len(leaders) == 1 else None
        return {
            "variety": variety,
            "variety_name": variety_name(variety) if variety else None,
            "points_to": [variety_name(code) for code in leaders],
            "strength": "moderate" if leaders else "weak" if matched else "none",
            "cues": matched,
            "scores": {code: round(score, 2) for code, score in ranked},
            "note": REGIONAL_CUE_NOTE,
            "method": "rule",
        }

    def fit(self, text: str, language_code: str) -> None:
        """Train / update trigram profile for a language from raw text."""
        profile = self._trigram_profiles.setdefault(language_code, Counter())
        clean = text.lower()
        for i in range(len(clean) - 2):
            tri = clean[i : i + 3]
            if any(c.isalpha() for c in tri):
                profile[tri] += 1
        # Normalise
        total = sum(profile.values())
        if total:
            for k in profile:
                profile[k] /= total

    def save(self, path: str | Path) -> None:
        data = {k: dict(v) for k, v in self._trigram_profiles.items()}
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2))

    def load(self, path: str | Path) -> None:
        data = json.loads(Path(path).read_text())
        self._trigram_profiles = {k: Counter(v) for k, v in data.items()}

    # Internal

    def _get_candidates(
        self,
        text: str,
        script_info: ScriptInfo,
    ) -> dict[str, float]:
        """Score all plausible candidates for this text."""
        text_lower = text.lower()
        char_set = set(text_lower)
        # Split on whitespace/punctuation rather than \b\w+\b: the latter
        # excludes Unicode combining marks (category Mc/Mn), which mangles
        # Devanagari/Bengali/Tamil/etc. words that carry vowel-sign matras.
        words = set(w for w in re.split(r'[\s।॥.,;:!?()«»"\'…—–\-]+', text_lower) if w)
        scores: dict[str, float] = defaultdict(float)

        # Only evaluate languages matching the dominant script(s).
        # Built via dict.fromkeys (not a set) so iteration order is
        # deterministic — ties between equally-scored candidates resolve
        # in favor of whichever LANG_DB entry was defined first, instead
        # of depending on Python's per-process string hash order.
        relevant_scripts = [s for s, frac in script_info.distribution.items() if frac >= 0.05]
        relevant_langs: dict[str, None] = {}
        for script in relevant_scripts:
            for code in _SCRIPT_LANGS.get(script, []):
                relevant_langs[code] = None
        # Also include Hiragana → ja, Hangul → ko
        if "Hiragana" in relevant_scripts or "Katakana" in relevant_scripts:
            relevant_langs["ja"] = None
        if "Hangul" in relevant_scripts:
            relevant_langs["ko"] = None

        for code in relevant_langs:
            defn = LANG_DB.get(code)
            if defn is None:
                continue

            score = 0.0

            # Unique characters (strongest signal — each unique char = +3)
            for ch in defn.unique_chars:
                if ch in char_set:
                    score += 3.0
                elif ch.lower() in char_set:
                    score += 2.0

            # Common characters
            common_present = sum(1 for ch in defn.common_chars if ch in char_set)
            score += common_present * 0.5

            # Word markers
            # Scripts written without spaces between words (scriptio continua):
            # whole-token matching is meaningless, so fall back to substring.
            no_space_script = defn.script in _NO_SPACE_SCRIPTS

            word_hits = 0
            for w in defn.word_markers:
                if w in words or (no_space_script and w in text_lower):
                    word_hits += 1
            score += word_hits * 1.2

            # Gram matching (word-boundary for spaced scripts; substring for
            # scriptio continua scripts like CJK/Hiragana/Thai)
            gram_hits = 0
            for gram in defn.grams.split():
                if gram in words or (no_space_script and gram in text_lower):
                    gram_hits += 1
            score += gram_hits * 0.8

            # Trigram profile match (if trained)
            if code in self._trigram_profiles:
                score += self._trigram_score(text_lower, self._trigram_profiles[code]) * 2.0

            # Small boost for non-dialect (base language)
            if defn.dialect_of is None:
                score += 0.2

            if score > 0:
                scores[code] = score

        return dict(scores)

    def _trigram_score(self, text: str, profile: Counter) -> float:
        """Cosine-like similarity between text trigrams and a trained profile."""
        text_tri: Counter = Counter()
        for i in range(len(text) - 2):
            tri = text[i : i + 3]
            if any(c.isalpha() for c in tri):
                text_tri[tri] += 1
        total = sum(text_tri.values()) or 1
        score = 0.0
        for tri, cnt in text_tri.items():
            if tri in profile:
                score += (cnt / total) * profile[tri]
        return score

    def available_languages(self) -> list[tuple[str, str]]:
        """Return list of (code, name) for all languages in the database."""
        return [
            (code, defn.name) for code, defn in sorted(LANG_DB.items()) if defn.dialect_of is None
        ]

    def available_dialects(self) -> list[tuple[str, str, str]]:
        """Return list of (code, name, parent_code) for all dialects."""
        return [
            (code, defn.name, defn.dialect_of)
            for code, defn in sorted(LANG_DB.items())
            if defn.dialect_of is not None
        ]
