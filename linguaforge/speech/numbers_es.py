"""Spell out Spanish numbers written as digits, only where the spoken form is certain.

Speech transcripts must say what was spoken. "1990" is read "mil novecientos
noventa", but "21" can be "veintiuno", "veintiún" or "veintiuna" depending on
the noun that follows, and "1.500" may be a thousand separator or a decimal.
So ``spell_numbers`` rewrites only plain whole numbers whose reading does not
depend on gender (no final "uno") and percentages, and returns None for a
transcript it cannot rewrite with confidence; the importer then drops that
clip rather than guess.
"""

from __future__ import annotations

import re

UNITS = (
    "cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce "
    "quince dieciséis diecisiete dieciocho diecinueve veinte veintiuno veintidós veintitrés "
    "veinticuatro veinticinco veintiséis veintisiete veintiocho veintinueve"
).split()
TENS = {3: "treinta", 4: "cuarenta", 5: "cincuenta", 6: "sesenta", 7: "setenta", 8: "ochenta"}
TENS[9] = "noventa"
HUNDREDS = {
    1: "ciento",
    2: "doscientos",
    3: "trescientos",
    4: "cuatrocientos",
    5: "quinientos",
    6: "seiscientos",
    7: "setecientos",
    8: "ochocientos",
    9: "novecientos",
}
MAX = 999_999_999
# A run of digits that is a whole token: not part of 1.500, 3,5, 2º, 10:30 or A4.
NUMBER = re.compile(r"(?<![\w.,:/])(\d+)(\s*%)?(?![\w:/º°ª]|[.,]\d)")


def _below_thousand(n: int) -> str:
    if n < 30:
        return UNITS[n]
    if n < 100:
        tens, unit = divmod(n, 10)
        return TENS[tens] + (" y " + UNITS[unit] if unit else "")
    if n == 100:
        return "cien"
    hundreds, rest = divmod(n, 100)
    return HUNDREDS[hundreds] + (" " + _below_thousand(rest) if rest else "")


def number_to_words(n: int) -> str:
    """Cardinal number in words, masculine form ("veintiuno", "ciento uno")."""
    if not 0 <= n <= MAX:
        raise ValueError(f"Out of range: {n}")
    if n < 1000:
        return _below_thousand(n)
    millions, rest = divmod(n, 1_000_000)
    thousands, units = divmod(rest, 1000)
    parts = []
    if millions:
        # "un millón", "veintiún millones": the apocopated form before a noun.
        lead = _below_thousand(millions)
        lead = re.sub(r"uno$", "ún" if millions > 1 else "un", lead)
        parts.append(lead + (" millón" if millions == 1 else " millones"))
    if thousands:
        lead = "" if thousands == 1 else _below_thousand(thousands)
        lead = re.sub(r"uno$", "ún", lead)
        parts.append((lead + " mil").strip())
    if units:
        parts.append(_below_thousand(units))
    return " ".join(parts)


YEAR_CONTEXT = re.compile(r"(?:\b(?:en|de|del|desde|hasta|año|años|el)\s+)$", re.IGNORECASE)


def _gender_free(n: int) -> bool:
    """True when the spoken form doesn't depend on the following noun.

    Final "uno" (veintiuno/veintiuna) and hundreds from 200 (doscientos/
    doscientas) agree with the noun, in the units and in the thousands;
    "millón" is masculine, so millions never do.
    """
    for group in (n % 1000, (n // 1000) % 1000):
        if (group % 10 == 1 and group % 100 != 11) or group // 100 >= 2:
            return False
    return True


def spell_numbers(text: str) -> str | None:
    """``text`` with its digits spelled out, or None when that isn't certain."""
    failed = False

    def replace(match: re.Match) -> str:
        nonlocal failed
        digits, percent = match.group(1), match.group(2)
        n = int(digits)
        year = (
            not percent
            and 1000 <= n <= 2099
            and YEAR_CONTEXT.search(text[: match.start()]) is not None
        )
        if (len(digits) > 1 and digits[0] == "0") or n > MAX or not (year or _gender_free(n)):
            failed = True
            return match.group(0)
        return number_to_words(n) + (" por ciento" if percent else "")

    out = NUMBER.sub(replace, text)
    if failed or re.search(r"\d", out):
        return None
    return out
