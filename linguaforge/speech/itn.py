"""Write spoken numbers as digits: "at three thirty" -> "at 3:30".

The recognisers output words only ("the meeting is on december twenty second at
three thirty"). This turns the number words they produce back into the written
form a person would type, for English and Spanish. Only patterns whose reading
is clear are rewritten; anything ambiguous is left as words:

- numbers 10 and over ("gate twelve" -> "gate 12", "two thousand five hundred"
  -> "2,500"); 0-9 stay words unless they are part of one of the patterns below
- decimals ("three point five" -> "3.5"), percent ("ninety eight point six
  percent" -> "98.6%"), money ("forty nine dollars and ninety nine cents" ->
  "$49.99")
- clock times after "at", "by", "until", "from", "around", "before", "after" or
  before "am"/"pm"/"o'clock" ("at seven fifteen" -> "at 7:15")
- dates after a month ("december twenty second" -> "december 22nd",
  "october fifteen twenty twenty four" -> "october 15, 2024") and years read in
  pairs ("nineteen ninety nine" -> "1999")
- ordinals 11th and over ("the twenty first century" -> "the 21st century")

Spanish follows the same idea with its own patterns ("a las tres y media" ->
"a las 3:30", "veintidós de diciembre" -> "22 de diciembre", "cincuenta por
ciento" -> "50 %"); Spanish decimals use a comma.

`to_spoken` reverses what this module writes, so a transcript the user edited in
the app can be stored in the spoken form the speech models train on. Capital
letters and punctuation are a separate step (punctuation.py); this module keeps
the case of words it does not change.
"""

from __future__ import annotations

import re

# ── English ────────────────────────────────────────────────────────────────

EN_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}  # fmt: skip
EN_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}  # fmt: skip
EN_SCALES = {"thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000}
EN_ORDINALS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
    "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11,
    "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15,
    "sixteenth": 16, "seventeenth": 17, "eighteenth": 18, "nineteenth": 19,
    "twentieth": 20, "thirtieth": 30,
}  # fmt: skip
EN_MONTHS = {
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
}  # fmt: skip
# "may" and "march" are also ordinary words; they count as months only when a
# day number follows.
EN_TIME_BEFORE = {"at", "by", "until", "till", "from", "around", "before", "after", "about"}
EN_YEAR_BEFORE = {"in", "since", "of", "from", "until", "by", "year", "summer", "winter"}


def _en_ordinal_suffix(n: int) -> str:
    if 10 <= n % 100 <= 20:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


def _en_number(words: list[str], i: int) -> tuple[int, int] | None:
    """The cardinal starting at words[i]: (value, words used), or None.

    Reads "two thousand five hundred and six", "a hundred", "twenty four".
    Stops before a word that would make a second number ("twenty twenty").
    """
    total = 0
    current = 0
    j = i
    seen = False
    last = None  # "unit", "teen", "tens", "hundred", "scale"
    while j < len(words):
        w = words[j]
        if w in EN_UNITS:
            v = EN_UNITS[w]
            if last in ("unit", "teen") or (last == "tens" and v >= 10):
                break
            if last == "tens" and v == 0:
                break
            current += v
            last = "teen" if v >= 10 else "unit"
        elif w in EN_TENS:
            if last in ("unit", "teen", "tens"):
                break
            current += EN_TENS[w]
            last = "tens"
        elif w == "hundred":
            if last not in ("unit", "teen") or current % 100 == 0 and current >= 100:
                if not (j > i and words[j - 1] == "a" and not seen):
                    break
                current = 1
            current *= 100
            last = "hundred"
        elif w in EN_SCALES:
            if not seen and not (j > i and words[j - 1] == "a"):
                break
            if j > i and words[j - 1] == "a" and current == 0:
                current = 1
            scale = EN_SCALES[w]
            if total and total < scale * 1000 and total % (scale * 1000) == 0:
                break
            total += current * scale
            current = 0
            last = "scale"
        elif w == "and" and last in ("hundred", "scale") and j + 1 < len(words):
            nxt = words[j + 1]
            if nxt in EN_UNITS or nxt in EN_TENS:
                j += 1
                continue
            break
        elif (
            w == "a" and not seen and j + 1 < len(words) and words[j + 1] in ("hundred", "thousand")
        ):
            j += 1
            continue
        else:
            break
        seen = True
        j += 1
    if not seen:
        return None
    while j > i and words[j - 1] in ("and", "a"):
        j -= 1
    return total + current, j - i


def _en_two_digits(words: list[str], i: int) -> tuple[int, int] | None:
    """A number below 100 written as at most two words ("forty five", "oh five")."""
    if i >= len(words):
        return None
    w = words[i]
    if w in ("oh", "o") and i + 1 < len(words) and words[i + 1] in EN_UNITS:
        v = EN_UNITS[words[i + 1]]
        return (v, 2) if 1 <= v <= 9 else None
    if w in EN_TENS:
        if i + 1 < len(words) and words[i + 1] in EN_UNITS and 1 <= EN_UNITS[words[i + 1]] <= 9:
            return EN_TENS[w] + EN_UNITS[words[i + 1]], 2
        return EN_TENS[w], 1
    if w in EN_UNITS:
        return EN_UNITS[w], 1
    return None


def _en_year(words: list[str], i: int) -> tuple[int, int] | None:
    """A year read in pairs ("nineteen ninety nine", "twenty oh five") or "two thousand five"."""
    if i >= len(words):
        return None
    first = words[i]
    if first in EN_UNITS and 11 <= EN_UNITS[first] <= 19 or first == "twenty":
        high = EN_UNITS.get(first) or 20
        if i + 1 < len(words) and words[i + 1] == "hundred":
            return high * 100, 2
        rest = _en_two_digits(words, i + 1)
        if rest and (rest[0] >= 10 or words[i + 1] in ("oh", "o")):
            return high * 100 + rest[0], 1 + rest[1]
        return None
    if first == "two" and i + 1 < len(words) and words[i + 1] == "thousand":
        j = i + 2
        if j < len(words) and words[j] == "and":
            j += 1
        rest = _en_two_digits(words, j)
        if rest and not (j + rest[1] < len(words) and words[j + rest[1]] == "hundred"):
            return 2000 + rest[0], j - i + rest[1]
        return 2000, 2
    return None


def _en_day(words: list[str], i: int) -> tuple[str, int] | None:
    """A day of the month, kept as spoken: "twenty second" -> "22nd", "fifteen" -> "15"."""
    if i >= len(words):
        return None
    w = words[i]
    if w in EN_TENS and i + 1 < len(words) and words[i + 1] in EN_ORDINALS:
        v = EN_TENS[w] + EN_ORDINALS[words[i + 1]]
        if v <= 31 and EN_ORDINALS[words[i + 1]] <= 9:
            return f"{v}{_en_ordinal_suffix(v)}", 2
    if w in EN_ORDINALS and EN_ORDINALS[w] <= 31:
        v = EN_ORDINALS[w]
        return f"{v}{_en_ordinal_suffix(v)}", 1
    two = _en_two_digits(words, i)
    if two and 1 <= two[0] <= 31 and words[i] not in ("oh", "o"):
        return str(two[0]), two[1]
    return None


def _en_decimal_digits(words: list[str], i: int) -> tuple[str, int]:
    digits = ""
    j = i
    while j < len(words) and (words[j] in EN_UNITS and EN_UNITS[words[j]] <= 9 or words[j] == "oh"):
        digits += "0" if words[j] == "oh" else str(EN_UNITS[words[j]])
        j += 1
    return digits, j - i


def _group(n: int) -> str:
    return f"{n:,}" if n >= 1000 else str(n)


def _en_ordinal(words: list[str], i: int) -> tuple[str, int] | None:
    """An ordinal 11th or over ("twenty first", "hundredth" is left alone)."""
    w = words[i]
    if w in EN_TENS and i + 1 < len(words) and words[i + 1] in EN_ORDINALS:
        unit = EN_ORDINALS[words[i + 1]]
        if unit <= 9:
            v = EN_TENS[w] + unit
            return f"{v}{_en_ordinal_suffix(v)}", 2
    if w in EN_ORDINALS and EN_ORDINALS[w] >= 11:
        v = EN_ORDINALS[w]
        return f"{v}{_en_ordinal_suffix(v)}", 1
    return None


def _en_time(words: list[str], i: int) -> tuple[str, int] | None:
    """A clock time "seven fifteen" / "three thirty" / "nine oh five" (hour 1-12)."""
    hour = _en_two_digits(words, i)
    if not hour or not 1 <= hour[0] <= 12 or hour[1] != 1:
        return None
    minutes = _en_two_digits(words, i + 1)
    if minutes and (minutes[0] >= 10 or words[i + 1] in ("oh", "o")) and minutes[0] <= 59:
        return f"{hour[0]}:{minutes[0]:02d}", 1 + minutes[1]
    return None


def _en_ampm(words: list[str], j: int) -> tuple[str, int] | None:
    if j < len(words) and words[j] in ("am", "pm"):
        return f" {words[j][0]}.m.", 1
    if j + 1 < len(words) and words[j] in ("a", "p") and words[j + 1] == "m":
        return f" {words[j]}.m.", 2
    return None


def _en_rewrite(words: list[str]) -> list[str]:
    lower = [w.lower() for w in words]
    out: list[str] = []
    i = 0
    while i < len(lower):
        prev = lower[i - 1] if i else ""
        # Dates: a month, then a day, then maybe a year.
        if lower[i] in EN_MONTHS:
            day = _en_day(lower, i + 1)
            if day:
                text = f"{words[i]} {day[0]}"
                j = i + 1 + day[1]
                year = _en_year(lower, j)
                if year and day[0].isdigit():
                    text = f"{text}, {year[0]}"
                    j += year[1]
                elif year:
                    text = f"{text}, {year[0]}"
                    j += year[1]
                out.append(text)
                i = j
                continue
        # "the twenty second of december"
        if lower[i] not in EN_MONTHS:
            ordinal = _en_ordinal(lower, i) or (
                (f"{EN_ORDINALS[lower[i]]}{_en_ordinal_suffix(EN_ORDINALS[lower[i]])}", 1)
                if lower[i] in EN_ORDINALS
                and i + 2 < len(lower)
                and lower[i + 1] == "of"
                and lower[i + 2] in EN_MONTHS
                and prev == "the"
                else None
            )
            if ordinal:
                out.append(ordinal[0])
                i += ordinal[1]
                continue
        # Years after "in", "since" ...: "in nineteen ninety nine".
        if prev in EN_YEAR_BEFORE:
            year = _en_year(lower, i)
            if year:
                out.append(str(year[0]))
                i += year[1]
                continue
        # Clock times.
        time = _en_time(lower, i)
        if time:
            after = _en_ampm(lower, i + time[1])
            if prev in EN_TIME_BEFORE or after:
                text, used = time
                if after:
                    text += after[0]
                    used += after[1]
                out.append(text)
                i += used
                continue
        number = _en_number(lower, i)
        if number:
            value, used = number
            j = i + used
            # Decimals: "three point five".
            if j + 1 < len(lower) and lower[j] == "point":
                digits, n = _en_decimal_digits(lower, j + 1)
                if digits:
                    text = f"{_group(value)}.{digits}"
                    j += 1 + n
                    if j < len(lower) and lower[j] == "percent":
                        out.append(text + "%")
                        i = j + 1
                        continue
                    if j < len(lower) and lower[j] in ("dollars", "dollar"):
                        out.append(f"${text}")
                        i = j + 1
                        continue
                    out.append(text)
                    i = j
                    continue
            if j < len(lower) and lower[j] == "percent":
                out.append(f"{_group(value)}%")
                i = j + 1
                continue
            if j < len(lower) and lower[j] in ("dollars", "dollar", "bucks"):
                text = f"${_group(value)}"
                k = j + 1
                if k + 1 < len(lower) and lower[k] == "and":
                    cents = _en_number(lower, k + 1)
                    if cents and cents[0] < 100 and k + 1 + cents[1] < len(lower):
                        if lower[k + 1 + cents[1]] in ("cents", "cent"):
                            text += f".{cents[0]:02d}"
                            k += 2 + cents[1]
                out.append(text)
                i = k
                continue
            ampm = _en_ampm(lower, j)
            if ampm and 1 <= value <= 12:
                out.append(f"{value}{ampm[0]}")
                i = j + ampm[1]
                continue
            # Two numbers in a row that read as a year: "twenty twenty four".
            year = _en_year(lower, i)
            if year and year[1] > used:
                out.append(str(year[0]))
                i += year[1]
                continue
            if lower[i] == "a":
                out.append(words[i])
                i += 1
                continue
            if value >= 1_000_000 and value % 1_000_000 == 0:
                big, name = (
                    (value // 1_000_000_000, "billion")
                    if value % 1_000_000_000 == 0
                    else (value // 1_000_000, "million")
                )
                out.append(f"{big} {name}")
                i = j
                continue
            if value >= 10:
                out.append(_group(value))
                i = j
                continue
        out.append(words[i])
        i += 1
    return out


# ── Spanish ────────────────────────────────────────────────────────────────

ES_UNITS = {
    "cero": 0, "un": 1, "uno": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4,
    "cinco": 5, "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10,
    "once": 11, "doce": 12, "trece": 13, "catorce": 14, "quince": 15,
    "dieciséis": 16, "diecisiete": 17, "dieciocho": 18, "diecinueve": 19,
    "veinte": 20, "veintiuno": 21, "veintiún": 21, "veintiuna": 21,
    "veintidós": 22, "veintitrés": 23, "veinticuatro": 24, "veinticinco": 25,
    "veintiséis": 26, "veintisiete": 27, "veintiocho": 28, "veintinueve": 29,
}  # fmt: skip
ES_TENS = {
    "treinta": 30, "cuarenta": 40, "cincuenta": 50, "sesenta": 60,
    "setenta": 70, "ochenta": 80, "noventa": 90,
}  # fmt: skip
ES_HUNDREDS = {
    "cien": 100, "ciento": 100, "doscientos": 200, "doscientas": 200,
    "trescientos": 300, "trescientas": 300, "cuatrocientos": 400,
    "cuatrocientas": 400, "quinientos": 500, "quinientas": 500,
    "seiscientos": 600, "seiscientas": 600, "setecientos": 700,
    "setecientas": 700, "ochocientos": 800, "ochocientas": 800,
    "novecientos": 900, "novecientas": 900,
}  # fmt: skip
ES_MONTHS = {
    "enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
    "septiembre", "setiembre", "octubre", "noviembre", "diciembre",
}  # fmt: skip
ES_MINUTES = {"media": 30, "cuarto": 15}


def _es_below_thousand(words: list[str], i: int) -> tuple[int, int] | None:
    j = i
    value = 0
    if j < len(words) and words[j] in ES_HUNDREDS:
        value = ES_HUNDREDS[words[j]]
        j += 1
        if words[j - 1] == "cien":
            return value, j - i
    if j < len(words) and words[j] in ES_TENS:
        value += ES_TENS[words[j]]
        j += 1
        if (
            j + 1 < len(words)
            and words[j] == "y"
            and words[j + 1] in ES_UNITS
            and 1 <= ES_UNITS[words[j + 1]] <= 9
        ):
            value += ES_UNITS[words[j + 1]]
            j += 2
    elif j < len(words) and words[j] in ES_UNITS:
        value += ES_UNITS[words[j]]
        j += 1
    if j == i:
        return None
    return value, j - i


def _es_number(words: list[str], i: int) -> tuple[int, int] | None:
    """A Spanish cardinal: "dos mil quinientos", "un millón", "treinta y cinco"."""
    total = 0
    j = i
    seen = False
    while j < len(words):
        if words[j] in ("millón", "millones"):
            if not seen:
                return None
            break
        if words[j] == "mil":
            group = total or 1
            total = group * 1000
            j += 1
            seen = True
            part = _es_below_thousand(words, j)
            if part:
                total += part[0]
                j += part[1]
            break
        part = _es_below_thousand(words, j)
        if not part or seen:
            break
        total = part[0]
        j += part[1]
        seen = True
        if j < len(words) and words[j] in ("millón", "millones"):
            total *= 1_000_000
            j += 1
            rest = _es_number(words, j)
            if rest and rest[0] < 1_000_000:
                total += rest[0]
                j += rest[1]
            return total, j - i
    if not seen:
        return None
    return total, j - i


def _es_rewrite(words: list[str]) -> list[str]:
    lower = [w.lower() for w in words]
    out: list[str] = []
    i = 0
    while i < len(lower):
        prev = lower[i - 1] if i else ""
        prev2 = lower[i - 2] if i > 1 else ""
        # Times: "a las tres y media", "a la una menos cuarto".
        if prev in ("las", "la") and prev2 in ("a", "de", "desde", "hasta", "sobre", "son", "es"):
            hour = _es_below_thousand(lower, i)
            if hour and 1 <= hour[0] <= 12:
                j = i + hour[1]
                minute = None
                if j + 1 < len(lower) and lower[j] == "y":
                    if lower[j + 1] in ES_MINUTES:
                        minute, j = ES_MINUTES[lower[j + 1]], j + 2
                    else:
                        m = _es_below_thousand(lower, j + 1)
                        if m and 1 <= m[0] <= 59:
                            minute, j = m[0], j + 1 + m[1]
                elif j + 1 < len(lower) and lower[j] == "menos" and lower[j + 1] == "cuarto":
                    hour = ((hour[0] - 2) % 12 + 1, hour[1])
                    minute, j = 45, j + 2
                if minute is not None:
                    out.append(f"{hour[0]}:{minute:02d}")
                    i = j
                    continue
        number = _es_number(lower, i)
        if number:
            value, used = number
            j = i + used
            # Dates: "veintidós de diciembre de dos mil veinticuatro".
            if (
                j + 1 < len(lower)
                and lower[j] == "de"
                and lower[j + 1] in ES_MONTHS
                and value <= 31
            ):
                text = f"{value} de {words[j + 1]}"
                k = j + 2
                if k + 1 < len(lower) and lower[k] == "de":
                    year = _es_number(lower, k + 1)
                    if year and 1000 <= year[0] <= 2999:
                        text += f" de {year[0]}"
                        k += 1 + year[1]
                out.append(text)
                i = k
                continue
            if j + 1 < len(lower) and lower[j] == "coma":
                frac = []
                k = j + 1
                while k < len(lower) and lower[k] in ES_UNITS and ES_UNITS[lower[k]] <= 9:
                    frac.append(str(ES_UNITS[lower[k]]))
                    k += 1
                if frac and (value >= 1 or len(frac)):
                    text = f"{value},{''.join(frac)}"
                    if k + 1 < len(lower) and lower[k] == "por" and lower[k + 1] == "ciento":
                        out.append(f"{text} %")
                        i = k + 2
                        continue
                    out.append(text)
                    i = k
                    continue
            if j + 1 < len(lower) and lower[j] == "por" and lower[j + 1] == "ciento":
                out.append(f"{value} %")
                i = j + 2
                continue
            if value >= 10 and not lower[j - 1] in ("millón", "millones"):
                out.append(str(value))
                i = j
                continue
        out.append(words[i])
        i += 1
    return out


LEADS = "\"'([«¿¡"
TAILS = ",.!?;:\"')]»"


def _split(token: str) -> tuple[str, str, str]:
    core = token.lstrip(LEADS)
    lead = token[: len(token) - len(core)]
    stripped = core.rstrip(TAILS)
    # Keep "a.m." whole: its periods are part of the word.
    if stripped.lower() in ("a.m", "p.m") and core[len(stripped) :].startswith("."):
        stripped += "."
    return lead, stripped, core[len(stripped) :]


def to_written(text: str, language: str = "en") -> str:
    """Rewrite spoken number words in a transcript as digits.

    Works on formatted text too: a number never spans a punctuation mark
    ("twenty, thirty" stays two numbers), and marks and capitals are kept.
    """
    rewrite = {"en": _en_rewrite, "es": _es_rewrite}.get(language)
    if rewrite is None:
        return text
    out: list[str] = []
    segment: list[str] = []
    lead = ""

    def flush(tail: str) -> None:
        nonlocal lead
        if segment:
            written = rewrite(segment)
            written[0] = lead + written[0]
            written[-1] += tail
            out.extend(written)
        elif lead or tail:
            out.append(lead + tail)
        segment.clear()
        lead = ""

    for token in text.split():
        token_lead, core, tail = _split(token)
        if token_lead:
            flush("")
            lead = token_lead
        if core:
            segment.append(core)
        if tail:
            flush(tail)
    flush("")
    return " ".join(out)


# ── Back to spoken form ─────────────────────────────────────────────────────

_EN_ONES = [k for k, _ in sorted(EN_UNITS.items(), key=lambda kv: kv[1])]
_EN_TENS_WORDS = {v: k for k, v in EN_TENS.items()}
_EN_ORDINAL_WORDS = {v: k for k, v in EN_ORDINALS.items()}


def _en_words(n: int) -> str:
    if n < 20:
        return _EN_ONES[n]
    if n < 100:
        tens, unit = divmod(n, 10)
        return _EN_TENS_WORDS[tens * 10] + (f" {_EN_ONES[unit]}" if unit else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return f"{_EN_ONES[hundreds]} hundred" + (f" {_en_words(rest)}" if rest else "")
    for scale, name in ((1_000_000_000, "billion"), (1_000_000, "million"), (1_000, "thousand")):
        if n >= scale:
            high, rest = divmod(n, scale)
            return f"{_en_words(high)} {name}" + (f" {_en_words(rest)}" if rest else "")
    raise ValueError(n)


def _en_year_words(n: int) -> str:
    if 2000 <= n <= 2009:
        return "two thousand" + (f" {_EN_ONES[n - 2000]}" if n > 2000 else "")
    high, low = divmod(n, 100)
    if low == 0:
        return f"{_en_words(high)} hundred"
    return f"{_en_words(high)} " + (f"oh {_EN_ONES[low]}" if low < 10 else _en_words(low))


def _en_ordinal_words(n: int) -> str:
    """Ordinal words for any positive number: 20 -> twentieth, 101 -> one hundred first."""
    if n in _EN_ORDINAL_WORDS:
        return _EN_ORDINAL_WORDS[n]
    head, low = divmod(n, 100)
    if low == 0:
        return _en_words(n) + "th"  # hundredth, thousandth, millionth
    prefix = f"{_en_words(head * 100)} " if head else ""
    if low in _EN_ORDINAL_WORDS:
        return prefix + _EN_ORDINAL_WORDS[low]
    tens, unit = divmod(low, 10)
    if unit == 0:
        return prefix + _EN_TENS_WORDS[low][:-1] + "ieth"  # twenty -> twentieth
    return prefix + f"{_EN_TENS_WORDS[tens * 10]} {_EN_ORDINAL_WORDS[unit]}"


_ES_ONES = {v: k for k, v in ES_UNITS.items() if k not in ("un", "una", "veintiún", "veintiuna")}
_ES_TENS_WORDS = {v: k for k, v in ES_TENS.items()}
_ES_HUNDREDS_WORDS = {v: k for k, v in ES_HUNDREDS.items() if not k.endswith("as") and k != "cien"}


def _es_words(n: int) -> str:
    if n < 30:
        return _ES_ONES[n]
    if n < 100:
        tens, unit = divmod(n, 10)
        return _ES_TENS_WORDS[tens * 10] + (f" y {_ES_ONES[unit]}" if unit else "")
    if n < 1000:
        if n == 100:
            return "cien"
        hundreds, rest = divmod(n, 100)
        return _ES_HUNDREDS_WORDS[hundreds * 100] + (f" {_es_words(rest)}" if rest else "")
    if n < 1_000_000:
        high, rest = divmod(n, 1000)
        head = "mil" if high == 1 else f"{_es_words(high)} mil"
        return head + (f" {_es_words(rest)}" if rest else "")
    raise ValueError(n)


EN_WRITTEN = re.compile(
    r"^(?P<dollar>\$)?(?P<int>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<dec>\d+))?"
    r"(?P<suffix>%|st|nd|rd|th)?(?P<tail>[,.!?;:]*)$"
)
EN_CLOCK = re.compile(r"^(?P<h>\d{1,2}):(?P<m>\d{2})(?P<tail>[,.!?;:]*)$")
ES_WRITTEN = re.compile(r"^(?P<int>\d+)(?:,(?P<dec>\d+))?(?P<tail>[,.!?;:]*)$")


def to_spoken(text: str, language: str = "en") -> str | None:
    """Undo to_written for one transcript, or None if a number can't be read out.

    Used when a user edits a written transcript before saving it for training:
    the speech models are trained on spoken-form text.
    """
    tokens = text.replace("\u00a0", " ").split()
    out: list[str] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if language == "es" and token.rstrip(",.!?;:") == "%":
            out.append("por ciento" + token[1:])
            i += 1
            continue
        if language == "en" and token.rstrip(",!?;:") in ("a.m.", "p.m."):
            out.append(
                f"{token[0]} m" + token.rstrip(",!?;:")[4:] + token[len(token.rstrip(",!?;:")) :]
            )
            i += 1
            continue
        if language == "en" and token in ("million", "billion") and out:
            out.append(token)
            i += 1
            continue
        if not any(c.isdigit() for c in token):
            out.append(token)
            i += 1
            continue
        if language == "es":
            clock = EN_CLOCK.match(token)
            if clock and 1 <= int(clock["h"]) <= 12 and int(clock["m"]) < 60:
                words = _es_words(int(clock["h"]))
                minute = int(clock["m"])
                if minute:
                    words += " y " + {30: "media", 15: "cuarto"}.get(minute, _es_words(minute))
                out.append(words + clock["tail"])
                i += 1
                continue
            m = ES_WRITTEN.match(token)
            if not m or int(m["int"]) >= 1_000_000:
                return None
            words = _es_words(int(m["int"]))
            if m["dec"]:
                words += " coma " + " ".join(_ES_ONES[int(d)] for d in m["dec"])
            out.append(words + m["tail"])
            i += 1
            continue
        clock = EN_CLOCK.match(token)
        if clock and 1 <= int(clock["h"]) <= 12 and int(clock["m"]) < 60:
            minute = int(clock["m"])
            words = _en_words(int(clock["h"]))
            if minute:
                words += " " + (f"oh {_EN_ONES[minute]}" if minute < 10 else _en_words(minute))
            out.append(words + clock["tail"])
            i += 1
            continue
        m = EN_WRITTEN.match(token)
        if not m:
            return None
        value = int(m["int"].replace(",", ""))
        if value >= 10**12:
            return None
        prev = tokens[i - 1].lower().strip(",") if i else ""
        suffix = m["suffix"] or ""
        if suffix in ("st", "nd", "rd", "th"):
            if m["dec"] or m["dollar"] or value >= 100 or value == 0:
                return None
            words = _en_ordinal_words(value)
        elif (
            not m["dollar"]
            and not m["dec"]
            and not suffix
            and "," not in m["int"]
            and 1100 <= value <= 2099
            and (prev in EN_YEAR_BEFORE or prev in EN_MONTHS or prev.isdigit() or prev == "")
        ):
            words = _en_year_words(value)
        else:
            words = _en_words(value)
            if m["dec"]:
                words += " point " + " ".join(_EN_ONES[int(d)] for d in m["dec"])
        if suffix == "%":
            words += " percent"
        if m["dollar"]:
            if m["dec"] and len(m["dec"]) == 2:
                words = _en_words(value) + " dollars"
                cents = int(m["dec"])
                if cents:
                    words += f" and {_en_words(cents)} cents"
            else:
                words += " dollars"
        out.append(words + m["tail"])
        i += 1
    return " ".join(out)
