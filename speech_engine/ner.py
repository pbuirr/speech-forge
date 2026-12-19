"""Protects names, numbers and URLs during translation.

Entities are replaced with placeholders (NE_0, NE_1, ...) before translation
and restored afterwards:

    "I met Anna in Berlin in 2003." -> "I met NE_0 in NE_1 in NE_2."
    -> "Conocí a NE_0 en NE_1 en NE_2." -> "Conocí a Anna en Berlin en 2003."

Rules, in priority order: URLs/emails, @handles and #hashtags, tokens with
digits, acronyms, and capitalised words that don't start a sentence. German
capitalises every noun, so for German source a plain capitalised word is
never taken as a name. Only the other rules and mixed-case words like
"iPhone" or "McDonald" apply there.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


# Patterns

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
_HANDLE_RE = re.compile(r"[@#]\w+")
_DIGIT_RE = re.compile(r"\S*\d\S*")  # any token containing a digit
_ALLCAPS_RE = re.compile(r"^[A-Z][A-Z0-9\-]{1,}$")  # ≥2 uppercase (acronym)

# Mixed case inside a word: "iPhone", "McDonald", "YouTube".
_INNER_CAPS_RE = re.compile(r"^[A-Za-z]+[A-Z][a-z]+$")

# Abbreviations whose period doesn't end a sentence.
_ABBREVIATIONS = frozenset(
    {"mr.", "mrs.", "ms.", "dr.", "st.", "prof.", "hr.", "fr.", "sr.", "jr."}
)


@dataclass
class EntityProtector:
    """
    Masks named entities with placeholders before translation,
    then restores originals in the output.

    Usage::

        ep = EntityProtector(src_lang="en")
        masked, entities = ep.mask("I met Anna in Berlin in 2003.")
        # masked   = "I met NE_0 in NE_1 in NE_2."
        # entities = ["Anna", "Berlin", "2003"]

        translated = model.translate(masked)
        # translated = "Conocí a NE_0 en NE_1 en NE_2."

        result = ep.restore(translated, entities)
        # result = "Conocí a Anna en Berlin en 2003."

        EntityProtector(src_lang="de").mask("Ich habe 2003 bei BMW in München gearbeitet")
        # ("Ich habe NE_0 bei NE_1 in München gearbeitet", ["2003", "BMW"])
    """

    src_lang: str = "?"
    placeholder_fmt: str = "NE_{i}"

    def _is_entity(self, token: str, position: int, is_sentence_start: bool) -> bool:
        """Return True if this token should be protected as a named entity."""
        # Rule 1: URL or email
        if _URL_RE.match(token) or _EMAIL_RE.match(token):
            return True

        # Rule 2: @handle or #hashtag
        if _HANDLE_RE.match(token):
            return True

        # Rule 3: contains a digit (years, phone numbers, product codes)
        if _DIGIT_RE.match(token) and not token.isdigit():
            # bare digits like "2024" are kept if >4 chars (product codes, IDs)
            # but simple "2" or "10" are not protected
            return len(token) > 4 or any(c.isalpha() for c in token)
        if token.isdigit() and len(token) >= 4:
            # 4-digit numbers are years / codes — protect them
            return True

        # Rule 4: all-caps acronym (≥ 2 uppercase letters)
        if _ALLCAPS_RE.match(token):
            return True

        # Rule 5: mixed-case words are names in any language
        if _INNER_CAPS_RE.match(token):
            return True

        # Rule 6: capitalised word not at sentence start. German nouns are all
        # capitalised, so this rule is off for German.
        if self.src_lang.split("-")[0].lower() == "de":
            return False
        if not is_sentence_start and len(token) > 1 and token[0].isupper() and token.isalpha():
            return True

        return False

    @staticmethod
    def _ends_sentence(token: str) -> bool:
        """True if the token closes a sentence, so the next word starts one."""
        stripped = token.rstrip("\"'”’)]»")
        if not stripped or stripped[-1] not in ".!?":
            return False
        return stripped.lower() not in _ABBREVIATIONS

    def mask(self, text: str) -> tuple[str, list[str]]:
        """
        Replace named entities with placeholders.

        Returns:
            (masked_text, entity_list)
            entity_list[i] is the original string for placeholder NE_i
        """
        tokens = text.split()
        entities: list[str] = []
        masked_tokens: list[str] = []
        placeholder_to_entity: dict[str, str] = {}

        for i, tok in enumerate(tokens):
            is_start = i == 0 or self._ends_sentence(tokens[i - 1])
            # Strip trailing punctuation for the check but keep it in output
            clean = tok.rstrip(".,;:!?\"'")
            suffix = tok[len(clean) :]

            if clean and self._is_entity(clean, position=i, is_sentence_start=is_start):
                # Reuse placeholder if same entity seen before
                existing = placeholder_to_entity.get(clean)
                if existing is not None:
                    masked_tokens.append(existing + suffix)
                else:
                    ph = self.placeholder_fmt.format(i=len(entities))
                    entities.append(clean)
                    placeholder_to_entity[clean] = ph
                    masked_tokens.append(ph + suffix)
            else:
                masked_tokens.append(tok)

        return " ".join(masked_tokens), entities

    def restore(self, translated: str, entities: list[str]) -> str:
        """
        Replace NE_i placeholders in the translated text with original entities.

        Handles partial restorations gracefully: if the NMT dropped a
        placeholder (e.g. it translated "NE_0" as "the NE_0 company" or
        omitted it), the remaining placeholders are still restored.
        """
        result = translated
        for i, entity in enumerate(entities):
            ph = self.placeholder_fmt.format(i=i)
            result = result.replace(ph, entity)
        return result


# Convenience function


def protect_and_translate(
    text: str,
    translate_fn,
    src_lang: str = "?",
) -> str:
    """
    Full protect → translate → restore pipeline.

    Args:
        text:         source sentence
        translate_fn: callable(str) → str — the translation function
        src_lang:     source language code (for language-specific rules)

    Returns:
        translated string with named entities restored

    Example::

        result = protect_and_translate(
            "Elon Musk founded Tesla in 2003",
            translate_fn=lambda s: model.translate(s),
            src_lang="en",
        )
    """
    ep = EntityProtector(src_lang=src_lang)
    masked, entities = ep.mask(text)
    translated = translate_fn(masked)
    return ep.restore(translated, entities)
