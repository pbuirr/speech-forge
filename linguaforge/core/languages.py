"""Language tag helpers shared by every part of the library."""

import re


def language_code(lang: str) -> str:
    """Normalize a base language code; dialect-specific resources remain future work."""
    if not isinstance(lang, str) or not re.fullmatch(r"[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*", lang):
        raise ValueError(f"Invalid language tag: {lang!r}")
    return lang.lower().split("-")[0]
