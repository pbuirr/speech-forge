"""Learner notes on formal and informal "you" (T-V distinction).

Spanish, French, German and Portuguese have more than one word for "you".
The choice depends on who is being addressed (one person or several,
familiar or formal) and, for Spanish and Portuguese, on region. These notes
explain the forms found in a text. They are rules from grammar references,
not model output, so every note has provenance "rule".

Evidence, best first: UD features on a token (Person=2, Polite=Form),
then the pronoun or possessive itself, then a small set of verb endings
that are unambiguous (Spanish -áis/-éis for vosotros). When the source is
English and the translation target is one of these languages, a note says
that English "you" hides the choice.
"""

import re

# Short notes keyed by (language, form). Examples show the verb agreement.
NOTES = {
    ("es", "tú"): "tú is the informal 'you' for one person (friends, family, children, peers). "
    "It takes second-person verb forms: tú hablas.",
    ("es", "usted"): "usted is the formal 'you' for one person. It takes third-person verb "
    "forms: usted habla. Written Ud. or Vd. for short.",
    ("es", "vos"): "vos is the informal 'you' for one person in Argentina, Uruguay and Paraguay, "
    "and is common in much of Central America. Present-tense forms differ from tú: "
    "vos hablás, vos tenés, vos sos.",
    ("es", "vosotros"): "vosotros/vosotras is the informal 'you' for several people, used mainly "
    "in Spain. Verb forms end in -áis, -éis or -ís: vosotros habláis.",
    ("es", "ustedes"): "ustedes is 'you' for several people. In Latin America it covers formal and "
    "informal groups; in Spain it is the formal plural. It takes third-person plural verb "
    "forms: ustedes hablan.",
    ("fr", "tu"): "tu is the informal 'you' for one person (friends, family, children, peers). "
    "Verbs take tu forms: tu parles.",
    ("fr", "vous"): "vous is the formal 'you' for one person and also the plural 'you', formal "
    "or not. Verbs take vous forms: vous parlez. Context decides whether one person or "
    "several are meant.",
    ("de", "du"): "du is the informal 'you' for one person. Verbs end in -st: du sprichst.",
    ("de", "ihr"): "ihr is the informal 'you' for several people: ihr sprecht. Lowercase ihr "
    "can also mean 'her' (dative) or 'her/their' (possessive), so check the context.",
    ("de", "Sie"): "Sie (capitalised) is the formal 'you', for one person or several. It uses "
    "the same verb forms as sie 'they': Sie sprechen. At the start of a sentence Sie can "
    "also be 'she' or 'they'.",
    ("pt", "tu"): "tu is the informal 'you'. In Portugal it is the usual informal form, with "
    "second-person verbs: tu falas. In parts of Brazil tu is common in speech, often with "
    "third-person verbs (tu fala), which is informal.",
    ("pt", "você"): "você is 'you' with third-person verb forms: você fala. In Brazil it is the "
    "everyday neutral 'you'. In Portugal it can sound distant; o senhor / a senhora is the "
    "polite form there.",
    ("pt", "vocês"): "vocês is the plural 'you' in Brazil and Portugal, with third-person plural "
    "verbs: vocês falam.",
    ("pt", "o senhor"): "o senhor / a senhora is a formal 'you' (literally 'sir' / 'madam') with "
    "third-person verbs: o senhor fala. It can also just mean 'the gentleman' / 'the lady'.",
}

ENGLISH_YOU = {
    "es": "English 'you' has one form. Spanish chooses between tú or usted (one person; vos in "
    "some regions) and vosotros or ustedes (several people). The translation picks one "
    "without knowing who you are talking to.",
    "fr": "English 'you' has one form. French chooses between tu (one person you know well) and "
    "vous (formal, or more than one person). The translation picks one without knowing "
    "who you are talking to.",
    "de": "English 'you' has one form. German chooses between du (one person, informal), ihr "
    "(several people, informal) and Sie (formal). The translation picks one without "
    "knowing who you are talking to.",
    "pt": "English 'you' has one form. Portuguese chooses between tu, você and o senhor / a "
    "senhora, and usage differs between Brazil and Portugal. The translation picks one "
    "without knowing who you are talking to.",
}

# Lowercased surface form -> note key, per language.
PRONOUN_CUES = {
    "es": {
        "tú": "tú",
        "te": "tú",
        "ti": "tú",
        "contigo": "tú",
        "tu": "tú",
        "tus": "tú",
        "usted": "usted",
        "ud": "usted",
        "vd": "usted",
        "vos": "vos",
        "vosotros": "vosotros",
        "vosotras": "vosotros",
        "os": "vosotros",
        "vuestro": "vosotros",
        "vuestra": "vosotros",
        "vuestros": "vosotros",
        "vuestras": "vosotros",
        "ustedes": "ustedes",
        "uds": "ustedes",
        "vds": "ustedes",
    },
    "fr": {
        "tu": "tu",
        "toi": "tu",
        "te": "tu",
        "ton": "tu",
        "ta": "tu",
        "tes": "tu",
        "vous": "vous",
        "votre": "vous",
        "vos": "vous",
    },
    "de": {
        "du": "du",
        "dich": "du",
        "dir": "du",
        "dein": "du",
        "deine": "du",
        "deinen": "du",
        "deinem": "du",
        "deiner": "du",
        "euch": "ihr",
        "euer": "ihr",
        "eure": "ihr",
        "euren": "ihr",
        "eurem": "ihr",
        "ihr": "ihr",
    },
    "pt": {
        "tu": "tu",
        "te": "tu",
        "ti": "tu",
        "contigo": "tu",
        "teu": "tu",
        "tua": "tu",
        "teus": "tu",
        "tuas": "tu",
        "você": "você",
        "vocês": "vocês",
    },
}

# German formal forms count only when capitalised; "sie" is she/they.
GERMAN_FORMAL = {"Sie", "Ihnen", "Ihr", "Ihre", "Ihren", "Ihrem", "Ihrer", "Ihres"}
SPANISH_VOSOTROS_VERB = re.compile(r"^\w+(?:áis|éis)$")
ENGLISH_YOU_FORMS = {"you", "your", "yours", "yourself", "yourselves", "y'all"}


def _feature_key(lang, features):
    """Note key from UD features, or None."""
    if not features or features.get("Person") != "2" and features.get("Polite") != "Form":
        return None
    plural = features.get("Number") == "Plur"
    formal = features.get("Polite") == "Form"
    if lang == "es":
        if formal:
            return "ustedes" if plural else "usted"
        return "vosotros" if plural else "tú"
    if lang == "fr":
        return "vous" if formal or plural else "tu"
    if lang == "de":
        if formal:
            return "Sie"
        return "ihr" if plural else "du"
    if lang == "pt":
        if formal:
            return "vocês" if plural else "você"
        return None if plural else "tu"
    return None


def _token_key(lang, token, index, tokens):
    """(note key, evidence) for one token, or (None, None)."""
    surface = token.get("surface", "")
    lower = surface.lower().rstrip(".")
    key = _feature_key(lang, token.get("ud_features"))
    if key:
        return key, "ud_features"
    if lang == "de" and surface in GERMAN_FORMAL:
        sentence_start = index == 0 or tokens[index - 1].get("surface") in {".", "!", "?", ":"}
        # Capitalised Ihr/Ihre at the start of a sentence may be "her" or
        # informal plural "Ihr seid", so only Sie is trusted there.
        if surface == "Sie" or not sentence_start:
            return "Sie", "pronoun"
    if lang == "pt" and lower in {"senhor", "senhora"} and index:
        if tokens[index - 1].get("surface", "").lower() in {"o", "a"}:
            return "o senhor", "pronoun"
    key = PRONOUN_CUES.get(lang, {}).get(lower)
    if key:
        return key, "pronoun"
    if lang == "es" and SPANISH_VOSOTROS_VERB.match(lower):
        return "vosotros", "verb_ending"
    return None, None


def register_notes(tokens, lang, target_lang=None):
    """Formal/informal 'you' notes for analysed tokens.

    tokens: token dicts with "surface" and optionally "ud_features", "pos"
    and "span" (as in the analysis payload). lang: the analysis language.
    target_lang: translation target, used for the English 'you' note.
    """
    base = (lang or "").split("-")[0].lower()
    target = (target_lang or "").split("-")[0].lower()
    notes = []
    if base in PRONOUN_CUES:
        found = {}
        for index, token in enumerate(tokens):
            key, evidence = _token_key(base, token, index, tokens)
            if not key:
                continue
            entry = found.setdefault(
                key,
                {
                    "form": key,
                    "language": base,
                    "note": NOTES[(base, key)],
                    "surfaces": [],
                    "token_indices": [],
                    "evidence": [],
                    "provenance": "rule",
                },
            )
            entry["token_indices"].append(index)
            if token.get("surface") not in entry["surfaces"]:
                entry["surfaces"].append(token.get("surface"))
            if evidence not in entry["evidence"]:
                entry["evidence"].append(evidence)
        notes.extend(found.values())
    elif base == "en" and target in ENGLISH_YOU:
        indices = [
            i
            for i, token in enumerate(tokens)
            if token.get("surface", "").lower() in ENGLISH_YOU_FORMS
        ]
        if indices:
            notes.append(
                {
                    "form": "you",
                    "language": "en",
                    "target_language": target,
                    "note": ENGLISH_YOU[target],
                    "surfaces": sorted({tokens[i]["surface"] for i in indices}),
                    "token_indices": indices,
                    "evidence": ["pronoun"],
                    "provenance": "rule",
                }
            )
    return {
        "notes": notes,
        "method": "rule",
        "note": "Grammar-reference rules about formal and informal 'you'. They describe the "
        "forms in the text; they can't tell how well the speakers know each other.",
    }
