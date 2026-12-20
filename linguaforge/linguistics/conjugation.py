"""Spanish verb conjugation tables for the learning features.

Covers eight simple tenses, the affirmative imperative and three compound
tenses, in six persons. Verbs in the built-in list (see known_verbs()) have
checked tables: regular verbs, verbs with spelling changes, common
stem-changing verbs and hand-written irregular verbs. The imperfect
subjunctive, the imperative and the compound tenses are built from the
checked forms by rules that have no exceptions among these verbs, plus the
eight irregular tú imperatives (di, haz, ve, pon, sal, sé, ten, ven).

Other -ar/-er/-ir words get a predicted table. If the learned inflection
model (inflection.py, trained on UniMorph by
scripts/analysis/train_inflection.py) is present, it predicts every cell
with a probability. Otherwise the regular endings and the spelling rules
that follow from the infinitive alone are used, which cannot know stem
changes, written accents or irregular forms. Predicted tables say so in
verb_class and notes, and the built-in list always wins over the model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

#  Data structures

# usted and ustedes take third-person verb forms.
PERSONS = ["yo", "tú", "él/ella/usted", "nosotros", "vosotros", "ellos/ellas/ustedes"]
EN_PERSONS = ["I", "you", "he/she, you (formal)", "we", "you all (Spain)", "they, you all"]
PERSON_NOTES = {
    "usted": "usted and ustedes are 'you' (formal, and plural in Latin America); "
    "they use the third-person forms.",
    "vosotros": "vosotros is used mainly in Spain. Latin America uses ustedes for 'you all'.",
}

TENSE_NAMES = {
    "present": "Present (Presente)",
    "preterite": "Past – preterite (Pretérito indefinido / pretérito perfecto simple)",
    "imperfect": "Past – imperfect (Pretérito imperfecto)",
    "future": "Future (Futuro simple)",
    "conditional": "Conditional (Condicional)",
    "subjunctive": "Present subjunctive (Subjuntivo presente)",
    "imperfect_subjunctive": "Imperfect subjunctive, -ra (Pretérito imperfecto de subjuntivo)",
    "imperfect_subjunctive_se": "Imperfect subjunctive, -se form",
    "imperative": "Imperative, affirmative (Imperativo)",
    "present_perfect": "Present perfect (Pretérito perfecto compuesto)",
    "pluperfect": "Pluperfect (Pretérito pluscuamperfecto)",
    "future_perfect": "Future perfect (Futuro compuesto)",
}

TENSE_NOTES = {
    "preterite": "Pretérito indefinido is the traditional name; the RAE grammar calls "
    "it pretérito perfecto simple.",
    "imperfect_subjunctive_se": "The -se forms mean the same as the -ra forms and are "
    "more common in writing and in Spain.",
    "imperative": "There is no yo form. Negative commands use the present subjunctive: "
    "no hables, no hable, no habléis, no hablen.",
    "present_perfect": "haber + past participle; the participle does not change.",
}

# Order used by the app. The first six are the original tenses.
TENSE_ORDER = list(TENSE_NAMES)

PREDICTED_LABEL = "predicted (not in the verified list)"


@dataclass
class ConjugationTable:
    infinitive: str
    english: str
    gerund_es: str
    gerund_en: str
    participle_es: str
    participle_en: str
    tenses: dict[str, list[str]]  # tense -> [6 forms]; "" where a person has no form
    is_regular: bool
    verb_class: str  # "-ar", "-er", "-ir", "stem-changing", "irregular", or a predicted label
    notes: list[str] = field(default_factory=list)
    predicted: bool = False
    # Learned-model tables only: overall confidence, per-cell probabilities
    # (None where the form is derived or absent) and the cells below threshold.
    confidence: float | None = None
    cell_confidence: dict[str, list[float | None]] | None = None
    low_confidence: list[tuple[str, int]] = field(default_factory=list)
    confidence_threshold: float | None = None


#  Built-in verb table  (infinitive -> conjugation data)

# Each entry: (en_inf, gerund_es, gerund_en, participle_es, participle_en,
#              {tense: [6 forms]}, is_regular, notes)
_VERB_DB: dict[str, tuple] = {}
# Class shown for generated entries. Hand-written entries default to "irregular".
_VERB_CLASS: dict[str, str] = {}


def _irr(en, ger_es, ger_en, part_es, part_en, tenses, notes=""):
    return (en, ger_es, ger_en, part_es, part_en, tenses, False, [notes] if notes else [])


#  Pattern generator

_ENDINGS = {
    "ar": {
        "present": ["o", "as", "a", "amos", "áis", "an"],
        "preterite": ["é", "aste", "ó", "amos", "asteis", "aron"],
        "imperfect": ["aba", "abas", "aba", "ábamos", "abais", "aban"],
        "subjunctive": ["e", "es", "e", "emos", "éis", "en"],
        "gerund": "ando",
        "participle": "ado",
    },
    "er": {
        "present": ["o", "es", "e", "emos", "éis", "en"],
        "preterite": ["í", "iste", "ió", "imos", "isteis", "ieron"],
        "imperfect": ["ía", "ías", "ía", "íamos", "íais", "ían"],
        "subjunctive": ["a", "as", "a", "amos", "áis", "an"],
        "gerund": "iendo",
        "participle": "ido",
    },
    "ir": {
        "present": ["o", "es", "e", "imos", "ís", "en"],
        "preterite": ["í", "iste", "ió", "imos", "isteis", "ieron"],
        "imperfect": ["ía", "ías", "ía", "íamos", "íais", "ían"],
        "subjunctive": ["a", "as", "a", "amos", "áis", "an"],
        "gerund": "iendo",
        "participle": "ido",
    },
}
_FUTURE = ["é", "ás", "á", "emos", "éis", "án"]
_CONDITIONAL = ["ía", "ías", "ía", "íamos", "íais", "ían"]
_STRONG = {0, 1, 2, 5}  # persons that take the stressed stem in the present
_VOWELS = "aeiouáéíóú"
_ACCENT = {"i": "í", "u": "ú"}


def _change_last(stem: str, old: str, new: str) -> str:
    i = stem.rfind(old)
    return stem if i < 0 else stem[:i] + new + stem[i + 1 :]


def _strong_stem(stem: str, change: str | None) -> str:
    if change == "ie":
        return _change_last(stem, "e", "ie")
    if change == "ue":
        # jugar is the one u->ue verb
        return _change_last(stem, "o", "ue") if "o" in stem else _change_last(stem, "u", "ue")
    if change == "i":
        return _change_last(stem, "e", "i")
    if change == "accent":  # enviar -> envío, continuar -> continúo, reunir -> reúno
        for i in range(len(stem) - 1, -1, -1):
            if stem[i] in _ACCENT:
                return stem[:i] + _ACCENT[stem[i]] + stem[i + 1 :]
    return stem


def _weak_stem(stem: str, change: str | None) -> str:
    """Raised stem used by -ir stem changers (sintió, durmiendo, pidamos)."""
    if change in ("ie", "i"):
        return _change_last(stem, "e", "i")
    if change == "ue":
        return _change_last(stem, "o", "u")
    return stem


def _join(stem: str, ending: str, inf: str) -> str:
    """Attach an ending and apply the spelling rules that keep the stem sound."""
    first = ending[:1]
    front = first in ("e", "é")
    back = first in ("a", "o", "á", "ó")
    cls = inf[-2:]
    if cls == "ar" and front:
        if inf.endswith("guar"):
            return stem[:-2] + "gü" + ending
        if stem.endswith("c"):
            return stem[:-1] + "qu" + ending
        if stem.endswith("g"):
            return stem + "u" + ending
        if stem.endswith("z"):
            return stem[:-1] + "c" + ending
    if cls in ("er", "ir") and back:
        if stem.endswith("gu") and inf.endswith("guir"):
            return stem[:-1] + ending
        if stem.endswith("qu") and inf.endswith("quir"):
            return stem[:-2] + "c" + ending
        if stem.endswith("g"):
            return stem[:-1] + "j" + ending
        if stem.endswith("c"):
            before = stem[-2:-1]
            return stem[:-1] + ("zc" if before and before in _VOWELS else "z") + ending
    return stem + ending


def _uir(inf: str) -> bool:
    return inf.endswith("uir") and not inf.endswith(("guir", "quir"))


def _vowel_stem(inf: str) -> bool:
    """leer, creer, poseer: stem ends in a vowel other than u."""
    return inf[-2:] in ("er", "ir") and len(inf) > 2 and inf[-3] in "aeo"


def _generate(inf: str, change: str | None = None) -> dict:
    """Build forms for a verb from its infinitive and (optional) stem change."""
    cls = inf[-2:]
    stem = inf[:-2]
    end = _ENDINGS[cls]
    strong = _strong_stem(stem, change)
    weak = _weak_stem(stem, change) if cls == "ir" else stem
    uir = _uir(inf)
    vowel = _vowel_stem(inf)

    def form(s: str, e: str) -> str:
        if uir and e[:1] in ("a", "o", "e", "á", "é", "ó"):
            return s + "y" + e  # huyo, construye, huya
        if (uir or vowel) and e in ("ió", "ieron", "iendo"):
            return s + "y" + e[1:]  # leyó, construyeron, leyendo
        if vowel and e in ("iste", "imos", "isteis", "ido"):
            return s + "í" + e[1:]  # leíste, leímos, leído
        return _join(s, e, inf)

    tenses: dict[str, list[str]] = {}
    tenses["present"] = [
        form(strong if i in _STRONG else stem, e) for i, e in enumerate(end["present"])
    ]
    pret = []
    for i, e in enumerate(end["preterite"]):
        s = weak if i in (2, 5) else stem
        pret.append(form(s, e))
    if inf.endswith("ducir"):  # conducir -> conduje, condujo, condujeron
        js = stem[:-1] + "j"
        pret = [js + e for e in ("e", "iste", "o", "imos", "isteis", "eron")]
    tenses["preterite"] = pret
    tenses["imperfect"] = [form(stem, e) for e in end["imperfect"]]
    tenses["future"] = [inf + e for e in _FUTURE]
    tenses["conditional"] = [inf + e for e in _CONDITIONAL]
    tenses["subjunctive"] = [
        form(strong if i in _STRONG else weak, e) for i, e in enumerate(end["subjunctive"])
    ]
    return {
        "tenses": tenses,
        "gerund": form(weak, end["gerund"]),
        "participle": form(stem, end["participle"]),
    }


_CHANGE_NAMES = {"ie": "e→ie", "ue": "o→ue", "i": "e→i", "accent": "written accent"}


def _add(
    inf: str,
    en: str,
    ger_en: str,
    part_en: str,
    change: str | None = None,
    note: str = "",
    participle: str | None = None,
    patch: dict[str, list[str]] | None = None,
) -> None:
    g = _generate(inf, change)
    tenses = g["tenses"]
    for tense, forms in (patch or {}).items():
        tenses[tense] = list(forms)
    regular = change is None and not patch and participle is None
    notes = [note] if note else []
    if change in ("ie", "ue", "i"):
        if inf == "jugar":
            label = "u→ue"
        else:
            label = _CHANGE_NAMES[change]
        _VERB_CLASS[inf] = f"stem-changing ({label})"
        if not note:
            where = "present and present subjunctive, except nosotros/vosotros"
            if inf.endswith("ir"):
                weak = "e→i" if change in ("ie", "i") else "o→u"
                where += f"; {weak} in the 3rd-person preterite, the gerund and nosotros/vosotros subjunctive"
            notes.append(f"Stem change {label} in the {where}")
    elif change == "accent":
        _VERB_CLASS[inf] = f"-{inf[-2:]} with written accent"
    elif participle is not None and not patch:
        _VERB_CLASS[inf] = f"-{inf[-2:]}, irregular participle"
    elif not regular:
        _VERB_CLASS[inf] = "irregular"
    else:
        _VERB_CLASS[inf] = "-" + inf[-2:]
    _VERB_DB[inf] = (
        en,
        g["gerund"],
        ger_en,
        participle or g["participle"],
        part_en,
        tenses,
        regular,
        notes,
    )


#  Regular verbs (some with spelling changes that follow from the infinitive)

for _inf, _en, _ger, _part in [
    ("hablar", "speak", "speaking", "spoken"),
    ("escuchar", "listen", "listening", "listened"),
    ("trabajar", "work", "working", "worked"),
    ("estudiar", "study", "studying", "studied"),
    ("comprar", "buy", "buying", "bought"),
    ("cocinar", "cook", "cooking", "cooked"),
    ("caminar", "walk", "walking", "walked"),
    ("llamar", "call", "calling", "called"),
    ("preguntar", "ask", "asking", "asked"),
    ("explicar", "explain", "explaining", "explained"),
    ("necesitar", "need", "needing", "needed"),
    ("usar", "use", "using", "used"),
    ("terminar", "finish", "finishing", "finished"),
    ("ayudar", "help", "helping", "helped"),
    ("llegar", "arrive", "arriving", "arrived"),
    ("entrar", "enter", "entering", "entered"),
    ("esperar", "wait/hope", "waiting", "waited"),
    ("visitar", "visit", "visiting", "visited"),
    ("contestar", "answer", "answering", "answered"),
    ("preparar", "prepare", "preparing", "prepared"),
    ("guardar", "keep/save", "keeping", "kept"),
    ("diseñar", "design", "designing", "designed"),
    ("pagar", "pay", "paying", "paid"),
    ("ganar", "earn/win", "earning", "earned"),
    ("descansar", "rest", "resting", "rested"),
    ("olvidar", "forget", "forgetting", "forgotten"),
    ("pasar", "pass/spend", "passing", "passed"),
    ("quedar", "stay/remain", "staying", "stayed"),
    ("mejorar", "improve", "improving", "improved"),
    ("practicar", "practice", "practicing", "practiced"),
    ("aceptar", "accept", "accepting", "accepted"),
    ("cambiar", "change", "changing", "changed"),
    ("buscar", "look for", "looking for", "looked for"),
    ("tocar", "touch/play", "touching", "touched"),
    ("sacar", "take out", "taking out", "taken out"),
    ("organizar", "organize", "organizing", "organized"),
    ("realizar", "carry out", "carrying out", "carried out"),
    ("averiguar", "find out", "finding out", "found out"),
    ("vender", "sell", "selling", "sold"),
    ("comer", "eat", "eating", "eaten"),
    ("beber", "drink", "drinking", "drunk"),
    ("correr", "run", "running", "run"),
    ("aprender", "learn", "learning", "learned"),
    ("comprender", "understand", "understanding", "understood"),
    ("leer", "read", "reading", "read"),
    ("creer", "believe", "believing", "believed"),
    ("coger", "take/catch", "taking", "taken"),
    ("escoger", "choose", "choosing", "chosen"),
    ("proteger", "protect", "protecting", "protected"),
    ("vencer", "defeat", "defeating", "defeated"),
    ("conocer", "know (be familiar with)", "knowing", "known"),
    ("parecer", "seem", "seeming", "seemed"),
    ("ofrecer", "offer", "offering", "offered"),
    ("crecer", "grow", "growing", "grown"),
    ("vivir", "live", "living", "lived"),
    ("subir", "go up", "going up", "gone up"),
    ("recibir", "receive", "receiving", "received"),
    ("decidir", "decide", "deciding", "decided"),
    ("compartir", "share", "sharing", "shared"),
    ("dirigir", "direct", "directing", "directed"),
    ("construir", "build", "building", "built"),
    ("incluir", "include", "including", "included"),
    ("destruir", "destroy", "destroying", "destroyed"),
    ("conducir", "drive", "driving", "driven"),
    ("traducir", "translate", "translating", "translated"),
    ("producir", "produce", "producing", "produced"),
]:
    _add(_inf, _en, _ger, _part)

# Regular stems with an irregular participle only
_add("escribir", "write", "writing", "written", participle="escrito")
_add("abrir", "open", "opening", "opened", participle="abierto")
_add("cubrir", "cover", "covering", "covered", participle="cubierto")
_add("romper", "break", "breaking", "broken", participle="roto")
# -ducir verbs are irregular in the preterite
for _inf in ("conducir", "traducir", "producir"):
    _VERB_CLASS[_inf] = "irregular preterite (-ducir)"
    _VERB_DB[_inf] = _VERB_DB[_inf][:6] + (False, ["Preterite uses -duj-: conduje, condujo"])

# Written accent on the stem vowel in the stressed forms
_add("enviar", "send", "sending", "sent", change="accent")
_add("continuar", "continue", "continuing", "continued", change="accent")
_add("reunir", "gather", "gathering", "gathered", change="accent")

#  Common stem-changing verbs (the change is a property of each verb)

for _inf, _change, _en, _ger, _part in [
    ("empezar", "ie", "start", "starting", "started"),
    ("comenzar", "ie", "begin", "beginning", "begun"),
    ("despertar", "ie", "wake up", "waking up", "woken up"),
    ("sentar", "ie", "seat", "seating", "seated"),
    ("entender", "ie", "understand", "understanding", "understood"),
    ("querer", "ie", "want", "wanting", "wanted"),
    ("sentir", "ie", "feel", "feeling", "felt"),
    ("preferir", "ie", "prefer", "preferring", "preferred"),
    ("mentir", "ie", "lie", "lying", "lied"),
    ("divertir", "ie", "amuse", "amusing", "amused"),
    ("contar", "ue", "count/tell", "counting", "counted"),
    ("recordar", "ue", "remember", "remembering", "remembered"),
    ("mostrar", "ue", "show", "showing", "shown"),
    ("costar", "ue", "cost", "costing", "cost"),
    ("almorzar", "ue", "have lunch", "having lunch", "had lunch"),
    ("probar", "ue", "try/taste", "trying", "tried"),
    ("soñar", "ue", "dream", "dreaming", "dreamed"),
    ("volar", "ue", "fly", "flying", "flown"),
    ("jugar", "ue", "play", "playing", "played"),
    ("mover", "ue", "move", "moving", "moved"),
    ("llover", "ue", "rain", "raining", "rained"),
    ("servir", "i", "serve", "serving", "served"),
    ("repetir", "i", "repeat", "repeating", "repeated"),
    ("vestir", "i", "dress", "dressing", "dressed"),
    ("medir", "i", "measure", "measuring", "measured"),
    ("elegir", "i", "choose", "choosing", "chosen"),
    ("corregir", "i", "correct", "correcting", "corrected"),
]:
    if _inf != "querer":  # querer is hand-written below (irregular preterite and future)
        _add(_inf, _en, _ger, _part, change=_change)

_add("morir", "die", "dying", "died", change="ue", participle="muerto")
_add("devolver", "give back", "giving back", "given back", change="ue", participle="devuelto")
_add("resolver", "solve", "solving", "solved", change="ue", participle="resuelto")
_add(
    "huir",
    "flee",
    "fleeing",
    "fled",
    patch={
        "present": ["huyo", "huyes", "huye", "huimos", "huis", "huyen"],
        "preterite": ["hui", "huiste", "huyó", "huimos", "huisteis", "huyeron"],
    },
    note="Adds y before a, e, o (huyo, huyó); hui and huis have no written accent",
)
_VERB_CLASS["huir"] = "-ir with y (like construir)"

# Highly irregular verbs (hand-coded)
_VERB_DB["ser"] = _irr(
    "be",
    "siendo",
    "being",
    "sido",
    "been",
    {
        "present": ["soy", "eres", "es", "somos", "sois", "son"],
        "preterite": ["fui", "fuiste", "fue", "fuimos", "fuisteis", "fueron"],
        "imperfect": ["era", "eras", "era", "éramos", "erais", "eran"],
        "future": ["seré", "serás", "será", "seremos", "seréis", "serán"],
        "conditional": ["sería", "serías", "sería", "seríamos", "seríais", "serían"],
        "subjunctive": ["sea", "seas", "sea", "seamos", "seáis", "sean"],
    },
    "Ser (permanent qualities) vs estar (temporary states)",
)

_VERB_DB["estar"] = _irr(
    "be",
    "estando",
    "being",
    "estado",
    "been",
    {
        "present": ["estoy", "estás", "está", "estamos", "estáis", "están"],
        "preterite": ["estuve", "estuviste", "estuvo", "estuvimos", "estuvisteis", "estuvieron"],
        "imperfect": ["estaba", "estabas", "estaba", "estábamos", "estabais", "estaban"],
        "future": ["estaré", "estarás", "estará", "estaremos", "estaréis", "estarán"],
        "conditional": ["estaría", "estarías", "estaría", "estaríamos", "estaríais", "estarían"],
        "subjunctive": ["esté", "estés", "esté", "estemos", "estéis", "estén"],
    },
    "Estar (temporary states/location) vs ser (permanent qualities)",
)

_VERB_DB["tener"] = _irr(
    "have",
    "teniendo",
    "having",
    "tenido",
    "had",
    {
        "present": ["tengo", "tienes", "tiene", "tenemos", "tenéis", "tienen"],
        "preterite": ["tuve", "tuviste", "tuvo", "tuvimos", "tuvisteis", "tuvieron"],
        "imperfect": ["tenía", "tenías", "tenía", "teníamos", "teníais", "tenían"],
        "future": ["tendré", "tendrás", "tendrá", "tendremos", "tendréis", "tendrán"],
        "conditional": ["tendría", "tendrías", "tendría", "tendríamos", "tendríais", "tendrían"],
        "subjunctive": ["tenga", "tengas", "tenga", "tengamos", "tengáis", "tengan"],
    },
)

_VERB_DB["ir"] = _irr(
    "go",
    "yendo",
    "going",
    "ido",
    "gone",
    {
        "present": ["voy", "vas", "va", "vamos", "vais", "van"],
        "preterite": ["fui", "fuiste", "fue", "fuimos", "fuisteis", "fueron"],
        "imperfect": ["iba", "ibas", "iba", "íbamos", "ibais", "iban"],
        "future": ["iré", "irás", "irá", "iremos", "iréis", "irán"],
        "conditional": ["iría", "irías", "iría", "iríamos", "iríais", "irían"],
        "subjunctive": ["vaya", "vayas", "vaya", "vayamos", "vayáis", "vayan"],
    },
    "Ir + a + infinitive = near future (voy a comer = I'm going to eat)",
)

_VERB_DB["hacer"] = _irr(
    "do/make",
    "haciendo",
    "doing/making",
    "hecho",
    "done/made",
    {
        "present": ["hago", "haces", "hace", "hacemos", "hacéis", "hacen"],
        "preterite": ["hice", "hiciste", "hizo", "hicimos", "hicisteis", "hicieron"],
        "imperfect": ["hacía", "hacías", "hacía", "hacíamos", "hacíais", "hacían"],
        "future": ["haré", "harás", "hará", "haremos", "haréis", "harán"],
        "conditional": ["haría", "harías", "haría", "haríamos", "haríais", "harían"],
        "subjunctive": ["haga", "hagas", "haga", "hagamos", "hagáis", "hagan"],
    },
)

_VERB_DB["poder"] = _irr(
    "can/be able to",
    "pudiendo",
    "being able to",
    "podido",
    "been able to",
    {
        "present": ["puedo", "puedes", "puede", "podemos", "podéis", "pueden"],
        "preterite": ["pude", "pudiste", "pudo", "pudimos", "pudisteis", "pudieron"],
        "imperfect": ["podía", "podías", "podía", "podíamos", "podíais", "podían"],
        "future": ["podré", "podrás", "podrá", "podremos", "podréis", "podrán"],
        "conditional": ["podría", "podrías", "podría", "podríamos", "podríais", "podrían"],
        "subjunctive": ["pueda", "puedas", "pueda", "podamos", "podáis", "puedan"],
    },
    "Stem change o→ue in present (except nosotros/vosotros)",
)

_VERB_DB["querer"] = _irr(
    "want/love",
    "queriendo",
    "wanting/loving",
    "querido",
    "wanted/loved",
    {
        "present": ["quiero", "quieres", "quiere", "queremos", "queréis", "quieren"],
        "preterite": ["quise", "quisiste", "quiso", "quisimos", "quisisteis", "quisieron"],
        "imperfect": ["quería", "querías", "quería", "queríamos", "queríais", "querían"],
        "future": ["querré", "querrás", "querrá", "querremos", "querréis", "querrán"],
        "conditional": ["querría", "querrías", "querría", "querríamos", "querríais", "querrían"],
        "subjunctive": ["quiera", "quieras", "quiera", "queramos", "queráis", "quieran"],
    },
)

_VERB_DB["saber"] = _irr(
    "know",
    "sabiendo",
    "knowing",
    "sabido",
    "known",
    {
        "present": ["sé", "sabes", "sabe", "sabemos", "sabéis", "saben"],
        "preterite": ["supe", "supiste", "supo", "supimos", "supisteis", "supieron"],
        "imperfect": ["sabía", "sabías", "sabía", "sabíamos", "sabíais", "sabían"],
        "future": ["sabré", "sabrás", "sabrá", "sabremos", "sabréis", "sabrán"],
        "conditional": ["sabría", "sabrías", "sabría", "sabríamos", "sabríais", "sabrían"],
        "subjunctive": ["sepa", "sepas", "sepa", "sepamos", "sepáis", "sepan"],
    },
)

_VERB_DB["venir"] = _irr(
    "come",
    "viniendo",
    "coming",
    "venido",
    "come",
    {
        "present": ["vengo", "vienes", "viene", "venimos", "venís", "vienen"],
        "preterite": ["vine", "viniste", "vino", "vinimos", "vinisteis", "vinieron"],
        "imperfect": ["venía", "venías", "venía", "veníamos", "veníais", "venían"],
        "future": ["vendré", "vendrás", "vendrá", "vendremos", "vendréis", "vendrán"],
        "conditional": ["vendría", "vendrías", "vendría", "vendríamos", "vendríais", "vendrían"],
        "subjunctive": ["venga", "vengas", "venga", "vengamos", "vengáis", "vengan"],
    },
)

_VERB_DB["ver"] = _irr(
    "see",
    "viendo",
    "seeing",
    "visto",
    "seen",
    {
        "present": ["veo", "ves", "ve", "vemos", "veis", "ven"],
        "preterite": ["vi", "viste", "vio", "vimos", "visteis", "vieron"],
        "imperfect": ["veía", "veías", "veía", "veíamos", "veíais", "veían"],
        "future": ["veré", "verás", "verá", "veremos", "veréis", "verán"],
        "conditional": ["vería", "verías", "vería", "veríamos", "veríais", "verían"],
        "subjunctive": ["vea", "veas", "vea", "veamos", "veáis", "vean"],
    },
)

_VERB_DB["dar"] = _irr(
    "give",
    "dando",
    "giving",
    "dado",
    "given",
    {
        "present": ["doy", "das", "da", "damos", "dais", "dan"],
        "preterite": ["di", "diste", "dio", "dimos", "disteis", "dieron"],
        "imperfect": ["daba", "dabas", "daba", "dábamos", "dabais", "daban"],
        "future": ["daré", "darás", "dará", "daremos", "daréis", "darán"],
        "conditional": ["daría", "darías", "daría", "daríamos", "daríais", "darían"],
        "subjunctive": ["dé", "des", "dé", "demos", "deis", "den"],
    },
)

_VERB_DB["decir"] = _irr(
    "say/tell",
    "diciendo",
    "saying/telling",
    "dicho",
    "said/told",
    {
        "present": ["digo", "dices", "dice", "decimos", "decís", "dicen"],
        "preterite": ["dije", "dijiste", "dijo", "dijimos", "dijisteis", "dijeron"],
        "imperfect": ["decía", "decías", "decía", "decíamos", "decíais", "decían"],
        "future": ["diré", "dirás", "dirá", "diremos", "diréis", "dirán"],
        "conditional": ["diría", "dirías", "diría", "diríamos", "diríais", "dirían"],
        "subjunctive": ["diga", "digas", "diga", "digamos", "digáis", "digan"],
    },
)

_VERB_DB["salir"] = _irr(
    "leave/go out",
    "saliendo",
    "leaving",
    "salido",
    "left",
    {
        "present": ["salgo", "sales", "sale", "salimos", "salís", "salen"],
        "preterite": ["salí", "saliste", "salió", "salimos", "salisteis", "salieron"],
        "imperfect": ["salía", "salías", "salía", "salíamos", "salíais", "salían"],
        "future": ["saldré", "saldrás", "saldrá", "saldremos", "saldréis", "saldrán"],
        "conditional": ["saldría", "saldrías", "saldría", "saldríamos", "saldríais", "saldrían"],
        "subjunctive": ["salga", "salgas", "salga", "salgamos", "salgáis", "salgan"],
    },
)

_VERB_DB["poner"] = _irr(
    "put/place",
    "poniendo",
    "putting",
    "puesto",
    "put",
    {
        "present": ["pongo", "pones", "pone", "ponemos", "ponéis", "ponen"],
        "preterite": ["puse", "pusiste", "puso", "pusimos", "pusisteis", "pusieron"],
        "imperfect": ["ponía", "ponías", "ponía", "poníamos", "poníais", "ponían"],
        "future": ["pondré", "pondrás", "pondrá", "pondremos", "pondréis", "pondrán"],
        "conditional": ["pondría", "pondrías", "pondría", "pondríamos", "pondríais", "pondrían"],
        "subjunctive": ["ponga", "pongas", "ponga", "pongamos", "pongáis", "pongan"],
    },
)

_VERB_DB["dormir"] = _irr(
    "sleep",
    "durmiendo",
    "sleeping",
    "dormido",
    "slept",
    {
        "present": ["duermo", "duermes", "duerme", "dormimos", "dormís", "duermen"],
        "preterite": ["dormí", "dormiste", "durmió", "dormimos", "dormisteis", "durmieron"],
        "imperfect": ["dormía", "dormías", "dormía", "dormíamos", "dormíais", "dormían"],
        "future": ["dormiré", "dormirás", "dormirá", "dormiremos", "dormiréis", "dormirán"],
        "conditional": [
            "dormiría",
            "dormirías",
            "dormiría",
            "dormiríamos",
            "dormiríais",
            "dormirían",
        ],
        "subjunctive": ["duerma", "duermas", "duerma", "durmamos", "durmáis", "duerman"],
    },
    "Stem change o→ue in present (except nosotros/vosotros), o→u in preterite 3rd person",
)

_VERB_DB["pedir"] = _irr(
    "ask for/request",
    "pidiendo",
    "asking for",
    "pedido",
    "asked for",
    {
        "present": ["pido", "pides", "pide", "pedimos", "pedís", "piden"],
        "preterite": ["pedí", "pediste", "pidió", "pedimos", "pedisteis", "pidieron"],
        "imperfect": ["pedía", "pedías", "pedía", "pedíamos", "pedíais", "pedían"],
        "future": ["pediré", "pedirás", "pedirá", "pediremos", "pediréis", "pedirán"],
        "conditional": ["pediría", "pedirías", "pediría", "pediríamos", "pediríais", "pedirían"],
        "subjunctive": ["pida", "pidas", "pida", "pidamos", "pidáis", "pidan"],
    },
    "Stem change e→i throughout (except nosotros/vosotros in present)",
)

_VERB_DB["seguir"] = _irr(
    "follow/continue",
    "siguiendo",
    "following",
    "seguido",
    "followed",
    {
        "present": ["sigo", "sigues", "sigue", "seguimos", "seguís", "siguen"],
        "preterite": ["seguí", "seguiste", "siguió", "seguimos", "seguisteis", "siguieron"],
        "imperfect": ["seguía", "seguías", "seguía", "seguíamos", "seguíais", "seguían"],
        "future": ["seguiré", "seguirás", "seguirá", "seguiremos", "seguiréis", "seguirán"],
        "conditional": [
            "seguiría",
            "seguirías",
            "seguiría",
            "seguiríamos",
            "seguiríais",
            "seguirían",
        ],
        "subjunctive": ["siga", "sigas", "siga", "sigamos", "sigáis", "sigan"],
    },
)

_VERB_DB["volver"] = _irr(
    "return/come back",
    "volviendo",
    "returning",
    "vuelto",
    "returned",
    {
        "present": ["vuelvo", "vuelves", "vuelve", "volvemos", "volvéis", "vuelven"],
        "preterite": ["volví", "volviste", "volvió", "volvimos", "volvisteis", "volvieron"],
        "imperfect": ["volvía", "volvías", "volvía", "volvíamos", "volvíais", "volvían"],
        "future": ["volveré", "volverás", "volverá", "volveremos", "volveréis", "volverán"],
        "conditional": [
            "volvería",
            "volverías",
            "volvería",
            "volveríamos",
            "volveríais",
            "volverían",
        ],
        "subjunctive": ["vuelva", "vuelvas", "vuelva", "volvamos", "volváis", "vuelvan"],
    },
    "Stem change o→ue in present (except nosotros/vosotros)",
)

_VERB_DB["encontrar"] = _irr(
    "find",
    "encontrando",
    "finding",
    "encontrado",
    "found",
    {
        "present": [
            "encuentro",
            "encuentras",
            "encuentra",
            "encontramos",
            "encontráis",
            "encuentran",
        ],
        "preterite": [
            "encontré",
            "encontraste",
            "encontró",
            "encontramos",
            "encontrasteis",
            "encontraron",
        ],
        "imperfect": [
            "encontraba",
            "encontrabas",
            "encontraba",
            "encontrábamos",
            "encontrabais",
            "encontraban",
        ],
        "future": [
            "encontraré",
            "encontrarás",
            "encontrará",
            "encontraremos",
            "encontraréis",
            "encontrarán",
        ],
        "conditional": [
            "encontraría",
            "encontrarías",
            "encontraría",
            "encontraríamos",
            "encontraríais",
            "encontrarían",
        ],
        "subjunctive": [
            "encuentre",
            "encuentres",
            "encuentre",
            "encontremos",
            "encontréis",
            "encuentren",
        ],
    },
    "Stem change o→ue in present (except nosotros/vosotros)",
)

_VERB_DB["pensar"] = _irr(
    "think",
    "pensando",
    "thinking",
    "pensado",
    "thought",
    {
        "present": ["pienso", "piensas", "piensa", "pensamos", "pensáis", "piensan"],
        "preterite": ["pensé", "pensaste", "pensó", "pensamos", "pensasteis", "pensaron"],
        "imperfect": ["pensaba", "pensabas", "pensaba", "pensábamos", "pensabais", "pensaban"],
        "future": ["pensaré", "pensarás", "pensará", "pensaremos", "pensaréis", "pensarán"],
        "conditional": [
            "pensaría",
            "pensarías",
            "pensaría",
            "pensaríamos",
            "pensaríais",
            "pensarían",
        ],
        "subjunctive": ["piense", "pienses", "piense", "pensemos", "penséis", "piensen"],
    },
    "Stem change e→ie in present (except nosotros/vosotros)",
)

_VERB_DB["cerrar"] = _irr(
    "close",
    "cerrando",
    "closing",
    "cerrado",
    "closed",
    {
        "present": ["cierro", "cierras", "cierra", "cerramos", "cerráis", "cierran"],
        "preterite": ["cerré", "cerraste", "cerró", "cerramos", "cerrasteis", "cerraron"],
        "imperfect": ["cerraba", "cerrabas", "cerraba", "cerrábamos", "cerrabais", "cerraban"],
        "future": ["cerraré", "cerrarás", "cerrará", "cerraremos", "cerraréis", "cerrarán"],
        "conditional": [
            "cerraría",
            "cerrarías",
            "cerraría",
            "cerraríamos",
            "cerraríais",
            "cerrarían",
        ],
        "subjunctive": ["cierre", "cierres", "cierre", "cerremos", "cerréis", "cierren"],
    },
    "Stem change e→ie in present (except nosotros/vosotros)",
)

_VERB_DB["llevar"] = _irr(
    "take/carry/wear",
    "llevando",
    "taking/carrying",
    "llevado",
    "taken/carried",
    {
        "present": ["llevo", "llevas", "lleva", "llevamos", "lleváis", "llevan"],
        "preterite": ["llevé", "llevaste", "llevó", "llevamos", "llevasteis", "llevaron"],
        "imperfect": ["llevaba", "llevabas", "llevaba", "llevábamos", "llevabais", "llevaban"],
        "future": ["llevaré", "llevarás", "llevará", "llevaremos", "llevaréis", "llevarán"],
        "conditional": [
            "llevaría",
            "llevarías",
            "llevaría",
            "llevaríamos",
            "llevaríais",
            "llevarían",
        ],
        "subjunctive": ["lleve", "lleves", "lleve", "llevemos", "llevéis", "lleven"],
    },
)

_VERB_DB["perder"] = _irr(
    "lose/miss",
    "perdiendo",
    "losing",
    "perdido",
    "lost",
    {
        "present": ["pierdo", "pierdes", "pierde", "perdemos", "perdéis", "pierden"],
        "preterite": ["perdí", "perdiste", "perdió", "perdimos", "perdisteis", "perdieron"],
        "imperfect": ["perdía", "perdías", "perdía", "perdíamos", "perdíais", "perdían"],
        "future": ["perderé", "perderás", "perderá", "perderemos", "perderéis", "perderán"],
        "conditional": [
            "perdería",
            "perderías",
            "perdería",
            "perderíamos",
            "perderíais",
            "perderían",
        ],
        "subjunctive": ["pierda", "pierdas", "pierda", "perdamos", "perdáis", "pierdan"],
    },
    "Stem change e→ie in present (except nosotros/vosotros)",
)


_VERB_DB["traer"] = _irr(
    "bring",
    "trayendo",
    "bringing",
    "traído",
    "brought",
    {
        "present": ["traigo", "traes", "trae", "traemos", "traéis", "traen"],
        "preterite": ["traje", "trajiste", "trajo", "trajimos", "trajisteis", "trajeron"],
        "imperfect": ["traía", "traías", "traía", "traíamos", "traíais", "traían"],
        "future": ["traeré", "traerás", "traerá", "traeremos", "traeréis", "traerán"],
        "conditional": ["traería", "traerías", "traería", "traeríamos", "traeríais", "traerían"],
        "subjunctive": ["traiga", "traigas", "traiga", "traigamos", "traigáis", "traigan"],
    },
)

_VERB_DB["caer"] = _irr(
    "fall",
    "cayendo",
    "falling",
    "caído",
    "fallen",
    {
        "present": ["caigo", "caes", "cae", "caemos", "caéis", "caen"],
        "preterite": ["caí", "caíste", "cayó", "caímos", "caísteis", "cayeron"],
        "imperfect": ["caía", "caías", "caía", "caíamos", "caíais", "caían"],
        "future": ["caeré", "caerás", "caerá", "caeremos", "caeréis", "caerán"],
        "conditional": ["caería", "caerías", "caería", "caeríamos", "caeríais", "caerían"],
        "subjunctive": ["caiga", "caigas", "caiga", "caigamos", "caigáis", "caigan"],
    },
)

_VERB_DB["oír"] = _irr(
    "hear",
    "oyendo",
    "hearing",
    "oído",
    "heard",
    {
        "present": ["oigo", "oyes", "oye", "oímos", "oís", "oyen"],
        "preterite": ["oí", "oíste", "oyó", "oímos", "oísteis", "oyeron"],
        "imperfect": ["oía", "oías", "oía", "oíamos", "oíais", "oían"],
        "future": ["oiré", "oirás", "oirá", "oiremos", "oiréis", "oirán"],
        "conditional": ["oiría", "oirías", "oiría", "oiríamos", "oiríais", "oirían"],
        "subjunctive": ["oiga", "oigas", "oiga", "oigamos", "oigáis", "oigan"],
    },
)

#  Predicted tables for verbs outside the built-in list

# Common words that end in -ar/-er/-ir but are not verbs.
_NOT_VERBS = {
    "mujer", "lugar", "hogar", "mar", "bar", "par", "altar", "collar", "pilar",
    "ayer", "taller", "alquiler", "bienestar", "militar", "popular", "similar",
    "familiar", "particular", "singular", "nuclear", "escolar", "solar", "lunar",
    "polar", "celular", "elixir", "nadir", "tapir", "zafir",
}  # fmt: skip

_PREDICTED_NOTE = (
    "This verb is not in the verified list. The table is predicted from the "
    "regular endings and spelling rules. It can miss stem changes "
    "(pensar → pienso, contar → cuento, pedir → pido), written accents "
    "(enviar → envío) and irregular forms."
)

_MODEL_NOTE = (
    "This verb is not in the verified list. The forms are predicted by a model "
    "trained on UniMorph Spanish (Wiktionary paradigms) that learns stem changes "
    "and irregular endings from similar verbs. Forms marked with ? are below "
    "the model's confidence threshold."
)


def _looks_like_infinitive(word: str) -> bool:
    if word in _NOT_VERBS or len(word) < 4 or not word.isalpha():
        return False
    if not word.endswith(("ar", "er", "ir")):
        return False
    # Infinitives are stressed on the ending, so a written accent earlier in
    # the word (azúcar, cáncer, líder, mártir) rules out a verb.
    return not any(ch in "áéíóú" for ch in word[:-2])


#  Tenses derived from other forms

_HABER = {
    "present_perfect": ["he", "has", "ha", "hemos", "habéis", "han"],
    "pluperfect": ["había", "habías", "había", "habíamos", "habíais", "habían"],
    "future_perfect": ["habré", "habrás", "habrá", "habremos", "habréis", "habrán"],
}
_TU_IMPERATIVE = {
    "decir": "di",
    "hacer": "haz",
    "ir": "ve",
    "poner": "pon",
    "salir": "sal",
    "ser": "sé",
    "tener": "ten",
    "venir": "ven",
}
_STRESS = {"a": "á", "e": "é"}


def imperfect_subjunctive(preterite: list[str], ending: str = "ra") -> list[str]:
    """Build the -ra or -se imperfect subjunctive from the preterite.

    Every verb takes the stem of the ellos preterite: hablaron -> habla-,
    tuvieron -> tuvie-, fueron -> fue-. The nosotros form stresses the
    vowel before the ending: habláramos, tuviésemos.
    """
    stem = preterite[5][:-3]
    accented = stem[:-1] + _STRESS.get(stem[-1:], stem[-1:])
    e = ending
    return [
        stem + e,
        stem + e + "s",
        stem + e,
        accented + e + "mos",
        stem + e + "is",
        stem + e + "n",
    ]


def affirmative_imperative(
    infinitive: str, present: list[str], subjunctive: list[str]
) -> list[str]:
    """tú, usted, nosotros, vosotros, ustedes commands (no yo form).

    tú uses the él form of the present (habla, piensa) except eight short
    irregular forms. vosotros swaps the final -r for -d (hablad, id).
    The other persons come from the present subjunctive.
    """
    tu = _TU_IMPERATIVE.get(infinitive, present[2])
    nosotros = "vamos" if infinitive == "ir" else subjunctive[3]
    return ["", tu, subjunctive[2], nosotros, infinitive[:-1] + "d", subjunctive[5]]


def compound_tenses(participle: str) -> dict[str, list[str]]:
    return {name: [f"{aux} {participle}" for aux in forms] for name, forms in _HABER.items()}


def _add_derived(tenses: dict[str, list[str]], infinitive: str, participle: str) -> None:
    if "imperfect_subjunctive" not in tenses:
        tenses["imperfect_subjunctive"] = imperfect_subjunctive(tenses["preterite"], "ra")
    if "imperfect_subjunctive_se" not in tenses:
        tenses["imperfect_subjunctive_se"] = imperfect_subjunctive(tenses["preterite"], "se")
    if "imperative" not in tenses:
        tenses["imperative"] = affirmative_imperative(
            infinitive, tenses["present"], tenses["subjunctive"]
        )
    tenses.update(compound_tenses(participle))


def _ordered(tenses: dict[str, list[str]]) -> dict[str, list[str]]:
    return {t: tenses[t] for t in TENSE_ORDER if t in tenses}


#  Predicted tables for verbs outside the built-in list


def _infer_regular(infinitive: str) -> ConjugationTable | None:
    if not _looks_like_infinitive(infinitive):
        return None
    g = _generate(infinitive)
    tenses = g["tenses"]
    _add_derived(tenses, infinitive, g["participle"])
    return ConjugationTable(
        infinitive=infinitive,
        english="no translation in the verb list",
        gerund_es=g["gerund"],
        gerund_en="no gloss",
        participle_es=g["participle"],
        participle_en="no gloss",
        tenses=_ordered(tenses),
        is_regular=True,
        verb_class=f"-{infinitive[-2:]}, {PREDICTED_LABEL}",
        notes=[_PREDICTED_NOTE],
        predicted=True,
    )


DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "linguistics" / "inflection" / "es.json"
)
DEFAULT_THRESHOLD = 0.9
_model_state: dict = {"model": None, "loaded": False, "path": DEFAULT_MODEL_PATH}


def set_inflection_model(model=None, path=None) -> None:
    """Use this model (or the file at path) for verbs outside the verified list.

    With neither argument the model is switched off and predicted tables use
    the regular-pattern rules.
    """
    if path is not None:
        _model_state.update(model=None, loaded=False, path=Path(path))
    else:
        _model_state.update(model=model, loaded=True)


def inflection_model():
    """The learned model, loaded from DEFAULT_MODEL_PATH on first use (or None)."""
    if not _model_state["loaded"]:
        from linguaforge.linguistics.inflection import InflectionModel

        path = _model_state["path"]
        _model_state["model"] = InflectionModel.load(path) if Path(path).exists() else None
        _model_state["loaded"] = True
    return _model_state["model"]


def _infer_with_model(infinitive: str, model) -> ConjugationTable | None:
    from linguaforge.linguistics.inflection import predicted_paradigm

    if not _looks_like_infinitive(infinitive):
        return None
    pred = predicted_paradigm(model, infinitive)
    tenses = pred["tenses"]
    probs = pred["probabilities"]
    if any(not f for t, forms in tenses.items() for i, f in enumerate(forms) if probs[t][i]):
        return None  # some cell has no applicable edit; fall back to the rules
    participle, p_part = pred["participle"]
    gerund, p_ger = pred["gerund"]
    if not participle or not gerund:
        return None
    compound = compound_tenses(participle)
    tenses.update(compound)
    for name in compound:
        probs[name] = [round(p_part, 4)] * 6
    threshold = float(model.meta.get("flag_below", DEFAULT_THRESHOLD))
    cells = [p for forms in probs.values() for p in forms if p is not None] + [p_ger, p_part]
    low = [
        (t, i)
        for t, ps in probs.items()
        for i, p in enumerate(ps)
        if p is not None and p < threshold
    ]
    notes = [_MODEL_NOTE]
    neighbours = pred.get("neighbours") or []
    if neighbours:
        notes.append("Closest verbs in the training data: " + ", ".join(neighbours[:3]))
    return ConjugationTable(
        infinitive=infinitive,
        english="no translation in the verb list",
        gerund_es=gerund,
        gerund_en="no gloss",
        participle_es=participle,
        participle_en="no gloss",
        tenses=_ordered(tenses),
        is_regular=False,
        verb_class=f"-{infinitive[-2:]}, {PREDICTED_LABEL}",
        notes=notes,
        predicted=True,
        confidence=round(min(cells), 4),
        cell_confidence=_ordered(probs),
        low_confidence=low,
        confidence_threshold=threshold,
    )


#  Public API


def conjugate(infinitive: str) -> ConjugationTable | None:
    """Return a conjugation table for a Spanish infinitive.

    Built-in verbs get their checked table. Other -ar/-er/-ir words get a
    table marked predicted=True, from the learned model when it is
    available. Returns None for words that cannot be infinitives.
    """
    key = infinitive.lower().strip()
    if key in _VERB_DB:
        en, ger_es, ger_en, part_es, part_en, tenses, is_reg, notes = _VERB_DB[key]
        tenses = {t: list(f) for t, f in tenses.items()}
        _add_derived(tenses, key, part_es)
        return ConjugationTable(
            infinitive=key,
            english=en,
            gerund_es=ger_es,
            gerund_en=ger_en,
            participle_es=part_es,
            participle_en=part_en,
            tenses=_ordered(tenses),
            is_regular=is_reg,
            verb_class=_VERB_CLASS.get(key, "irregular"),
            notes=list(notes),
        )
    model = inflection_model()
    if model is not None:
        table = _infer_with_model(key, model)
        if table is not None:
            return table
    return _infer_regular(key)


@lru_cache(maxsize=None)
def _verified_tenses(infinitive: str) -> dict[str, tuple[str, ...]]:
    return {t: tuple(f) for t, f in conjugate(infinitive).tenses.items()}


def lookup_form(form: str) -> list[dict]:
    """Given a conjugated form, return matching (infinitive, tense, person) entries.

    Only searches the built-in list, including the derived tenses.
    """
    form = form.lower().strip()
    matches = []
    if not form:
        return matches
    for inf, entry in _VERB_DB.items():
        for tense, forms in _verified_tenses(inf).items():
            for i, f in enumerate(forms):
                if f == form:
                    matches.append(
                        {
                            "infinitive": inf,
                            "english": entry[0],
                            "tense": tense,
                            "tense_name": TENSE_NAMES.get(tense, tense),
                            "person": PERSONS[i],
                            "person_en": EN_PERSONS[i],
                        }
                    )
    return matches


def known_verbs() -> list[str]:
    return sorted(_VERB_DB.keys())
