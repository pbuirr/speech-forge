"""Measure language ID accuracy by text length on UD PUD sentences.

The Parallel UD (PUD) treebanks have the same 1000 news and Wikipedia
sentences translated into many languages (CC BY-SA 3.0 or 4.0, see each
LICENSE.txt). Using the same content in every language keeps topic out of
the comparison. Each test file is pinned to a commit and a SHA-256.

From every sentence we cut snippets of 1-3, 4-10 and 11+ words (UD tokens
that aren't punctuation), rebuilt with the treebank's own spacing, and
check whether the detector's top language matches. Icelandic PUD is left
out because the detector has no Icelandic entry.

Usage: python scripts/analysis/evaluate_language_id.py [--per-bucket 200]
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from linguaforge.linguistics.language_detector import LanguageDetector

# code: (UD repo name, commit, sha256 of <code>_pud-ud-test.conllu)
TREEBANKS = {
    "ar": (
        "Arabic",
        "c606299bc9eb8baa6c61c8dd3efc9a0fbf73aa87",
        "befc6dd18b5b8803644ae8208e2e5f52c0957a36437627c05110914ec42281a3",
    ),
    "cs": (
        "Czech",
        "e35e87127dc11dcafb676215e962b2228a5629e6",
        "7a4c2b96a6265acb0668ab40e19f241206897dda1018596c9cea1210faa5f582",
    ),
    "de": (
        "German",
        "d9c3dfb73758c7ee35f2a6184dee7a74acb7b714",
        "ddb5869a9ea750fffcc1f8f4ce1fbddc4ab51d5c200443b7be066b984db43338",
    ),
    "en": (
        "English",
        "a697bab43d4111073356de0df5802488bca3de7e",
        "befc5e901b58732f2308b1aac5cdd804d938362ab31c9fe400c61c28e8e155d8",
    ),
    "es": (
        "Spanish",
        "60d321d863e5863d3b3ef31766cdcdd0fb4ebddc",
        "542ab95a9240fb66ade9d3d234fc34dfd0d5b041bdd304f005ce3573d93418c7",
    ),
    "fi": (
        "Finnish",
        "bbccb7c1708fe43188f1795fa283bef0f814a2b8",
        "303c3d03795ca8ddb3340d4d7c2ac28d2aaececa8f9ba962f0440f5c2c2412a0",
    ),
    "fr": (
        "French",
        "27e3452da0c5720c7dd9218637e99116f8cce741",
        "ba05186d6b61fdf13ac08293ced11dcfdd7721cc570150eecc6b681179f14e23",
    ),
    "gl": (
        "Galician",
        "2617360dcbd2397822a1f21f3789e7b0b12b01bb",
        "6625208a096b7c77c2d2abf5c06f8dfba53d07345f07ec0ae901d89f713ad7de",
    ),
    "hi": (
        "Hindi",
        "ba7f83393a734a1b1426a191f1dbbc3beaa4e1c8",
        "1ae4728ad039a6a22d5651d8fff63a81a7dfcd8f165ca83781bc7e914bfc0d3e",
    ),
    "id": (
        "Indonesian",
        "653e8508d44710d98f220be180d76c8c1d30673d",
        "07efad4d64863ab442aef820afdb34c269f80366c6efb583225f943e5baf88b2",
    ),
    "it": (
        "Italian",
        "55b683d59b6fd9ce712e69031c2bdd238a07b02b",
        "769d9774908d9e19f4bd296a0a7e93b4153ad2b60b25112555b96246d2b38f07",
    ),
    "ja": (
        "Japanese",
        "cf69c5c100e8dfd2439f6e97924188db83ae39d7",
        "7ac51383189bdf5513102f9f8ac7ee1b967d5449f8c2dc1a9108fa21a8f1a688",
    ),
    "ko": (
        "Korean",
        "5d6483c2991c2e7e80daa59aa7a963b17b10ce58",
        "d7d8a74456d20be87d596c20241ca3b1c030ced20c081a5095a40673a4fa57ab",
    ),
    "pl": (
        "Polish",
        "17837db0b282fbe64c0cec056c7b60c35f628b69",
        "bbd1738a916f00acb32486d4830d0bed5c848a98f452fd2241eed1c4e56930e7",
    ),
    "pt": (
        "Portuguese",
        "c36ff673509f9449a0da023325a2d314ed6c122a",
        "876a701d49fcee4f329361a216ab0517de6dd9fd967dce497ab58c58c8c77420",
    ),
    "ru": (
        "Russian",
        "0e7758a9bb7f85c51c9aaef64a707df7ae321bdc",
        "777eb1776510d78550cb8a1ce2263ccc5c394c71bfad0cedd76a3be8d5a17350",
    ),
    "sv": (
        "Swedish",
        "1c916dd7356fc3c43db8538a7db8004574ceea21",
        "2d27b39e0f21bdae953620bccb756e20e0a1df5a19e06185e36bd3e41c26c122",
    ),
    "th": (
        "Thai",
        "6943238e719d66f1d2b369cfb3730080dfd86abd",
        "0eeeaf5cf4352df2fe0b7f114e29d5ab5c1f54476faf64e99313de14d588a31b",
    ),
    "tr": (
        "Turkish",
        "48492f6c7234c8b6bf31e10549b048cd5909a151",
        "5d749f37ebb74ad623fcf7aefca9592f2ce54182e819ff59072fd4d9c5bc1e8b",
    ),
    "zh": (
        "Chinese",
        "21371e545b51464a9dd714f88efb03878cc8d111",
        "38ad4f76224567a275f3492a87a9b7ed91690b8f0959ee4eabac0ae022d6cf41",
    ),
}

BUCKETS = {"1-3 words": (1, 3), "4-10 words": (4, 10), "11+ words": (11, None)}


def read_sentences(path):
    """Sentences as lists of (form, space_after, is_punct) from a CoNLL-U file.

    Multiword tokens (Spanish "del", German "zum") keep their surface form
    and skip the syntactic words under them.
    """
    sentences, tokens, skip_until = [], [], 0
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            if tokens:
                sentences.append(tokens)
            tokens, skip_until = [], 0
            continue
        if line.startswith("#"):
            continue
        cols = line.split("\t")
        if "." in cols[0]:
            continue
        space = "SpaceAfter=No" not in cols[9]
        if "-" in cols[0]:
            left, right = (int(x) for x in cols[0].split("-"))
            tokens.append((cols[1], space, False))
            skip_until = right
            continue
        if int(cols[0]) <= skip_until:
            continue
        tokens.append((cols[1], space, cols[3] == "PUNCT"))
    if tokens:
        sentences.append(tokens)
    return sentences


def snippet(tokens, low, high, rng):
    """Contiguous words from one sentence, or None if it is too short."""
    words = [i for i, (_, _, punct) in enumerate(tokens) if not punct]
    if len(words) < low:
        return None
    size = len(words) if high is None else rng.randint(low, min(high, len(words)))
    start = rng.randint(0, len(words) - size)
    chosen = words[start : start + size]
    text = ""
    for i in range(chosen[0], chosen[-1] + 1):
        form, space, _ = tokens[i]
        text += form + (" " if space else "")
    return text.strip()


def build_samples(sentences_by_lang, per_bucket, seed=13):
    samples = []
    for lang, sentences in sorted(sentences_by_lang.items()):
        for bucket, (low, high) in BUCKETS.items():
            rng = random.Random(f"{seed}-{lang}-{bucket}")
            order = list(range(len(sentences)))
            rng.shuffle(order)
            count = 0
            for index in order:
                text = snippet(sentences[index], low, high, rng)
                if text:
                    samples.append({"lang": lang, "bucket": bucket, "text": text})
                    count += 1
                    if count == per_bucket:
                        break
    return samples


def evaluate(samples, detector):
    hits = defaultdict(Counter)
    confusions = defaultdict(Counter)
    named_variety = Counter()
    for sample in samples:
        result = detector.detect(sample["text"])
        predicted = result.language.split("-")[0]
        key = (sample["bucket"], sample["lang"])
        hits[key]["n"] += 1
        hits[key]["undetermined"] += predicted == "und"
        hits[key]["correct"] += predicted == sample["lang"]
        if predicted != sample["lang"]:
            confusions[sample["lang"]][predicted] += 1
        if result.dialect and sample["bucket"] == "11+ words":
            named_variety[f"{sample['lang']}->{result.dialect}"] += 1
    langs = sorted({lang for _, lang in hits})
    report = {"by_length": {}, "by_language": {}}
    for bucket in BUCKETS:
        n = sum(hits[(bucket, lang)]["n"] for lang in langs)
        correct = sum(hits[(bucket, lang)]["correct"] for lang in langs)
        undetermined = sum(hits[(bucket, lang)]["undetermined"] for lang in langs)
        report["by_length"][bucket] = {
            "samples": n,
            "accuracy": round(correct / n, 4) if n else None,
            "undetermined": undetermined,
        }
    for lang in langs:
        report["by_language"][lang] = {
            bucket: round(hits[(bucket, lang)]["correct"] / hits[(bucket, lang)]["n"], 4)
            for bucket in BUCKETS
            if hits[(bucket, lang)]["n"]
        }
        report["by_language"][lang]["top_confusions"] = dict(confusions[lang].most_common(3))
    report["regional_variety_named_on_long_samples"] = dict(named_variety.most_common())
    return report


def fetch(lang, directory):
    name, commit, digest = TREEBANKS[lang]
    folder = directory / lang
    folder.mkdir(parents=True, exist_ok=True)
    raw = f"https://raw.githubusercontent.com/UniversalDependencies/UD_{name}-PUD/{commit}/"
    for file in (f"{lang}_pud-ud-test.conllu", "LICENSE.txt"):
        path = folder / file
        if not path.exists():
            with urlopen(raw + file, timeout=60) as response:
                path.write_bytes(response.read())
    test = folder / f"{lang}_pud-ud-test.conllu"
    if sha256(test.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {test}")
    return test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-dir", type=Path, default=Path("data/corpora/ud-pud"))
    parser.add_argument("--output", type=Path, default=Path("results/language_id.json"))
    parser.add_argument("--per-bucket", type=int, default=200)
    args = parser.parse_args()
    sentences = {lang: read_sentences(fetch(lang, args.download_dir)) for lang in TREEBANKS}
    samples = build_samples(sentences, args.per_bucket)
    report = {
        "data": "UD PUD test sets (same 1000 sentences per language), pinned commits",
        "sources": {
            lang: f"https://github.com/UniversalDependencies/UD_{name}-PUD/tree/{commit}"
            for lang, (name, commit, _) in TREEBANKS.items()
        },
        "licence": "CC BY-SA 3.0 or 4.0, per treebank LICENSE.txt",
        "languages": len(TREEBANKS),
        "samples_per_language_and_length": args.per_bucket,
        "method": "rule-based detector, no trained trigram profiles; top language vs. treebank language",
        **evaluate(samples, LanguageDetector()),
        "limits": "News and Wikipedia text translated from English or German. Only languages the detector knows are included, so this doesn't show how it handles unsupported languages. Close pairs that matter here: es/gl/pt, cs/pl, ru/bg. PUD Chinese is written in Traditional characters, so zh-Hant in the regional count is the right script variant.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["by_length"], indent=2))


if __name__ == "__main__":
    main()
