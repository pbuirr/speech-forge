# Linguistic analysis

What the app shows about a sentence: language, each word's lemma, part of speech and features, the sentence's dependency structure, and grammar notes. Everything works offline from resources built out of Universal Dependencies (UD) treebanks.

`linguaforge/linguistics/understanding.py` runs these components over one shared text record, so their results all point at the same character offsets in the original text.

## Components

**Language detection** (`language_detector.py`). Unicode script first (Thai, Hangul, Georgian and similar scripts decide the language on their own), then distinctive characters and frequent n-grams within the script, then regional vocabulary cues (colour/color, vosotros, voseo). This is hand-written rules and it's the weakest part of the pipeline: on short text or recognition output it's often wrong. On UD PUD sentences in 20 languages it gets 51.5% of 1-3 word snippets, 74.0% of 4-10 word snippets and 89.2% of 11+ word snippets right (`results/language_id.json`, `scripts/analysis/evaluate_language_id.py`); Galician, Finnish, Italian and Russian (often read as Bulgarian) are the weakest. Generated text is never routed automatically; the user picks or confirms the language.

The regional cues are not dialect identification. A cue is a word or form that is more common in some regions. Cues shared by several regions (voseo in Argentina, Uruguay, Paraguay and much of Central America; -our spellings across the Commonwealth) list all of them, a variety is only named when several cues agree, and the strength label stops at "moderate". Pan-Hispanic words (piso, vale, conducir, coger) and vulgar words are not used as cues.

**Formal and informal "you"** (`register.py`). For Spanish (tú, usted, vos, vosotros, ustedes), French (tu, vous), German (du, ihr, Sie) and Portuguese (tu, você, o senhor) the analysis gets a `register` field with a short note per form found, such as "usted is the formal 'you' for one person. It takes third-person verb forms: usted habla." Evidence is UD features (Person=2, Polite=Form) when the lexicon has them, otherwise the pronoun or an unambiguous verb ending (-áis/-éis). For English text being translated into one of these languages, a note says that "you" hides the choice. These are grammar-reference rules (provenance "rule"), not model output.

**Lexicon** (`resources.py`). Compiled from a treebank's training split. For each word form it stores every attested lemma, UPOS tag and feature set, plus where it came from. CoNLL-U has no morpheme boundaries, so the lexicon doesn't invent any. BPE subwords are shown separately and aren't presented as morphemes.

**POS tagging** (`morphology.py`, `unknown_words.py`, `pos_uncertainty.py`). A bigram HMM over the lexicon's candidate tags. Unknown words get tag evidence from case variants, suffixes and word shape. Forward–backward marginals give a confidence score per tag, and isotonic calibration fitted on the dev split turns that score into an estimated accuracy, with separate curves for seen and unseen words.

**Dependency parsing** (`dependency.py`). An arc-standard transition parser trained with an averaged perceptron and a static oracle, using POS, features, frequent word forms and attachment distance. It always produces a single-rooted tree, but can't represent non-projective structures.

**Grammar checks** (`grammar.py`). Pattern rules: English agreement, a/an, common confusions (then/than, should of, whose/who's), wordy phrases and punctuation, plus a few Spanish and French rules. Passive voice and long sentences are style hints and don't lower the score. When a dependency parse is available, the passive hint follows the parser's aux:pass / nsubj:pass arcs and skips copula + adjective ("was tired"). Without a parse it falls back to a "be + participle" pattern that skips common adjectival participles (tired, interested, worried, married...) unless a by-phrase follows. The English parser often labels passives as plain aux/nsubj (aux:pass LAS is 40% on EWT test), so in those cases the fallback still decides.

## Results

| Task | Data | Result |
| --- | --- | --- |
| POS, gold tokens | UD English-EWT test, sentences also in train/dev removed | 91.9% (69.3% on words not in the lexicon) |
| POS, gold tokens, earlier versions | UD English-EWT test, all tokens | 90.2% before the unknown-word model, 68.5% with the rule-based tagger |
| POS, raw text | UD English-EWT test | 87.8% accuracy, 92.9% token F1 |
| Parsing LAS, predicted POS/features | EWT / PUD / Turkish-BOUN | 72.5 / 70.5 / 45.3 |
| Parsing LAS, gold POS/features | EWT / PUD / Turkish-BOUN | 79.0 / 77.6 / 57.9 |
| Parsing from raw text, labelled attachment F1 | EWT / PUD / Turkish-BOUN, first 400 test sentences | 68.2 / 68.4 / 41.4 |
| Grammar false alarms | 29,211 published sentences | 184 with an error- or warning-level flag (was 347) |

PUD is a different domain from EWT and was never used for training or tuning. The LAS rows use gold tokenisation and sentence boundaries, leave punctuation out of the score, and drop test sentences that also appear in training or dev, so they aren't comparable with published CoNLL 2018 shared-task scores, which start from raw text. The raw-text row is closer to that setting: my own tokeniser and sentence splitter run first, the sentences are joined in pairs so the splitter has work to do, and an arc only counts if the dependent, head and relation all match.

**Grammar precision.** Running every rule over published book text, where almost any flag is a false alarm, showed 347 sentences with error- or warning-level flags. The main causes were agreement rules firing on contractions like "wasn't", confusion rules flagging correct uses of "to", "effect" and "might of", French spacing before punctuation, and Spanish accent rules firing on statements like "creo que sí". After fixing those and turning passive voice and sentence length into style hints, it's 184. The fixes were made against these same sentences, so this shows the rules now behave on that text, not how they'd do on new text. Most of what's left is old spelling in older books ("an hysterical") and dialect in dialogue. Each fix has a regression test in `tests/test_grammar_precision_probes.py`. Recall on real learner errors hasn't been measured yet.

## Limitations

- English (EWT) and Turkish (BOUN) have lexicons, taggers and parsers built from UD; English is the more thoroughly evaluated. Other languages fall back to simple POS rules and have no lemmas.
- The gap between gold and predicted POS (79.0 vs 72.5 LAS on EWT) shows tagging errors carry over into the parse.
- Parser output has no calibrated confidence.

## Reproducing

```bash
python scripts/analysis/prepare_english_resource.py --calibrate
python scripts/analysis/train_dependency.py --help
python scripts/analysis/evaluate_dependency.py --help
python scripts/analysis/evaluate_sentence_pipeline.py --help
```

UD English-EWT and the derived resources are CC BY-SA 4.0. The licence and README files are kept next to the compiled resources in `data/linguistics/`.
