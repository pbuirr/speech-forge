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

## Clauses: tense, aspect, voice and frames

`clauses.py` reads each parsed sentence clause by clause. Every verb, and every adjective or noun with a copula, heads a clause. The auxiliary chain and the word features give the tense, aspect (perfect, progressive), voice, mood, modal and negation, plus a short explanation for learners ("will have gone: future perfect. An action complete before a future time."). English also covers questions, imperatives, do-support, *be going to*, *have to*, *used to* and non-finite clauses. Spanish uses the UD features plus *haber* + participle, *estar* + gerund, *ir a* + infinitive, *ser* + participle and *se* passives; it is tested on hand-built trees only, since there is no Spanish parser yet.

Each clause also gets a frame: who is in subject position, what is in object position, recipients, obliques with their preposition, and clausal complements. These are grammatical relations normalised for voice (the subject of an active clause and the *by*-phrase of a passive are both "agent-like"), not semantic roles; an intransitive subject like "the ice" in "the ice melted" is still called agent-like. Subjects are shared into control complements ("asked him to help"), coordinated verbs and relative clauses, following the UD enhanced-dependency conventions. All of this is hand-written rules, marked `rule`, and when the tree comes from the parser the app says so.

| Check | Gold trees, gold features | Gold trees, no features | Gold trees, predicted features | Predicted trees and features |
| --- | --- | --- | --- | --- |
| EWT test: tense vs. gold FEATS (about 3,000 clauses) | 99.5% | 94.1% | 95.2% | 91.2% |
| EWT test: passive vs. gold Voice=Pass | 100% | 98.9% | 97.7% | 95.5% |
| EWT test: subject edges vs. enhanced deps, F1 | 98.8 | 98.9 | 97.4 | 77.2 |
| EWT test: only the subjects enhanced deps add, F1 | 96.1 | 96.5 | 95.1 | 57.7 |
| Hand-checked set (107 clauses): every field right | 98.1% | 98.1% | | 74.8% |

The FEATS comparison with gold features mostly checks the chain logic, since the rules read the same features. The other columns are the real test. EWT has no future or perfect features, so the tense check compares present/past/future/modal/imperative/non-finite, and *be going to* clauses and conjuncts that share an auxiliary are left out. The hand-checked set (`data/eval/clauses_en.conllu` and `.tsv`) has one or more clauses for each construction above; I wrote it alongside the rules, so it shows coverage, not accuracy on new text. Its two remaining errors are real limits: "She was given a prize" calls the subject patient-like when it is the recipient, and "would" in reported speech is labelled conditional instead of future in the past. The predicted columns use the project's tagger and a parser retrained with `train_dependency.py` defaults (3 epochs, production features), which may differ slightly from the deployed model. With a predicted tree, shared subjects are the weak spot (57.7 F1), because they depend on the parser getting xcomp, conj and relative-clause attachments right.

## Spanish verb inflection

`conjugation.py` has checked tables for 129 verbs. The imperfect subjunctive (-ra and -se), the affirmative imperative and the compound tenses (he/había/habré + participle) are built from those checked forms. Every other verb gets a predicted table from `inflection.py`, a model trained on UniMorph Spanish (Wiktionary paradigms, CC BY-SA 3.0, pinned commit).

Each form is written as an edit of the infinitive: an optional stem-vowel change at the last stem vowel (e→ie, o→ue, e→i, o→u, u→ue, i→ie, i→í, u→ú), then strip an ending and add a suffix. Spelling changes like busqué fall out of the strip/add part. One averaged perceptron per paradigm cell (55 cells) picks the edit from the infinitive's endings, its stem vowel and the edits of the training verbs that share its longest ending (recontar is scored next to descontar). A softmax temperature per cell, fitted on dev, turns scores into probabilities. Cells under 0.9 are marked ? in the app.

Verbs are split 80/10/10 by a hash of the infinitive, so test verbs were never seen in training (5,410 / 630 / 655 verbs).

| Test set (655 unseen verbs) | Model | Regular-pattern rules (before) |
| --- | --- | --- |
| Cell accuracy, 6 original tenses + gerund + participle | 99.0% | 96.7% |
| Present / present subjunctive | 97.6% / 97.2% | 93.5% / 91.4% |
| Whole paradigm right, same cells | 93.6% | 88.5% |
| Cell accuracy, all 55 cells | 99.0% | n/a |

Cells at or above 0.9 are 99.4% right; the 2.2% of cells below it are 80.8% right. Against the checked tables, UniMorph agrees on all 6,325 cells it shares with them (including the derived tenses), so every disagreement with the model is a model error. On the 13 checked verbs that were not in training the model gets 91.3% of cells; it misses the stem changes in pensar, sentar and encontrar, the irregular stems of poder, and treats seguir like a -uir verb. Each cell is predicted on its own, so a table can mix a changed and an unchanged stem. Full numbers: `results/inflection_es.json`.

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
python scripts/analysis/evaluate_clauses.py --resources data/linguistics --syntax data/linguistics/syntax
python scripts/analysis/train_inflection.py   # downloads UniMorph Spanish, about 40 s
```

UD English-EWT and the derived resources are CC BY-SA 4.0. The licence and README files are kept next to the compiled resources in `data/linguistics/`. UniMorph Spanish is CC BY-SA 3.0; the data file and the trained model (`data/linguistics/inflection/es.json`) are not committed, and without the model predicted tables fall back to the regular-pattern rules.
