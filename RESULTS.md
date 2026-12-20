# Results

Every experiment that changed a decision, newest first. Development sets are used for choosing settings. Speech promotions up to version 3 in `results/speech_model_history.jsonl` were decided on the test sets themselves, so those sets have been scored more than once. From now on promotions are decided on a separate promotion set from LibriSpeech dev-clean and dev-other, with a speaker bootstrap; the test sets are only reported, and the history counts how often each one has been scored.

## Speech recognition

**Test set:** 160 LibriSpeech test-clean recordings, 40 speakers never seen in training, chosen before any model was evaluated on it. The sample leaves out recordings shorter than 1 s or longer than 18 s and any whose text has characters the model can't output (digits, symbols), so it isn't comparable with published WER on the full test-clean set.
**Dev set:** 175 recordings: 80 MiniLibriSpeech (13 speakers) and 95 SLR83 regional English. All 95 regional recordings carry the same anonymous speaker code. SLR83 reuses codes across its regional archives (the Irish recordings are male, the others female), so I keep every recording with that code on the dev side to be safe. Either way, each region's dev number rests on very few voices.
**Decoding:** "+ LM" means beam search (width 10) with a character 5-gram model built only from training transcripts, weight 0.2. The newest row also adds a word 3-gram model built from the same transcripts.

| Date | Model | Training | Dev WER + LM | Test WER + LM | Test CER + LM | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-19 | Same acoustic model as the next row, with word 3-gram decoding | Word weight 0.3, bonus 2, chosen from 17 word-model settings on dev | **36.1%** | **12.3%** | **4.3%** | Selected: promoted over the same model without the word model |
| 2026-12-19 | Full CNN–BiLSTM, 4.8M params | 465 h, 384 cycles (~1.6M draws), SpecAugment + speed perturbation, mixed precision, HCC Swan | 38.4% | 14.1% | 4.6% | Promoted over the Swan rerun below |
| 2026-12-18 | Full CNN–BiLSTM, 4.8M params | Same settings as the 2026-10-13 run, rerun on HCC Swan with mixed precision | — | 24.0% | 8.1% | Reproduction of the 2026-10-13 recipe (1.4 points worse); first entry in the model history |
| 2026-10-13 | Full CNN–BiLSTM, 4.8M params | 465 h, ~400k draws, SpecAugment + speed perturbation | 48.2% | 22.5% | 7.9% | Selected at the time |
| 2026-10-13 | Full CNN–BiLSTM, 4.8M params | 102 h, 96 cycles, SpecAugment + speed perturbation | 54.5% | — | — | Beat wide model on dev; scaled up |
| 2026-10-13 | Wide CNN–BiLSTM, 3.0M params | 102 h, 96 cycles, SpecAugment + speed perturbation | 58.1% | — | — | Rejected: augmentation hurt at this size |
| 2026-10-12 | Wide CNN–BiLSTM, 3.0M params | 102 h, 96 cycles | 55.8% | 30.3% | 10.5% | Selected at the time |
| 2026-10-12 | Wide CNN–BiLSTM, 3.0M params | 102 h, 24 cycles | 68.4% | 47.6% | 17.4% | Baseline |

**Main finding.** The 24-cycle baseline was undertrained, not too small: dev loss fell every cycle until the learning-rate schedule ended (1.8 passes over the data). Four times the training on the same model and data took dev loss from 1.196 to 1.035 and test WER from 47.6% to 30.3%.

**Training longer, again.** The 465 h model had the same problem as the 24-cycle baseline: dev loss was still falling when the schedule ended. On UNL's HCC Swan cluster (one NVIDIA L40S), 96 cycles take about 40 minutes instead of about 3 hours, so 4× longer became practical. Same model, same data, same machine: test WER went from 24.0% to 14.1%, and on the harder LibriSpeech test-other sample (132 recordings) from 47.6% to 35.8%. Both runs were scored on the same recordings, and the 160 test clips are the same ones used for the 2026-10-13 row (checked by hashing the sorted file names). The 22.5% October model isn't the right baseline for this: the same recipe rerun on Swan came out 1.4 points worse (24.0%), with one seed, mixed precision and a different GPU, so I compare 14.1% against 24.0%. The promotion decisions are kept in `results/speech_model_history.jsonl`.

**Word-level decoding.** The character model can't tell sound-alike words apart ("your acts in your hand" for "the axe in your hand"). Adding a word 3-gram model from the same training transcripts, applied each time the beam completes a word, took test WER from 14.1% to 12.3% and test-other from 35.8% to 31.9%, with no retraining. The weight matters a lot: 0.3 helped, 0.5 was already worse than no word model, and 0.8 pushed dev WER to 57–66%. The cause is a decoder flaw, not the word model overriding the audio. The word score is only added when a space completes a word, so with a high weight the beam avoids spaces and glues words together ("it is fifteen degrees with light rain" came out as "foftendegreeswelightrain…" at weight 0.8). At weight 0.8 and bonus 0.5 the dev hypotheses had 1,091 words against 2,435 in the references. I plan to fix this by scoring the partial word as it's spelled out. Bonus 2 and bonus 3 tied on dev at weight 0.3 (36.1%); I kept the smaller one. Settings were chosen on dev; each test set was then decoded once with them.

**Still weak.** Regional speech: with the current model and word decoding, dev WER is 33.7% (Scottish), 50.7% (Northern) and 70.6% (Irish), each from very few voices. Only 1.25 h of the 465 h of training audio is regional speech. All results use one training seed.

## Translation (Spanish → English)

Scores are on sentences with no exact or near-duplicate overlap with the older model's training files (checked with `scripts/translation/check_bitext_overlap.py`). The installed model's training data wasn't part of that check. BLEU here is lowercase and whitespace-tokenised, so it isn't directly comparable with published BLEU.

| Model | Training data | News BLEU (400) | News char-F2 | News Commentary BLEU (400) | News Commentary char-F2 |
| --- | --- | --- | --- | --- | --- |
| Older model: Transformer, ~7.5M params, 4k BPE | ~965k pairs: Europarl, OpenSubtitles, Tatoeba | **27.7** | **60.4** | **23.8** | **56.4** |
| Installed model: Transformer, 1.2M params, 2k BPE | ~60k pairs: Tatoeba, GlobalVoices | 16.2 | 48.2 | 9.2 | 40.2 |

**Overlap audit.** The older model had seen 1,984 of the 1,993 sentences in my Tatoeba test, so Tatoeba can't be used to compare it. News overlap was 2 of 1,040 and News Commentary 63 of 45,829; those pairs were removed.

**Known problems with the older model.** On short constructed sentences it sometimes keeps going after the sentence is finished ("Laura sent the report to pedro pedro"), and it mangles some names. Next step: fine-tune it on clean current data and build a clean short-sentence test.

## Word analysis and parsing

| Task | Data | Result |
| --- | --- | --- |
| POS tagging, gold tokens | UD English-EWT test, 115 sentences also in train/dev removed (24,715 tokens) | 91.9% accuracy (69.3% on unseen words) |
| POS tagging, gold tokens, earlier versions | UD English-EWT test, all 25,079 tokens | 90.2% for the HMM before the unknown-word model, 68.5% for the old heuristic tagger |
| POS tagging, raw text | UD English-EWT test | 87.8% accuracy, 92.9% token F1 |
| Dependency parsing (LAS), gold tokens and sentences, predicted POS | English-EWT / English-PUD / Turkish-BOUN | 72.5 / 70.5 / 45.3 |
| Dependency parsing from raw text (labelled attachment F1) | First 400 test sentences of each, joined in pairs | 68.2 / 68.4 / 41.4 |

The parsing scores use gold tokenisation and sentence boundaries, drop test sentences that also appear in training or dev, and don't score punctuation. That makes them not comparable with published CoNLL 2018 shared-task scores, which start from raw text. The raw-text row is the closer comparison: there my own tokeniser and sentence splitter run first, and an arc only counts if its words, head and relation all match.

## Grammar checks

Measured on 29,211 sentences of published book text (LibriSpeech transcripts), where almost any flag is a false alarm. The rules were fixed against these same sentences, so the "after" number shows the fixes work on the text they were made for, not on new text.

| Version | Sentences with an error- or warning-level flag |
| --- | --- |
| Before | 347 |
| After fixing agreement, confusion, French and Spanish rules; passive voice and sentence length moved to style hints | 184 |

A second round of fixes in December 2026 (a/an by sound, the mandative subjunctive, "there is X and Y" as a warning, narrower confusion and double-negative rules) only removes false alarms, so the count should now be lower. It hasn't been re-measured: the script that produced these counts isn't in the repo yet.

Most remaining flags are old-fashioned spelling in older books ("an hysterical") and dialect in dialogue. How many real learner errors the rules catch hasn't been measured yet.
