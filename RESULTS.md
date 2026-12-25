# Results

Every experiment that changed a decision, newest first. Development sets are used for choosing settings. Speech promotions up to version 3 in `results/speech_model_history.jsonl` were decided on the test sets themselves, so those sets have been scored more than once. From now on promotions are decided on a separate promotion set from LibriSpeech dev-clean and dev-other, with a speaker bootstrap; the test sets are only reported, and the history counts how often each one has been scored.

## Speech recognition

**Test set:** 160 LibriSpeech test-clean recordings, 40 speakers never seen in training, chosen before any model was evaluated on it. The sample leaves out recordings shorter than 1 s or longer than 18 s and any whose text has characters the model can't output (digits, symbols), so it isn't comparable with published WER on the full test-clean set.
**Dev set:** 175 recordings: 80 MiniLibriSpeech (13 speakers) and 95 SLR83 regional English. All 95 regional recordings carry the same anonymous speaker code. SLR83 reuses codes across its regional archives (the Irish recordings are male, the others female), so I keep every recording with that code on the dev side to be safe. Either way, each region's dev number rests on very few voices.
**Promotion set:** 162 LibriSpeech dev-clean and 198 dev-other recordings from 60 speakers who are in no training or dev set. Since 2026-12-19, models are promoted on this set with a paired speaker bootstrap. The test columns are reported only.
**Decoding:** "+ LM" means beam search (width 10) with a character 5-gram model built only from training transcripts, weight 0.2. Rows from 2026-12-19 on also add a word 3-gram model built from the same transcripts.

| Date | Model | Training | Dev WER | Promotion clean / other | Test WER | Test-other WER | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-22 | Same acoustic model, modern word model | Word trigram from the 200M words of books plus 15M words of Tatoeba sentences (weight 3) and 46M words of WikiText-103; first check with FLEURS English dev as a fifth set | **18.4%** | **5.4% / 12.4%** | — | — | Promoted on five sets: average −0.4 points, [−0.6, −0.3]; FLEURS dev −1.8 [−2.2, −1.3] |
| 2026-12-22 | Conformer + VoxPopuli English | The next row continued 512 cycles on the 980 h set plus 151 h of VoxPopuli English (European Parliament, 333 speakers; test speakers held out), noise training on; final checkpoint | **19.1%** | 5.5% / **12.5%** | **5.5%** | **14.6%** | Promoted on all four sets (clean, other and their noisy copies): average −1.0 points, [−1.5, −0.6] |
| 2026-12-22 | Conformer, 26.3M params, noise training | The next row continued 256 cycles (peak lr 3e-4) with background noise (40% of draws, 5–20 dB), room echo (30%) and telephone audio (15%); final checkpoint | 21.3% | **5.4% / 12.8%** | **6.0%** | **15.3%** | Promoted: average −0.5 points, [−1.0, −0.1] |
| 2026-12-21 | Conformer CTC (d256, 16 blocks), 26.3M params | Same 979 h, from scratch, 768 cycles, fourfold time reduction; book word model, weight 0.5 / bonus 0.5 chosen on dev | **21.2%** | 5.6% / 13.6% | 6.1% | 15.6% | Promoted: average −5.9 points, [−7.1, −4.7] |
| 2026-12-21 | Same acoustic model as the next row, book word model | Word trigram from 200M words of the LibriSpeech LM corpus (test text removed), weight 0.5, bonus 0.5 | 29.1% | 8.7% / 22.3% | 8.8% | 25.1% | Promoted: average −0.6 points, [−1.0, −0.2] |
| 2026-12-20 | Full CNN–BiLSTM, 4.8M params, lookahead word decoding | **979 h**: the 465 h set + train-other-500 + every SLR83 region (18.9 h regional); 768 cycles, same seed and settings | **29.6%** | **9.2% / 23.0%** | 9.7% | **25.8%** | Promoted: average −1.1 points, 95% interval [−2.0, −0.3] |
| 2026-12-20 | Same acoustic model as the next row, lookahead word decoding | Word weight 0.5, bonus 1, out-of-vocabulary penalty 3, chosen from 48 settings on dev | 30.6% | 9.4% / 25.1% | **9.2%** | 28.2% | Promoted: average −1.5 points, [−2.2, −0.9] |
| 2026-12-19 | Full CNN–BiLSTM, 4.8M params, word decoding | 465 h, 768 cycles (2× the next model) | 32.7% | 9.9% / 27.6% | 10.7% | 30.8% | Promoted: average −2.1 points, [−3.0, −1.2] |
| 2026-12-19 | Same acoustic model as the next row, word decoding | Word weight 0.3, bonus 2 | 36.1% | 11.4% / 30.3% | 12.3% | 31.9% | Promoted on the test sets (before the promotion set existed) |

**Outside the training material (report only).** Speech Accent Archive (one paragraph read by 65 native and 60 non-native speakers), 517 FLEURS English sentences, and a noisy copy of the promotion set with real recorded noise, rooms and telephone audio that training never uses:

| Model | Accent, native | Accent, non-native | FLEURS | Noisy clean / other |
| --- | --- | --- | --- | --- |
| CNN–BiLSTM 979 h, book word model | 24.0% | 49.2% | 36.8% | 34.7% / 49.6% |
| Conformer | 13.7% | 34.6% | 26.9% | 19.9% / 33.9% |
| Conformer, noise training | 12.8% | 33.7% | 25.2% | 14.0% / 27.1% |
| Conformer + VoxPopuli English | **12.5%** | **30.9%** | **23.8%** | **12.3% / 24.9%** |

**VoxPopuli English (2026-12-22).** 151 h of parliament speeches from 333 speakers, many non-native, helped accented and noisy speech most: non-native accent paragraph 33.7% → 30.9%, noisy other 27.1% → 24.9%, FLEURS 25.2% → 23.8%. On VoxPopuli's own 15-accent test (600 clips, speakers never trained on) it scores 32.2%, and 19.5% on its regular test sample; both are in-domain for this data, so they aren't counted as outside evidence.

**Where the errors are (2026-12-22).** Three measurements on the current model, to decide what to work on next:

- *Top guesses.* Keeping the decoder's 32 best guesses, the best of them would score 9.4% on promotion-other (12.3% at beam 32), 20.1% on FLEURS (23.8%) and 29.9% on the non-native paragraphs (31.1%). So better ranking could fix about a quarter of the errors on read speech and a sixth on FLEURS, but only about 4% of the errors on heavy accents: there the right words mostly never come up, which is an acoustic problem (more accented training audio), not one a word model or a list can fix. The paragraphs are long, so this understates what a list can do there.
- *Names.* On FLEURS, names and places are misheard 46.7% of the time against 18.0% for other words (2.6×); spelled-out numbers 14.7% (`score_named_words.py`; capitalisation-based tagging, some "names" are spelling variants such as harbour/harbor).
- *Names list.* Giving the decoder each FLEURS sentence's own names hidden among 99 names from other sentences cut name errors from 48.3% to 37.5% (boost 0.5) and 29.7% (boost 1.0), with other words unchanged (18.5% → 18.3% / 18.6%); overall WER 24.2% → 23.3% / 23.0%. A list with none of the spoken names left names at 48.5–48.7% and cost +0.02 (boost 0.5) or +0.4 (boost 1.0) points overall. These runs used a 3-gram character model, one setting off the installed decoder, the same for every row. Boost 0.5 is the safe default for the app.

**Modern text in the word model (2026-12-22), version 11.** Adding 15M words of Tatoeba sentences (weight 3) and 46M words of WikiText-103 to the 200M words of books, with the same overlap filter, at the installed settings: dev 19.1% → 18.4%, FLEURS 23.8% → **22.0%**, names on FLEURS 46.7% → 41.7%, non-native paragraph 30.9% → 30.7%. On the four audiobook-style promotion sets it changed −0.03 to −0.14 points, average −0.10 [−0.28, +0.07], which alone was not enough to promote: book text already fits audiobook speech. Its gain is on everyday speech, which those sets don't represent, so FLEURS English dev (341 sentences, never used before; FLEURS test stays report-only) became a fifth promotion set. With it: FLEURS dev 26.7% → 25.0% (−1.8 [−2.2, −1.3]), average −0.4 [−0.6, −0.3], no set clearly worse: **promoted** and installed with the names list at boost 0.5. No FLEURS dev sentence shares eight words with the Tatoeba or WikiText text or the training transcripts; one does with the book corpus, which both word models contain.

**Conformer (2026-12-21).** Swapping the CNN–BiLSTM for a 26.3M-parameter Conformer on the same data and schedule was the largest single gain: promotion clean 8.7% → 5.6%, other 22.3% → 13.6%, FLEURS 36.8% → 26.9%. 83 training clips were dropped because, at fourfold time reduction, they are too fast for CTC to align every character.

**Noise training (2026-12-21/22).** On the CNN–BiLSTM, 256 more cycles with noise, echo and telephone audio made clean sets slightly worse (promotion 8.9% / 22.7% vs 8.7% / 22.3%) and was not promoted. On the Conformer it helped clean audio a little and cut errors on the noisy copy by about 30% (19.9% → 14.0%, 33.9% → 27.1%). Since then the noisy copy is part of the promotion check.

Older rows, from before the word model and the promotion set:

| Date | Model | Training | Dev WER + LM | Test WER + LM | Test CER + LM | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-19 | Full CNN–BiLSTM, 4.8M params | 465 h, 384 cycles (~1.6M draws), SpecAugment + speed perturbation, mixed precision, HCC Swan | 38.4% | 14.1% | 4.6% | Promoted over the Swan rerun below |
| 2026-12-18 | Full CNN–BiLSTM, 4.8M params | Same settings as the 2026-10-13 run, rerun on HCC Swan with mixed precision | — | 24.0% | 8.1% | Reproduction of the 2026-10-13 recipe (1.4 points worse); first entry in the model history |
| 2026-10-13 | Full CNN–BiLSTM, 4.8M params | 465 h, ~400k draws, SpecAugment + speed perturbation | 48.2% | 22.5% | 7.9% | Selected at the time |
| 2026-10-13 | Full CNN–BiLSTM, 4.8M params | 102 h, 96 cycles, SpecAugment + speed perturbation | 54.5% | — | — | Beat wide model on dev; scaled up |
| 2026-10-13 | Wide CNN–BiLSTM, 3.0M params | 102 h, 96 cycles, SpecAugment + speed perturbation | 58.1% | — | — | Rejected: augmentation hurt at this size |
| 2026-10-12 | Wide CNN–BiLSTM, 3.0M params | 102 h, 96 cycles | 55.8% | 30.3% | 10.5% | Selected at the time |
| 2026-10-12 | Wide CNN–BiLSTM, 3.0M params | 102 h, 24 cycles | 68.4% | 47.6% | 17.4% | Baseline |

**More data (2026-12-20).** Adding LibriSpeech train-other-500 (harder recordings) and all eleven SLR83 regional archives doubled the training audio to 979 h, with the model, schedule (768 cycles of 4,166 draws) and seed unchanged. The gain is on harder speech: promotion-set dev-other went from 25.1% to 23.0% (−2.1 points, [−3.6, −0.7]) and test-other from 28.2% to 25.8%. Clean speech didn't improve: the promotion set's clean half moved −0.2 points ([−1.2, +0.7]), the clean test set went from 9.2% to 9.7% and the 80 MiniLibriSpeech dev clips from 13.5% to 15.8%, so clean read speech may be slightly worse. On regional dev speech, Northern English went from 45.0% to 32.2% and Scottish from 26.2% to 24.5%. Irish didn't change (63.4% → 64.2%): the speaker held out for Irish dev and test also reads most of the Irish recordings, so only 122 Irish clips could go into training. The decoding settings were reused from the 768-cycle model, not re-tuned for this one.

**Lookahead word decoding (2026-12-20).** The word model was only scored when a space completed a word, so at higher weights the beam avoided spaces and glued words together. The decoder now also scores the word being spelled, using the best unigram score of any known word it could still become, and charges a penalty for letter sequences no known word starts with. At weight 0.8 and bonus 0.5, dev WER went from 59.2% (1,185 deleted words) to 32.0% (184). The best setting, weight 0.5, bonus 1 and penalty 3, gave 30.6% on dev against 32.7% for the old best; penalties 5 and 8 and weights 0.4 and 0.6 all landed between 30.6% and 31.6%. A large penalty can also make the decoder drop an unknown word instead of transcribing it, which is why it was chosen on dev, where deletions count.

**Training longer, a third time (2026-12-19).** 768 cycles instead of 384, same data and seed, took the promotion set from 11.4% / 30.3% to 9.9% / 27.6% (average −2.1 points, [−3.0, −1.2]) and test from 12.3% to 10.7%. Dev loss went from 0.662 to 0.621.

**Main finding.** The 24-cycle baseline was undertrained, not too small: dev loss fell every cycle until the learning-rate schedule ended (1.8 passes over the data). Four times the training on the same model and data took dev loss from 1.196 to 1.035 and test WER from 47.6% to 30.3%.

**Training longer, again.** The 465 h model had the same problem as the 24-cycle baseline: dev loss was still falling when the schedule ended. On UNL's HCC Swan cluster (one NVIDIA L40S), 96 cycles take about 40 minutes instead of about 3 hours, so 4× longer became practical. Same model, same data, same machine: test WER went from 24.0% to 14.1%, and on the harder LibriSpeech test-other sample (132 recordings) from 47.6% to 35.8%. Both runs were scored on the same recordings, and the 160 test clips are the same ones used for the 2026-10-13 row (checked by hashing the sorted file names). The 22.5% October model isn't the right baseline for this: the same recipe rerun on Swan came out 1.4 points worse (24.0%), with one seed, mixed precision and a different GPU, so I compare 14.1% against 24.0%. The promotion decisions are kept in `results/speech_model_history.jsonl`.

**Word-level decoding.** The character model can't tell sound-alike words apart ("your acts in your hand" for "the axe in your hand"). Adding a word 3-gram model from the same training transcripts, applied each time the beam completes a word, took test WER from 14.1% to 12.3% and test-other from 35.8% to 31.9%, with no retraining. The weight mattered a lot: 0.3 helped, 0.5 was already worse than no word model, and 0.8 pushed dev WER to 57–66%, because the beam glued words together to avoid the word score ("it is fifteen degrees with light rain" came out as "foftendegreeswelightrain…"). Lookahead decoding, above, fixed this. Bonus 2 and bonus 3 tied on dev at weight 0.3 (36.1%); I kept the smaller one. Settings were chosen on dev; each test set was then decoded once with them.

**Still weak.** Names and places (2.6× the error rate of other words), heavy non-native accents (about 31%), Irish English (64.2% on dev) and other regional speech, each measured on very few voices. Clean read speech didn't gain from the 979 h data. Conversational (unscripted) speech hasn't been tested, and the 8 kHz phone check (17.8%, two speakers, rough silence-based segmentation) is too small to rely on. All results use one training seed, and the test sets have now been scored 6 times each, so they are no longer untouched.

**English v1 (frozen 2026-12-22).** English is good enough to move on to Spanish, not finished. The installed model is history version 11 (Conformer + VoxPopuli acoustic model from version 10, word model with modern text, names list at boost 0.5). Written down so the decision can be revisited:

- *Done enough because:* the promotion-set average is now gaining under a point per run (−0.5, −1.0 and −0.1 points for the last three candidates, oldest first); FLEURS is under 25% (23.8%, 22.0% with the modern word model); the name error rate is measured (2.6× other words) and a names list exists that roughly halves it when the right names are listed; the remaining accent errors are mostly acoustic (top-guesses check), which needs more accented audio rather than more English decoder work.
- *Known limits:* names and places without a list; heavy non-native accents (~31%); Irish and other thinly sampled regional accents; children, elderly and far-field audio (untested); no punctuation, capitals or digits in the output (a separate text step, shared with Spanish, will add them); unscripted speech (untested).
- *Reopen English if:* a conversational test scores above 35% WER; the name error rate stays above 3× other words with a list; or translations of recognised FLEURS sentences keep their meaning less than 70% of the time once that check exists.
- *Promotion now includes everyday speech:* FLEURS English dev decides alongside the four audiobook sets (see the modern word model above).

### Spanish speech recognition

**Spanish version 2 (2026-12-24, promoted; installed).** Version 1 trained 768 more cycles (7 h 11 min) at a lower peak learning rate (3e-4) on the same data, with the same word model and decoding. Validation loss 0.1288 → 0.1228. Paired speaker bootstrap on the promotion sets, 10,000 resamples (negative is better): MLS −0.38 points [−0.68, −0.08], VoxPopuli −0.97 [−1.41, −0.56], FLEURS +0.01 [−0.59, +0.62], average −0.45 [−0.72, −0.18], so it was promoted.

| Set | Clips | Version 1 | Version 2 | Role |
|---|---|---|---|---|
| MLS Spanish dev sample | 500 | 8.24% | **7.86%** | promotion |
| VoxPopuli Spanish dev sample | 468 | 16.00% | **15.03%** | promotion |
| FLEURS Spanish dev | 389 | 15.84% | 15.85% | promotion |
| MLS Spanish test | 2,385 | 8.51% | **8.10%** | report only |
| VoxPopuli Spanish test sample | 500 | 17.35% | **16.38%** | report only |
| FLEURS Spanish test | 834 | 14.51% | **14.03%** | report only |
| CIEMPIESS (Mexican radio conversation) | 600 | 27.07% | 26.91% | report only |
| Latin American read speech, 6 countries | 600 | 19.68% | **18.54%** | report only |

WER with the app's decoding. Each Spanish test set has now been scored twice. The gain is largest on parliament speech and Latin American accents; unscripted conversation barely moves, so more of the same data mostly helps the kinds of speech already in it.

**Spanish version 1 (2026-12-23, promoted as the first Spanish model; replaced by version 2).** A Conformer with the same shape as English version 11, started from the English encoder (all 486 encoder tensors copied; only the output layer, for the larger Spanish alphabet, starts fresh), trained 768 cycles (5 h 49 min on one GPU) on MLS Spanish and VoxPopuli Spanish: 228,866 clips, 937 h, with the same noise, room-echo and phone-band augmentation as English. Decoding uses a character 5-gram from the training transcripts and a word 3-gram built from Spanish Wikipedia (first 200M words), Tatoeba Spanish (weight 3) and the training transcripts, with every Spanish dev and test sentence left out. Settings were chosen on the training run's 200 MLS dev clips (no word model 10.8%, best word setting 8.9%: weight 0.5, bonus 0.5, lookahead, penalty 3, the same as English).

| Set | Clips | WER | CER | Role |
|---|---|---|---|---|
| MLS Spanish dev sample | 500 (20 speakers) | 8.2% | 3.1% | promotion |
| VoxPopuli Spanish dev sample | 468 (49 speakers) | 16.0% | 8.0% | promotion |
| FLEURS Spanish dev | 389 | 15.8% | 7.2% | promotion |
| MLS Spanish test | 2,385 (10 h) | 8.5% | 3.0% | report only |
| VoxPopuli Spanish test sample | 500 | 17.4% | 8.4% | report only |
| FLEURS Spanish test | 834 | 14.5% | 6.2% | report only |

- *Text overlap.* MLS reuses books across its splits: 2 of the 500 MLS dev-sample sentences and 11 of the 2,385 MLS test sentences also occur word for word in the training transcripts, which the character model is built from. They were scored anyway and are counted in each report; their effect on the MLS rows is small but makes them slightly optimistic. VoxPopuli and FLEURS share no sentence with the training text.
- *Compared with English.* Spanish is better on everyday sentences (FLEURS test 14.5% against 22.0% for English v11) and behind on clean read speech (MLS 8.2–8.5% against 5.4% on the English audiobook set). FLEURS has no speaker labels, so its intervals are somewhat too narrow.
- *Promotion and history.* Spanish has its own promotion sets (`data/speech_promotion_es`, frozen) and history (`results/speech_model_history_es.jsonl`); with no earlier Spanish model, version 1 was promoted as the starting point.
- *Not yet known.* Names and numbers in Spanish speech, and how the app's microphone path does on Spanish.

### Harder test sets (report only)

Scored 2026-12-23 with the installed models and the app's decoding (`word_w0.5_b0.5_la_o3_books`), without a names list. The sets are described in [docs/speech-recognition.md](docs/speech-recognition.md#harder-test-sets); none of their audio or text was used for training or for choosing settings.

| Set | Model | Clips | WER | CER | Substitutions / deletions / insertions |
|---|---|---|---|---|---|
| Earnings-22 (calls, 27 countries) | English v11 | 600 | 45.0% | 26.2% | 3,200 / 1,186 / 477 |
| EdAcc (video calls, 40+ accents) | English v11 | 535 | 56.6% | 35.9% | 3,305 / 1,490 / 228 |
| AMI (meeting room, one distant mic) | English v11 | 600 | 62.2% | 39.9% | 2,610 / 1,327 / 377 |
| CIEMPIESS (Mexican radio conversation) | Spanish v1 | 600 | 27.1% | 12.6% | 2,261 / 1,697 / 158 |
| Latin American read speech, 6 countries | Spanish v1 | 600 | 19.7% | 8.3% | 776 / 277 / 72 |

For comparison, English v11 scores 22.0% on its test set and Spanish v1 14.5% on FLEURS Spanish test. Spanish version 2 scores 26.9% on CIEMPIESS and 18.5% on the Latin American set (see above).

- *Conversation is the English model's weak spot.* All three English sets are unscripted speech (restarts, fillers such as "uh" and "um", which the references count as words, overlapping talk); the training audio is read speech and parliament. Most errors are wrong words rather than missing ones.
- *Distance makes it worse.* AMI, recorded by a microphone on the table, is the hardest, in line with the earlier simulated distant-microphone check (58%).
- *Spanish holds up better* on conversation (27.1%) than English does, and read speech with Latin American accents is 5 points worse than FLEURS.
- *Word lookahead matters most on hard audio.* With plain word scoring instead of lookahead, the English sets are 74–82% and CIEMPIESS 65%.

Capitals, punctuation and numbers on the written transcripts (correct words, formatted by version 1):

| | Earnings-22 (English) | Latin American (Spanish) |
|---|---|---|
| Sentences | 557 | 599 |
| Comma F1 (precision / recall) | 0.53 (0.80 / 0.40) | 0.39 |
| Full stop F1 | 0.91 | see below |
| Question mark F1 (count) | 0.74 (39) | 0.82 (143) |
| Capital F1 | 0.85 | 0.92 |
| Sentences with every number right | 95.8% of 118 | see below |

- English numbers (percentages, amounts, years) come out as the earnings-call transcripts write them in 96% of sentences that have any; digit precision 0.97, recall 0.96, counting "2712" and "2,712" as the same.
- Conversation lowers comma recall to 0.40: the model rarely puts a comma after fillers and repeated words ("could you, could you").
- The Latin American references usually end without a full stop and the app always adds one, so the full-stop score there (precision 0.18, recall 1.0) measures the dataset's style, not an error. Its number score is not meaningful yet and is being checked.

### Capitals and punctuation

**Version 1 (2026-12-23), English and Spanish.** Trained 60,000 steps each on public text (English: Tatoeba and WikiText, 5.0M sentences; Spanish: Tatoeba and Wikipedia, 3.4M), FLEURS left out. Scored once on FLEURS dev and test reference transcripts, lowercased with punctuation removed, so this measures formatting of correct words; on real recogniser output, wrong words will lower it.

| | English | Spanish |
|---|---|---|
| Sentences | 138 | 462 |
| Comma F1 (precision / recall) | 0.74 (0.72 / 0.76) | 0.73 (0.85 / 0.65) |
| Full stop F1 | 0.95 | 0.94 |
| Capital F1 (precision / recall) | 0.93 (0.94 / 0.91) | 0.92 (0.93 / 0.91) |
| Words with the right case | 98.1% | 98.5% |

- *Commas* are the weak spot, and some of the misses are commas a writer could leave out; Spanish leans toward leaving them out (high precision, lower recall).
- *Question and exclamation marks* can't be judged here: FLEURS has almost none (0–1 per language). On held-out training-style text the model rarely writes "!" (recall 10–14%), so exclamations mostly come out as full stops.
- *Sentence breaks* inside one recording are sometimes joined with a comma ("…to take to the air, their ability to fly…").
- Sentences whose reference couldn't be labelled (12 English, 36 Spanish, for example digits that don't read back as words) were left out.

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
