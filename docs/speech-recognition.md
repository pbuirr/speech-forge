# Speech recognition

English speech-to-text with a CNN + BiLSTM acoustic model trained with CTC, decoded with prefix beam search, a character n-gram language model and a word n-gram language model. Everything is trained locally from the data below.

## Model

```
audio (16 kHz) → log-Mel (80 × T, 10 ms frames)
  → 3 conv blocks (Mel 80 → 10, time ÷2)
  → 3 bidirectional LSTM layers (256 per direction, residual + LayerNorm)
  → linear → characters (CTC)
```

- Code: `linguaforge/speech/features.py`, `model_ctc.py`, `train.py`, `decode.py`, and `linguaforge/core/lm.py`.
- Sizes: `compact` (0.8M parameters), `wide` (3.0M) and `full` (4.8M). The selected model is `full`.
- Output units are characters (a–z, space, apostrophe, hyphen), so there's no fixed word vocabulary.
- Decoding: beam width 10, character 5-gram stupid-backoff LM built from the training transcripts only, LM weight 0.2, per-character reward 0.2.
- Word model: a word 3-gram model built from the same training transcripts, with a small reward per word so it doesn't just favour fewer words. With lookahead (`--word-oov-penalties`), the word being spelled is also scored, using the best unigram score of any known word it could still become, and letter sequences no known word starts with get a penalty. Without lookahead the beam could avoid the word score by leaving out spaces, which glued words together at higher weights. The app uses weight 0.5, bonus 1 and penalty 3 (mode `word_w0.5_b1_la_o3`), chosen on dev.

## Data

| Use | Data | Notes |
| --- | --- | --- |
| Training | LibriSpeech train-clean-100, train-clean-360 and train-other-500, Mini LibriSpeech, all eleven SLR83 regional archives | 292,332 recordings, 979 h, 2,368 speakers; audiobook speech plus 18.9 h of UK/Irish regional speech (Southern, Northern, Scottish, Welsh, Midlands and 122 Irish clips) |
| Dev (choosing) | 80 Mini LibriSpeech + 95 SLR83 recordings | 175 recordings; speakers never in training |
| Real-world (reporting) | Speech Accent Archive: native speakers english10, english20, ... english650 and the first 5 speakers of 12 other first languages, all reading the same paragraph; FLEURS English test | ordinary microphones, many accents, never trained on; `prepare_realworld_english.py`, audio not in git (CC BY-NC-SA) |
| Promotion (deciding) | 162 LibriSpeech dev-clean + 198 dev-other recordings, 60 speakers | in no training or dev set; `data/speech_promotion/` |
| Test (reporting) | 160 LibriSpeech test-clean recordings, 4 each from 40 speakers | frozen by hash before any candidate was scored; leaves out clips under 1 s or over 18 s and text with digits or symbols, so not comparable with published full test-clean WER |
| Challenge only | LibriSpeech test-other sample, 26 VoxPopuli parliamentary clips | never used for training or choosing |

Every split is speaker-disjoint. The test sample was picked by hashing file names, not by looking at model output, and its manifest hash is recorded in each report.

## Training

- Learning rate: linear warmup, then cosine decay (peak 1e-3).
- Each "cycle" draws a fixed number of utterances with replacement. Cycles aren't full passes over the data.
- Batches are bucketed by length to cut down on padding.
- SpecAugment: 2 frequency masks and 2 time masks, filled with the utterance mean.
- Speed perturbation at 0.9 / 1.0 / 1.1. The slowed and sped-up features are cached separately.
- Mixed precision is available on CUDA (`--amp`). The selected run used it; the October run on the RTX 3050 didn't.
- Checkpoints save model, optimizer, sampler and RNG state, so a resumed run matches an uninterrupted one exactly (there's a test for this).

The selected run: 768 cycles × 4,166 utterances (about 3.2M draws, roughly 11 passes over the 979 h data), batch size 16, seed 839, on one GPU on UNL's HCC Swan cluster, in about 6.4 hours. Training features were computed on the fly (`--no-train-feature-cache --num-workers 8`) rather than cached, and the job asked for 128 GB of memory (peak 68 GB). The earlier October run used 96 cycles on an RTX 3050 (8 GB). Each run's settings and command are saved in its `evaluation.json` and `results/<run>_train_config.json`.

## What changed the results

1. **Training length.** The first model's dev loss was still dropping when the learning-rate schedule ended. Training the same model 4× longer took test WER from 47.6% to 30.3%.
2. **Augmentation needs capacity.** SpecAugment and speed perturbation made the 3.0M model worse on dev (55.8% → 58.1%) but helped the 4.8M model (54.5%). The smaller model was already short on capacity.
3. **More data.** Adding train-clean-360 (102 h → 465 h) with the 4.8M model gave 48.2% dev and 22.5% test WER.
4. **Training length, again.** That model was also stopped early. On the Swan cluster, a rerun of the 96-cycle recipe scored 24.0% test WER (1.4 points worse than the October run: one seed, mixed precision, a different GPU). Training 4× longer on the same machine took that to 14.1%, and dev WER to 38.4%.
5. **Word decoding.** A word 3-gram model in the decoder took test WER to 12.3% with no retraining.
6. **Training length, a third time.** 768 cycles instead of 384: test 10.7%, promotion set 9.9% clean / 27.6% other.
7. **Lookahead word decoding.** Scoring the partial word removed the word gluing and took the promotion set to 9.4% / 25.1% and test to 9.2%, with no retraining.
8. **More varied data.** Adding train-other-500 and all SLR83 regions (979 h): promotion set 9.2% / 23.0%, test-other 25.8%, Northern English dev 45.0% → 32.2%. Clean speech didn't improve (test 9.7%).

The full table is in [RESULTS.md](../RESULTS.md).

## Limitations

- English read speech only. On regional dev speech the current model scores 24.5% (Scottish), 32.2% (Northern English) and 64.2% (Irish). All three regions' dev recordings share one anonymous speaker code in SLR83, so each number rests on very few voices. Irish has only 122 training clips.
- Clean read speech didn't improve with the 979 h data, and may be slightly worse (test 9.2% → 9.7%).
- The test sets have been scored 6 times each, so they are no longer untouched; promotions use the promotion set.
- Noisy, spontaneous and conversational speech hasn't been tested on real recordings.
- Every result comes from one training seed.
- The dev set is mostly regional speech, so dev WER runs much higher than test WER. It's for comparing models, not for reporting accuracy.

## Reproducing

```bash
python scripts/speech/acquire_librispeech.py --archive train-clean-100
python scripts/speech/acquire_librispeech.py --archive train-clean-360
python scripts/speech/download_speech_dialects.py
python scripts/speech/prepare_scaled_speech.py --splits train-clean-100 train-clean-360 --output data/speech_scale/460h
python scripts/speech/prepare_fresh_speech_test.py
python scripts/speech/acquire_librispeech.py --archive dev-clean
python scripts/speech/acquire_librispeech.py --archive dev-other
python scripts/speech/prepare_promotion_set.py \
    --exclude-manifest data/speech_scale/460h/train.tsv --exclude-manifest data/speech_scale/460h/dev.tsv

# the selected run: 979 h, 768 cycles, mixed precision (about 6.4 h on one Swan GPU).
# --train-limit must be above the 292,332 training rows or the set is silently cut.
python scripts/speech/train_real_speech.py --data data/speech_scale/980h \
    --metadata data/speech_scale/980h/metadata.jsonl --output data/training/asr_swan_980_x8 \
    --architecture full --epochs 768 --samples-per-epoch 4166 --batch-size 16 \
    --train-limit 400000 --eval-limit 200 --train-max-duration 18 --eval-max-duration 18 \
    --bucket-batches --spec-augment --speed-perturb --amp --device cuda --skip-test --seed 839 \
    --no-train-feature-cache --num-workers 8
# the 465 h runs used --data data/speech_scale/460h --train-limit 200000, cached
# features, and --epochs 384 (x4) or 768 (x8)

# next data set (about 980 h): add train-other-500 and every SLR83 region.
# Dev, test and the promotion set's speakers stay out of training.
python scripts/speech/acquire_librispeech.py --archive train-other-500
python scripts/speech/download_speech_dialects.py --all
python scripts/speech/prepare_dialect_speech.py --librispeech-from-mixed data/speech_dialects/mixed \
    --archives all --train-prompts heldout --output data/speech_dialects/mixed_all
python scripts/speech/prepare_scaled_speech.py --previous data/speech_dialects/mixed_all \
    --splits train-clean-100 train-clean-360 train-other-500 --output data/speech_scale/980h

# choose decoding on dev: character LM settings, then the word model sweep
python scripts/speech/evaluate_speech_decoding.py --directory data/training/asr_swan_460_x4 \
    --split dev --limit 175 --lm-order 5 --mode compare --output results/asr_swan_460_x4_dev_lm5.json
python scripts/speech/evaluate_speech_decoding.py --directory data/training/asr_swan_460_x4 \
    --split dev --limit 175 --lm-order 5 --mode word \
    --word-weights 0.3 0.5 0.8 --word-bonuses 0.5 1 2 --output results/asr_swan_460_x4_dev_word.json
python scripts/speech/evaluate_speech_decoding.py --directory data/training/asr_swan_460_x4 \
    --split dev --limit 175 --lm-order 5 --mode word \
    --word-weights 0.1 0.2 0.3 --word-bonuses 2 3 4 --output results/asr_swan_460_x4_dev_word2.json

# score the frozen test set with the chosen settings
python scripts/speech/evaluate_speech_decoding.py --directory data/training/asr_swan_460_x4 \
    --manifest data/speech_scale/fresh_test/test.tsv --metadata data/speech_scale/fresh_test/metadata.jsonl \
    --limit 160 --lm-order 5 --mode word --word-weights 0.3 --word-bonuses 2 \
    --output results/asr_swan_460_x4_fresh160_word.json

# promote and install (see "Improving the model over time" below; this run was
# promoted on the test sets, before the promotion set existed)
python scripts/speech/install_local_speech.py --directory data/training/asr_swan_460_x4 \
    --development-report results/asr_swan_460_x4_dev_word2.json \
    --test-report results/asr_swan_460_x4_fresh160_word.json \
    --mode word_w0.3_b2 --output checkpoints/best.pt
```

Run any script with `--help` for the full option list.

## Word model from the LibriSpeech text corpus

`build_word_lm.py` counts word trigrams over the LibriSpeech language-model corpus (OpenSLR 11, about 800M words from public-domain books, with LibriSpeech's dev and test books already removed) plus the training transcripts, and saves them as one `.npz` file (`linguaforge.core.compact_lm`). It scores exactly like the transcript-only `NgramLM` (a test compares 2,000 random queries), but keeps n-grams as sorted int64 keys, so counting runs in vectorised chunks and the model loads in seconds. Every corpus sentence that equals, or shares eight consecutive words with, a sentence of a manifest passed with `--exclude` is dropped; pass every promotion, test and real-world manifest. Evaluate with `--word-lm`; `install_local_speech.py` copies the file beside the installed model as `best.wordlm.npz`, checked by its sha256. Decoding modes that use it end in `_books` (for example `word_w0.5_b0.5_la_o3_books`), so they are never confused with the same weights on the transcript-only model.

## Conformer model

`--architecture conformer` trains a Conformer encoder (Gulati et al., 2020) with the same CTC output, character tokenizer, decoder and app integration: d_model 256, 16 blocks, 4 attention heads, convolution kernel 31, about 26M parameters (`conformer-small`: d_model 144, about 9M). Two stride-2 convolutions reduce time fourfold, so it needs `--time-reduction 4`. It uses absolute sinusoidal positions and LayerNorm in the convolution module, and masks padded frames in every layer, so an utterance's output doesn't depend on what it's batched with. Conformers need a long learning-rate warmup: `--warmup-steps` (the CNN/BiLSTM runs used 30). Checkpoints record `model_type`; older ones load as the CNN/BiLSTM.

Fourfold reduction leaves 25 output frames per second, and CTC needs one per character plus one between repeated letters, so very fast speech can't be aligned (worse for speed-perturbed copies at 1.1×). The trainer drops such clips before training and records how many in `dropped_too_fast_for_ctc`; at twofold reduction none are dropped in practice. Clip durations are remembered in `clip_durations.json` in the data folder, keyed by file size and modification time, because opening all 292k clips on Swan's shared storage took about an hour.

## Noise, echo and phone audio

Training can mix three waveform effects into each draw, each with its own probability (`linguaforge/speech/wave_augment.py`): background noise at a random speech-to-noise ratio (`--noise-prob`, `--noise-snr 5 20`), room echo from a random impulse response aligned on its direct path (`--reverb-prob`), and telephone audio: 8 kHz, 300-3400 Hz, 8-bit mu-law (`--phone-prob`). `download_rirs_noises.py` fetches OpenSLR 28 (Apache 2.0) and writes `data/augment/rirs.txt` (simulated rooms) and `noises.txt` (point-source noises) for `--rir-list` and `--noise-list`. The effects change on every draw, so they need `--no-train-feature-cache` and `--samples-per-epoch`; draws come from torch's per-worker generator, so a run repeats under the same seed. The settings are stored in the checkpoint and a resume must match them. Evaluation audio is never altered.

## VoxPopuli English

`import_voxpopuli.py` converts VoxPopuli English (European Parliament speeches, CC0; the Parquet files of `facebook/voxpopuli` on Hugging Face) to 16 kHz FLAC. It needs `pyarrow` (`pip install -e .[import]`). Speakers in the English test split or the accented test set never reach training. Clips whose transcript would lose letters or digits in normalisation are dropped rather than trained on a shortened text, and training clips must be 1-18 s. Two report-only sets come out of it: `accented.tsv`, a fixed sample per accent of the 15-accent non-native test (all of it in `accented_full.tsv`), and `test.tsv`, a fixed sample of the English test split. Samples are fixed by a hash of each clip id. `--combine-with data/speech_scale/980h --combined-output DIR` writes a training folder with the 980 h training list plus VoxPopuli and the same dev and test.

## Noisy test set

`prepare_noisy_english.py` copies each promotion clip once under one of four conditions in turn: recorded background noise at 0-15 dB, a recorded room, telephone audio, or room plus noise. The noises and rooms are the real recordings in OpenSLR 28 (`real_rirs_isotropic_noises`), which training never uses; training draws only simulated rooms and point-source noises. Draws are fixed by the seed and the clip's position, and the set is frozen: a rebuild that would change the audio stops. It shows whether noise training helps on audio the clean sets can't represent. It is part of the promotion check (next section's rule): a candidate must also hold up on it.

## Top guesses, names and modern text

**Top guesses.** `prefix_beam_search_nbest` returns the whole final beam as (text, score) pairs, best first; `prefix_beam_search` is its first entry. `evaluate_speech_decoding.py --nbest K` stores each clip's top K and reports the *oracle* WER, the best any of them reaches. The gap between the 1-best and the oracle is what better ranking (a better word model, a names list) could recover; the rest needs a better acoustic model. `--beam-width` widens the search and `--prune-margin` skips characters far below a frame's best, which keeps wide beams fast.

**Name error rate.** `score_named_words.py` takes a saved report and the cased source transcripts (FLEURS keeps them in `raw/<split>.tsv`) and tags each reference word as a name (capitalised inside a sentence, or a capitalised first word that the transcripts also capitalise mid-sentence and never write in lower case), a number word, or other. It reports the error rate of each kind separately, because WER counts a wrong "the" the same as a wrong "Lincoln". Tagging uses no outside name list, so it errs low.

**Names list.** The decoder can favour a list of words (`linguaforge/speech/bias.py`, `bias=` and `bias_boost=`): while the word being spelled could still become a listed word it gets a bonus per character, the bonus stays if the word is completed and disappears if the spelling leaves the list, and listed words skip the out-of-vocabulary penalty. In the app, the list is `data/speech_names.txt` (one name or place a line, `#` for comments, not in git) plus words the user typed in corrections that the recogniser had missed and that aren't ordinary words of the word model; both are re-read when they change. The installed decoder's `bias_boost` turns it on. To measure it fairly, `score_named_words.py --write-bias-lists` writes per-clip lists that hide each clip's own names among names from other clips (100 in all), and `--decoys-only` lists that hold none of them; `evaluate_speech_decoding.py --bias-lists FILE --bias-boosts ...` scores both. Never put the Speech Accent Archive paragraph's words in a list or a word model: it is a test set.

**Modern text.** `download_lm_text.py` fetches Tatoeba sentences (everyday speech, CC BY 2.0 FR) and WikiText-103 (Wikipedia, CC BY-SA 3.0), or for Spanish Tatoeba and Spanish Wikipedia, and writes normalised sentences. Sentences whose normalisation would lose words (digits, symbols) are dropped. `build_word_lm.py --extra-corpus PATH[:MAX_WORDS[:WEIGHT]]` adds them to the book corpus, with counts multiplied by WEIGHT so a small corpus isn't drowned out; the same 8-word overlap rule drops any sentence close to an evaluation sentence. `--max-words 0` leaves the English books out.

## Spanish

The same pipeline runs for Spanish with `--language es` where a script takes it.

- **Alphabet.** `CharTokenizer("spanish")` is the English set plus á é í ó ú ü ñ; ¿ ¡ and other punctuation become spaces. English tokenizers and checkpoints are unchanged.
- **Numbers.** Transcripts may write numbers as digits, which a character model can't learn from. `linguaforge/speech/numbers_es.py` spells them out only where the reading is certain: "21" can be "veintiuno", "veintiún" or "veintiuna", and "200" "doscientos" or "doscientas", depending on the noun that follows, so those are left alone, as are decimals, separators, ordinals and times; years after "en", "de", "año" and similar are spelled. A transcript that still has digits is dropped, never guessed.
- **Data.** `download_hf_parquet.py` fetches a Hugging Face dataset folder (`facebook/voxpopuli` es, `facebook/multilingual_librispeech` spanish). `import_voxpopuli.py --language es` imports VoxPopuli Spanish with its validation split as `dev.tsv`; `--hold-out-speakers` takes other test metadata (the English VoxPopuli test) whose speakers must also stay out of training, since members of parliament speak both languages. `import_mls.py` imports Multilingual LibriSpeech (about 900 h of Spanish audiobooks; its splits are speaker-disjoint) from the Parquet release or an extracted OpenSLR folder. `prepare_fleurs.py --fleurs-language es_419` builds frozen FLEURS dev and test sets, comparable with English FLEURS.
- **Training.** `train_real_speech.py --language es` uses the Spanish alphabet and refuses clips whose metadata says another language. `--init-encoder <English best.pt>` starts from our own English model: every weight with the same shape is copied, and only the output layer, one row per character, starts fresh. It must be the same architecture and time reduction.
- **Word model.** Build it from Spanish text only: `build_word_lm.py --max-words 0 --tokenizer <Spanish tokenizer> --extra-corpus data/lm/text/wikipedia_es.txt.gz --extra-corpus data/lm/text/tatoeba_es.txt.gz::3`.
- **Choosing settings and promotion.** Decoder settings are chosen on the training run's own dev manifest (`data/training/<run>/dev.tsv`, 200 MLS dev clips). `prepare_spanish_promotion.py --exclude-manifest data/training/<run>/dev.tsv --exclude-manifest data/training/<run>/test.tsv` freezes up to 500 clips each of MLS, VoxPopuli and FLEURS Spanish dev, spread evenly over speakers and never overlapping the tuning clips, in `data/speech_promotion_es`. `promote_speech_model.py --language es` decides on those three sets and records in `results/speech_model_history_es.jsonl`; reports carry the language the model was trained for, so a Spanish model can't enter the English history or the other way round. MLS, VoxPopuli and FLEURS Spanish test stay report-only. The first Spanish model is promoted as the starting point; later ones must beat it like English ones do.
- **App.** Install to its own folder (`install_local_speech.py --output checkpoints/es/best.pt`) and start the app with `--asr-checkpoint checkpoints/es/best.pt --asr-tokenizer checkpoints/es/best.tokenizer.json --asr-language es`.

## Harder test sets

The other sets are mostly read speech. `prepare_extra_tests.py` builds five report-only sets from public corpora, each testing something they don't. They are never used for training or for choosing settings, and they are listed in `linguaforge/speech/overlap.py`, so corrections and LM text that match them are dropped like the other test sets.

| Set | What it tests | Source (license) |
|---|---|---|
| `edacc` | English video calls between friends; 40+ first and second-language accents (Nigerian, Kenyan, Indian, Jamaican, Spanish, Vietnamese …) | Edinburgh International Accents of English (CC BY-SA 4.0) |
| `ami` | English meetings recorded by one microphone on the table | AMI, single distant microphone (CC BY 4.0) |
| `earnings22` | English earnings calls from 27 countries; written transcripts with digits and punctuation | Earnings-22 (CC BY-SA 4.0) |
| `ciempiess` | Mexican Spanish radio conversations | CIEMPIESS test (CC BY-SA 4.0) |
| `latam` | Read Spanish from Argentina, Chile, Colombia, Peru, Puerto Rico and Venezuela; written transcripts | Google crowdsourced, OpenSLR 61 and 71–75 (CC BY-SA 4.0) |

Each split has at most 600 clips of 1–20 s, spread over speakers by a fixed hash, so a rerun picks the same clips. Speech transcripts are lowercased with digits read out as words; a clip whose number has no certain reading, or whose transcript marks overlap, foreign words or inaudible parts, is left out. The original text stays in `raw/<split>.tsv`, so `evaluate_punctuation.py --raw` can score capitals, punctuation and numbers on Earnings-22 and the Latin American set.

```bash
python scripts/speech/download_hf_parquet.py --dataset edinburghcstr/edacc --folder data --output data/testsets_raw/edacc
python scripts/speech/download_hf_parquet.py --dataset edinburghcstr/ami --folder sdm --only test validation --output data/testsets_raw/ami
python scripts/speech/download_hf_parquet.py --dataset distil-whisper/earnings22 --folder chunked --output data/testsets_raw/earnings22
# CIEMPIESS: corpus/files/metadata_test.tsv and corpus/speech/test.tar.gz from
#   huggingface.co/datasets/ciempiess/ciempiess_test into data/testsets_raw/ciempiess_test/
# Latin American Spanish: line_index_{female,male}.tsv and <code>_{female,male}.zip from
#   openslr.org/resources/{61,71,72,73,74,75}/ into data/testsets_raw/latam/<code>/ (es_ar, es_cl, ...)
python scripts/speech/prepare_extra_tests.py --corpus edacc        # and ami, earnings22, ciempiess, latam
python scripts/speech/evaluate_speech_decoding.py --directory <run> --manifest data/testsets/edacc/test.tsv \
    --metadata data/testsets/edacc/metadata.jsonl --split edacc_test ...   # the app's decoding settings
```

## Capitals and punctuation

`train_punctuation.py` trains, per language, a small model that reads the recogniser's lowercase words and predicts for each word whether it starts with a capital (or is all capitals, or mixed like "iPhone") and which mark follows it (none , . ? !). It's a two-layer bidirectional LSTM over word embeddings (the 60,000 most common words) plus hashed character 3–5-grams, so unseen words and names still get a guess; about 200 MB on disk. Training text comes from public sentences (`prepare_punctuation_data.py`: Tatoeba and WikiText for English, Tatoeba and Wikipedia for Spanish, about 5M and 3.4M sentences) with numbers spelled out the way they are spoken. Sentences whose numbers can't be read out are skipped, and every FLEURS dev and test sentence is left out. Training joins one to three sentences into a window, as a recording often holds several.

`evaluate_punctuation.py` scores it on FLEURS dev and test transcripts, which it never saw: the original text is lowercased and stripped of punctuation, formatted, and compared word by word. The installed copies are `checkpoints/punctuation_en.pt` and `checkpoints/punctuation_es.pt`.

```bash
python scripts/speech/prepare_punctuation_data.py --language en     # data/punctuation/en
python scripts/speech/train_punctuation.py --language en --device cuda
python scripts/speech/evaluate_punctuation.py --language en \
    --checkpoint data/training/punctuation_en/best.pt --output results/punctuation_en_fleurs.json
cp data/training/punctuation_en/best.pt checkpoints/punctuation_en.pt
```

## Improving the model over time

A new model only replaces the one the app uses if it does clearly better on the **promotion set**. The test sets are kept for reporting and never decide. Every decision, kept or not, is added to `results/speech_model_history.jsonl`, so earlier models can always be traced and restored.

**Promotion set.** `prepare_promotion_set.py` takes up to 6 clips per speaker from LibriSpeech dev-clean and dev-other, ranked by a salted hash of the clip name. Clips must be 1-18 s long and their text must survive normalisation; model results play no part. Speakers found in the training or dev data passed with `--exclude-manifest` are left out (the regional dev and test sets use some dev-clean speakers). The selection is frozen: if a rerun would pick different clips, the script stops. `selection.json` stores each set's content fingerprint.

**Fingerprints.** A content fingerprint is the sha256 of the sorted `clip name<TAB>transcript` lines. It doesn't depend on where the audio is stored, so the same clips give the same value on the PC and on Swan. Reports, selection files and the history store it next to the old `manifest_sha256`, and the gate compares content fingerprints.

**The decision.** For each set, speakers are resampled with replacement 10,000 times (fixed seed), and the WER difference candidate minus current is recomputed on the same clips each time. The candidate is promoted only if the 95% interval of the average difference is entirely below zero and no single set is clearly worse: no set's interval may lie entirely above `--max-regression` (0 points). Every frozen promotion set must be passed, and since the noisy copy exists (see Noisy test set) that means four: promotion clean, promotion other, noisy clean and noisy other. Clean-only checking undersold noise training, which barely moved clean audio but cut errors on the noisy copy by about 30%; requiring all four keeps clean speech from being traded for noise and the reverse. The current model's noisy results were scored before this rule, so the first gate under it passes them with `--champion-report`. Since 2026-12-22 a fifth set decides too: **FLEURS English dev** (`prepare_fleurs.py --fleurs-language en_us --language en --splits dev --output data/fleurs_en`), everyday Wikipedia-style sentences, because the four sets above are all audiobook speech and a change that only helps everyday speech (a word model with modern text) could never pass them. Only its dev split counts (`--promotion-selection PATH:dev`); FLEURS test stays report-only. FLEURS has no speaker labels, so on this set each sentence is resampled on its own, which makes its interval somewhat too narrow; the other four sets still block anything that makes read speech clearly worse. The intervals are printed and stored. `--rule simple` gives the older rule (lower average, no set more than a point worse) for comparison.

**What counts as a new candidate.** A checkpoint plus decoding mode plus word-model file (by checksum): the same mode name with a different word model, such as one with more text, is checked again. Each history entry records `word_lm_sha256`.

**What the history keeps.** Per-clip error counts for every scored set, so the current model is never rescored for the next comparison. If the current model has no per-clip results on a set (models before this change), score it and pass the report with `--champion-report`; those results are stored too. Test-set reports passed with `--test-report` are recorded with how many times that test set has now been scored.

1. **Train a candidate** in a new folder (`--summary results/<run>_train_config.json` writes a small record of the command, git commit and losses to commit). To build on the current model, pass `--warm-start <current folder>/best.pt`.
2. **Score it** on `data/speech_promotion/clean.tsv` and `other.tsv` with `evaluate_speech_decoding.py`, using the decoding mode the app uses. The evaluator stops if an evaluation sentence of 4 or more words is also in the LM training text (`--allow-text-overlap` to score anyway; the counts go in the report).
3. **Run the check:**

   ```bash
   python scripts/speech/promote_speech_model.py --candidate data/training/<new run> \
       --mode word_w0.5_b1_la_o3 \
       --report promo-clean=results/<new run>_promo_clean.json \
       --report promo-other=results/<new run>_promo_other.json \
       --test-report clean=results/<new run>_fresh160.json \
       --note "what changed"
   ```

   The exit status is 0 only when it's promoted.
4. **Install it for the app** with `install_local_speech.py --output checkpoints/best.pt`. The model, its tokenizer and the LM transcripts are written side by side, so the `checkpoints/` folder can be copied to another computer as it is.
5. **Keep a copy.** Model files aren't in git. Copy each promoted run's `best.pt`, `tokenizer.json` and `train.tsv` off the training machine; the reports' checksums need the original `best.pt`, so keep it unmodified.

Before training an LM on new text, check it against every frozen evaluation set and drop overlapping lines: `check_text_overlap.py <text> --filter-output <filtered text>`.

In the app, the microphone button records in the browser (with its noise suppression and gain control off, so the audio is closer to the training recordings), converts it to a 16 kHz WAV and sends it only to the local server, which runs the installed model; recordings stop after 29 s, since the server takes clips of at most 30 s. Nothing goes to a browser speech service. After a transcript, fix it in the text box and select **Save transcript for training**.

Corrections saved from the app become extra training data:

```bash
python scripts/speech/add_speech_corrections.py --data data/speech_scale/460h \
    --metadata data/speech_scale/460h/metadata.jsonl --output data/speech_scale/460h_corrected
```

They're added to train only. Dev and test stay unchanged, so the next candidate is still scored on exactly the same recordings. A correction whose decoded audio or text matches a clip in a frozen evaluation set is dropped with a message. A few hundred corrections are tiny next to 133k LibriSpeech recordings, so they'll have little effect until there are many more of them.
