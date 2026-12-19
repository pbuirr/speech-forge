# Speech recognition

English speech-to-text with a CNN + BiLSTM acoustic model trained with CTC, decoded with prefix beam search and a character n-gram language model. Everything is trained locally from the data below.

## Model

```
audio (16 kHz) → log-Mel (80 × T, 10 ms frames)
  → 3 conv blocks (Mel 80 → 10, time ÷2)
  → 3 bidirectional LSTM layers (256 per direction, residual + LayerNorm)
  → linear → characters (CTC)
```

- Code: `speech_engine/features.py`, `model_ctc.py`, `train.py`, `decode.py`, `lm.py`.
- Sizes: `compact` (0.8M parameters), `wide` (3.0M) and `full` (4.8M). The selected model is `full`.
- Output units are characters (a–z, space, apostrophe, hyphen), so there's no fixed word vocabulary.
- Decoding: beam width 10, character 5-gram stupid-backoff LM built from the training transcripts only, LM weight 0.2, per-character reward 0.2. On dev this beats greedy decoding by about 6 WER points (54.0% → 48.2%).
- Word-level option: a word 3-gram model built from the same training transcripts, added each time the beam completes a word, with a small reward per word so it doesn't just favour fewer words (`evaluate_speech_decoding.py --mode word` tries several weights on dev). With weight 0.3 and a word bonus of 2 it lowers test WER from 14.1% to 12.3%; higher weights override the audio and make things worse.

## Data

| Use | Data | Notes |
| --- | --- | --- |
| Training | LibriSpeech train-clean-100 + train-clean-360, Mini LibriSpeech, SLR83 dialect recordings | 133,192 recordings, 465 h; audiobook speech plus a small amount of UK/Irish regional speech |
| Dev (choosing) | 80 Mini LibriSpeech + 95 SLR83 recordings | 175 recordings; speakers never in training |
| Test (reporting) | 160 LibriSpeech test-clean recordings, 4 each from 40 speakers | frozen by hash before any candidate was scored |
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

The selected run: 384 cycles × 4,166 utterances (about 1.6M draws, roughly 12 passes over the data), batch size 16, seed 839, on one NVIDIA L40S on UNL's HCC Swan cluster, in about 3.5 hours. The earlier October run used 96 cycles on an RTX 3050 (8 GB). Each run's settings are saved in its `evaluation.json`.

## What changed the results

1. **Training length.** The first model's dev loss was still dropping when the learning-rate schedule ended. Training the same model 4× longer took test WER from 47.6% to 30.3%.
2. **Augmentation needs capacity.** SpecAugment and speed perturbation made the 3.0M model worse on dev (55.8% → 58.1%) but helped the 4.8M model (54.5%). The smaller model was already short on capacity.
3. **More data.** Adding train-clean-360 (102 h → 465 h) with the 4.8M model gave 48.2% dev and 22.5% test WER.
4. **Training length, again.** That model was also stopped early. Training it 4× longer took dev WER to 38.4% and test WER to 14.1% (24.0% for a rerun of the shorter schedule on the same machine).

The full table is in [RESULTS.md](../RESULTS.md).

## Limitations

- English read speech only. On regional speech the dev WER is 50% (Scottish), 66% (Northern English) and 78% (Irish). Each of those comes from a single speaker code, so they're really per-speaker numbers.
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

python scripts/speech/train_real_speech.py --data data/speech_scale/460h \
    --metadata data/speech_scale/460h/metadata.jsonl --output data/training/asr_460_full_aug \
    --architecture full --epochs 96 --samples-per-epoch 4166 --batch-size 16 \
    --train-limit 200000 --eval-limit 200 --train-max-duration 18 --eval-max-duration 18 \
    --bucket-batches --spec-augment --speed-perturb --device cuda --skip-test

# choose decoding on dev, then score the frozen test set once
python scripts/speech/evaluate_speech_decoding.py --directory data/training/asr_460_full_aug \
    --split dev --lm-order 5 --mode compare --output results/asr_460_full_aug_dev_lm5.json
python scripts/speech/evaluate_speech_decoding.py --directory data/training/asr_460_full_aug \
    --manifest data/speech_scale/fresh_test/test.tsv --metadata data/speech_scale/fresh_test/metadata.jsonl \
    --lm-order 5 --mode lm02 --output results/asr_460_full_aug_fresh160.json
```

Run any script with `--help` for the full option list.

## Improving the model over time

A new model only replaces the one the app uses if it does better on the same fixed test sets. Every decision, kept or not, is added to `results/speech_model_history.jsonl`, so earlier models can always be traced and restored.

1. **Train a candidate** in a new folder. To build on the current model instead of starting from scratch, pass `--warm-start <current folder>/best.pt`.
2. **Score it** on each test set with `evaluate_speech_decoding.py` (the frozen test sample, the test-other challenge and the regional dev recordings, for example), using the same decoding mode as the app.
3. **Run the check:**

   ```bash
   python scripts/speech/promote_speech_model.py --candidate data/training/<new run> \
       --report clean=results/<new run>_fresh160.json \
       --report other=results/<new run>_other.json \
       --note "what changed"
   ```

   It promotes the candidate only if its average WER is lower **and** no single test set is more than 1 WER point worse (`--max-regression`). The exit status is 0 only when it's promoted. If the test sets changed since the current model was scored, score the current model on them as well and pass those reports with `--champion-report`.
4. **Install it for the app** with `install_local_speech.py --output checkpoints/best.pt`. The model, its tokenizer and the LM transcripts are written side by side, so the `checkpoints/` folder can be copied to another computer as it is.

Corrections saved from the app become extra training data:

```bash
python scripts/speech/add_speech_corrections.py --data data/speech_scale/460h \
    --metadata data/speech_scale/460h/metadata.jsonl --output data/speech_scale/460h_corrected
```

They're added to train only. Dev and test stay unchanged, so the next candidate is still scored on exactly the same recordings. A few hundred corrections are tiny next to 133k LibriSpeech recordings, so they'll have little effect until there are many more of them.
