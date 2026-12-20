# Learning features and the web app

## Web app

`webapp/server.py` is a standard-library HTTP server with a JSON API; `webapp/static/` is one HTML page with plain JavaScript and no build step. It runs fully offline.

```bash
python webapp/server.py                       # http://127.0.0.1:8765
python webapp/server.py --asr-checkpoint path/to/model.pt --asr-tokenizer path/to/model.tokenizer.json
python webapp/server.py --nmt-device cuda
```

| Endpoint | Does |
| --- | --- |
| `POST /api/analyze` | language, word analysis, dependencies and grammar notes for a text |
| `POST /api/translate` | translation, plus a word-by-word gloss when the model output fails its checks |
| `POST /api/transcribe` | speech recognition for a 16 kHz 16-bit WAV (up to 30 s / 2 MB) |
| `POST /api/speech_correction` | saves a transcribed WAV with the user's corrected text for the next training run |
| `POST /api/extract`, `/api/add_card`, `/api/review`, `/api/exercise` | flashcards and practice |
| `POST /api/conjugate`, `/api/lookup_form` | Spanish conjugation tables and reverse lookup |
| `GET /api/languages`, `/api/speech` | which models are installed |

By default the app loads the speech model installed at `checkpoints/best.pt` (see [Improving the model over time](speech-recognition.md#improving-the-model-over-time)).

After a local transcription, **Save transcript for training** stores the WAV and whatever is in the text box, corrected or not, in `data/speech_corrections/`. That folder stays on the computer; git ignores it. Write numbers and symbols as words ("three", not "3"), like the training text. Corrections that don't are skipped at training time.

The analysis panel also shows short notes on formal and informal "you" (tú / usted / vos, tu / vous, du / Sie, tu / você) when the text uses them, or when English text with "you" is being translated into Spanish, French, German or Portuguese. `/api/analyze` returns them in a `register` field; pass `target` with the translation target to get the English note. The language line shows "regional vocabulary cues" (with a weak or moderate strength) instead of a dialect label, because a few words can't tell where a writer is from.

Text that came from a model (a transcript or a translation) carries a marker through every step (`linguaforge/core/input_evidence.py`). The UI labels it, and it's never used as the answer key for an exercise.

## Learning

- **Flashcards** (`linguaforge/learning/flashcard.py`). Cards can be added by hand or extracted from analysed text: content words become cards, and each card keeps its original sentence and character offsets. Without a translation, the back of an extracted card shows the word's analysis instead of a gloss.
- **Scheduling** (`srs.py`). SM-2: grades below 3 reset a card; otherwise the interval goes 1 day, 6 days, then multiplies by the ease factor.
- **Exercises** (`exercise.py`). Fill-in-the-blank uses the stored offsets rather than splitting on spaces, so it works for punctuation-heavy text and for authored spans in Chinese and Japanese. Multiple choice picks same-POS distractors from the deck. Word order rebuilds the one reference sentence.
- **Answer matching** (`text_matching.py`). Unicode-equivalent spellings count as the same answer, but accents and spelling differences still count as wrong.

On 12 hand-written fill-in-the-blank cases across 10 languages, the earlier exercise code produced 3 correct prompts and the current code produces all 12 (`scripts/analysis/evaluate_learning_exercises.py`). That checks the software; nothing here has been tested with real learners.

## Tests

```bash
python -m pytest -q                 # Python tests
node tests/test_web_rendering.cjs   # front-end rendering and async flows
node tests/test_local_speech_ui.cjs
node tests/test_generated_input_ui.cjs
```
