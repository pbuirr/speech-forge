import gzip
import json
import sys

from linguaforge.speech.punctuation import (
    MARKS,
    Punctuator,
    apply_labels,
    label_sentence,
    label_word,
)


def test_words_are_labelled_with_their_case_and_the_mark_after_them():
    assert label_word("Lincoln,")[:3] == ("lincoln", 1, MARKS.index(","))
    assert label_word("NASA.")[:3] == ("nasa", 2, MARKS.index("."))
    assert label_word("iPhone?") == ("iphone", 3, MARKS.index("?"), "iPhone")
    assert label_word("well-known")[:3] == ("well-known", 0, 0)
    assert label_word("e.g.") is None
    assert label_word("42") is None


def test_sentences_skip_lone_marks_and_refuse_symbols():
    example = label_sentence('He said "no" -- and left!')
    assert example.words == ["he", "said", "no", "and", "left"]
    assert example.marks[-1] == MARKS.index("!")
    assert label_sentence("It costs $5.") is None


def test_spanish_questions_get_their_opening_mark():
    words = ["dónde", "estás", "ven", "aquí"]
    text = apply_labels(words, [1, 1, 1, 0], [3, 3, 0, 4], {}, "es")
    assert text == "¿Dónde? ¿Estás? ¡Ven aquí!"


def make_data(folder, rng_sentences):
    folder.mkdir(parents=True)
    for name, sentences in (("train", rng_sentences * 40), ("dev", rng_sentences)):
        with gzip.open(folder / f"{name}.jsonl.gz", "wt", encoding="utf-8") as f:
            for text in sentences:
                e = label_sentence(text)
                record = {"w": e.words, "c": e.cases, "m": e.marks}
                if e.mixed:
                    record["x"] = {str(k): v for k, v in e.mixed.items()}
                f.write(json.dumps(record) + "\n")


def test_a_small_model_trains_saves_and_formats(tmp_path, monkeypatch):
    from scripts.speech import train_punctuation as script

    sentences = [
        "My friend Peter lives in Lincoln, Nebraska.",
        "Where are you going?",
        "I bought a new iPhone yesterday.",
        "Peter, are you coming?",
    ]
    make_data(tmp_path / "data", sentences)
    out = tmp_path / "model"
    argv = ["x", "--language", "en", "--data", str(tmp_path / "data"), "--output", str(out)]
    argv += ["--steps", "300", "--eval-every", "300", "--batch-size", "8", "--device", "cpu"]
    argv += ["--dim", "32", "--hidden", "32", "--layers", "1", "--lr", "0.01"]
    monkeypatch.setattr(sys, "argv", argv)
    script.main()
    report = json.loads((out / "report.json").read_text())
    assert report["best"]["capital"]["f1"] > 0.8
    punctuator = Punctuator.load(out / "best.pt")
    assert punctuator.format("where are you going") == "Where are you going?"
    assert (
        punctuator.format("i bought a new iphone yesterday") == "I bought a new iPhone yesterday."
    )


def test_number_scores_compare_digit_tokens_ignoring_thousands_commas():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/speech"))
    from evaluate_punctuation import number_scores

    scores = number_scores(
        [
            ("Grew 44% to 2712.", "Grew 44% to 2,712."),
            ("See you at 3:30.", "See you at 4:30."),
            ("No numbers here.", "No numbers here."),
        ]
    )
    assert scores["sentences_with_numbers"] == 2
    assert scores["precision"] == scores["recall"] == 0.6667
    assert scores["sentences_all_numbers_right"] == 0.5
