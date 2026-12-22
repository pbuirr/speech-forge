from scripts.speech.score_named_words import (
    bias_lists,
    name_vocabulary,
    read_cased,
    score_rows,
    tag_words,
)


def test_tags_names_numbers_and_sentence_starts():
    text = "The train to Paris left at three. Paris is far, I think."
    tagged = tag_words(text, name_vocabulary([text, "the cat sat"]))
    assert tagged == [
        ("the", "other"),
        ("train", "other"),
        ("to", "other"),
        ("paris", "name"),
        ("left", "other"),
        ("at", "other"),
        ("three", "number"),
        ("paris", "name"),  # sentence start, but capitalised mid-sentence too
        ("is", "other"),
        ("far", "other"),
        ("i", "other"),
        ("think", "other"),
    ]


def test_capital_first_word_is_a_name_only_with_mid_sentence_evidence():
    names = name_vocabulary(["Scientists met Bob.", "Bob left. Scientists agree."])
    assert names == {"bob"}
    assert tag_words("Bob left.", names)[0] == ("bob", "name")
    assert tag_words("Scientists agree.", names)[0] == ("scientists", "other")
    # A word also written in lower case is ordinary even when capitalised.
    assert name_vocabulary(["We met Smith.", "the smith works"]) == set()


def test_scores_errors_by_tag_and_skips_rows_that_do_not_line_up(tmp_path):
    cased = {
        "a.wav": "Please call Stella on Wednesday.",
        "d.wav": "Ask Stella.",
        "b.wav": "We saw two dogs.",
        "c.wav": "Don't-match this one.",
    }
    rows = [
        {
            "file": "/x/a.wav",
            "reference": "please call stella on wednesday",
            "hypothesis": "please call tell a on winds day",
        },
        {"file": "/x/b.wav", "reference": "we saw two dogs", "hypothesis": "we saw too dogs"},
        {"file": "/x/c.wav", "reference": "something else", "hypothesis": "something else"},
        {"file": "/x/missing.wav", "reference": "a", "hypothesis": "a"},
    ]
    result = score_rows(rows, cased)
    tags = result["by_tag"]
    assert tags["name"]["words"] == 2 and tags["name"]["errors"] == 2
    assert tags["number"] == {"words": 1, "errors": 1, "error_rate": 1.0, "times_other": None}
    assert tags["other"]["errors"] == 0
    assert result["rows_skipped"] == {"words_do_not_line_up": 1, "no_cased_transcript": 1}
    assert {m["reference"] for m in result["misheard_names"]} == {"stella", "wednesday"}


def test_reads_fleurs_style_tsv(tmp_path):
    path = tmp_path / "test.tsv"
    path.write_text("1\ta.wav\tHello Bob.\thello bob\t...\tMALE\n", encoding="utf-8")
    assert read_cased(path) == {"a.wav": "Hello Bob."}


def test_bias_lists_hide_each_clips_names_among_decoys():
    cased = {
        "a.wav": "Please call Stella now.",
        "b.wav": "We met Bob and Alice in Paris.",
        "c.wav": "Ask Stella.",
    }
    rows = [{"file": "/x/" + n} for n in cased]
    lists = bias_lists(rows, cased, total=3)
    assert "stella" in lists["a.wav"] and len(lists["a.wav"]) == 3
    assert {"alice", "bob", "paris"} <= set(lists["b.wav"])
    decoys = bias_lists(rows, cased, total=3, decoys_only=True)
    assert "stella" not in decoys["a.wav"] and len(decoys["a.wav"]) == 3
    assert bias_lists(rows, cased, total=3) == lists  # seeded
