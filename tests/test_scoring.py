import pytest

from bolbench.scoring import aggregate, entity_f1, normalize, score_clip


def clip(text):
    return {"id": "one", "region": "north", "transcript": text, "duration": 4}


def test_hindi_marks_survive_normalization():
    assert normalize("हिंदी में ₹५००! HELLO.") == "हिंदी में 500 hello"
    assert normalize("कि की") == "कि की"


def test_unicode_digits_and_repeated_numbers():
    assert entity_f1("₹१,०००", "1000") == 1
    assert entity_f1("500 500", "500") == pytest.approx(2 / 3)
    assert entity_f1("12/05/2026", "12/06/2026") == 0


def test_missing_numbers_and_hallucinated_numbers():
    assert entity_f1("hello", "hello") is None
    assert entity_f1("hello", "hello 500") == 0
    assert entity_f1("pay 500", "pay") == 0


def test_empty_successful_transcript_is_all_deletions():
    row = score_clip(clip("मुझे पैसे भेज दो"), "", "test", "model")
    assert row["wer"] == 1
    assert row["deletions"] == 4


def test_corpus_without_reference_digits_is_not_evaluated():
    rows = [score_clip(clip("सौ किलोमीटर"), "100 किलोमीटर", "test", "model")]
    assert aggregate(rows)["entity_f1"] is None
    assert aggregate(rows)["predicted_numbers"] == 1


def test_corpus_with_digits_still_counts_extra_predictions():
    rows = [
        score_clip(clip("pay 100"), "pay 100", "test", "model"),
        score_clip(clip("hello"), "hello 500", "test", "model"),
    ]
    assert aggregate(rows)["entity_f1"] == pytest.approx(2 / 3)


def test_corpus_wer_weights_reference_words():
    rows = [
        score_clip(clip("one"), "wrong", "test", "model"),
        score_clip(clip("one two three four"), "one two three four", "test", "model"),
    ]
    assert aggregate(rows)["wer"] == pytest.approx(0.2)


def test_insertions_can_make_wer_exceed_one():
    assert score_clip(clip("one"), "two three four", "test", "model")["wer"] == 3


def test_empty_normalized_reference_rejected():
    with pytest.raises(ValueError, match="empty after normalization"):
        score_clip(clip("!!!"), "word", "test", "model")
