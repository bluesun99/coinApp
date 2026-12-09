import pytest

from coin_data import load_coin_examples
from coin_vision import classify_coin_candidates, detect_coin_candidates


def test_six_coin_examples_have_answers():
    assert len(load_coin_examples()) == 6


@pytest.mark.parametrize(
    "example",
    load_coin_examples(),
    ids=lambda example: example.answer.filename,
)
def test_coin_example_counts_and_total_match_answer(example):
    candidates = detect_coin_candidates(example.image_bgr)
    recognition = classify_coin_candidates(example.image_bgr, candidates)

    assert recognition.counts == example.answer.counts
    assert recognition.counts.total_count == example.answer.count
    assert recognition.counts.total_won == example.answer.total_won
