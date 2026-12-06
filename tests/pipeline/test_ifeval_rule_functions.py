from __future__ import annotations

import pytest

from roll.pipeline.rlvr.rewards.ifeval_rule_reward_worker import (
    validate_choice,
    validate_frequency_capital_words,
    validate_json_format,
    validate_response_language,
    verify_keyword_frequency,
    verify_sentence_constraint,
)


@pytest.mark.parametrize(
    ("text", "word", "count", "expected"),
    [
        ("The cat sat next to another cat.", "cat", 2, True),
        ("The cat sat next to another cat.", "cat", 7, False),
        ("Cats are not a cat.", "cat", 1, True),
    ],
)
def test_verify_keyword_frequency_counts_only_the_keyword(text: str, word: str, count: int, expected: bool) -> None:
    assert verify_keyword_frequency(text, word, count) is expected


def test_verify_sentence_constraint_ends_sentences_at_exclamation_marks() -> None:
    assert verify_sentence_constraint("Stop! Look around. Listen?", 3, "at least") is True


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("My answer is yes.", True),
        ("", False),
        ("Maybe.", False),
    ],
)
def test_validate_choice_looks_for_an_option_in_the_response(text: str, expected: bool) -> None:
    assert validate_choice(text, ["yes", "no"]) is expected


def test_validate_json_format_rejects_deeply_nested_json() -> None:
    assert validate_json_format("[" * 100_000 + "]" * 100_000) is False


def test_validate_frequency_capital_words_around_allows_ten_percent() -> None:
    assert validate_frequency_capital_words("ONE TWO THREE four", 2, "around") is True
    assert validate_frequency_capital_words("ONE TWO THREE FOUR five", 2, "around") is False


def test_validate_response_language_is_deterministic() -> None:
    pytest.importorskip("langdetect")
    results = {validate_response_language("Hello world", "en") for _ in range(30)}
    assert len(results) == 1
