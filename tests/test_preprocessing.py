"""Unit tests for NLP text preprocessing."""

from src.preprocessing import preprocess_text


def test_preprocess_removes_non_letters_and_lowercases():
    raw = "Breaking News 2026!! Stocks surged by 12.5% today."
    result = preprocess_text(raw)
    assert "2026" not in result
    assert "12" not in result
    assert "!" not in result
    assert result == result.lower()


def test_preprocess_removes_stopwords():
    raw = "This is a very important update about the financial market"
    tokens = preprocess_text(raw).split()
    for stop in ("this", "is", "a", "the", "about"):
        assert stop not in tokens
    assert "financial" in tokens
    assert "market" in tokens


def test_preprocess_handles_empty_or_non_string():
    assert preprocess_text("") == ""
    assert preprocess_text("12345 !!!") == ""
    assert preprocess_text(None) == ""
