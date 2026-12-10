"""Modular NLP text preprocessing utilities for FlipItNews."""

import re
from collections.abc import Callable

import nltk
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def _load_stopwords() -> set[str]:
    """Load English stopwords from NLTK, falling back to scikit-learn's built-in list."""
    try:
        from nltk.corpus import stopwords

        return set(stopwords.words("english"))
    except LookupError:
        try:
            nltk.download("stopwords", quiet=True)
            from nltk.corpus import stopwords

            return set(stopwords.words("english"))
        except (LookupError, OSError, ValueError):
            return set(ENGLISH_STOP_WORDS)


def _load_tokenizer() -> Callable[[str], list[str]]:
    """Load NLTK word_tokenize with a whitespace fallback for offline environments."""
    try:
        from nltk.tokenize import word_tokenize

        word_tokenize("check")
        return word_tokenize
    except (LookupError, OSError, ValueError):
        try:
            nltk.download("punkt", quiet=True)
            nltk.download("punkt_tab", quiet=True)
            from nltk.tokenize import word_tokenize

            word_tokenize("check")
            return word_tokenize
        except (LookupError, OSError, ValueError):
            return str.split


def _load_lemmatizer() -> Callable[[str], str]:
    """Load WordNetLemmatizer with a lightweight rule-based fallback."""
    try:
        from nltk.stem import WordNetLemmatizer

        lemmatizer = WordNetLemmatizer()
        lemmatizer.lemmatize("running")
        return lemmatizer.lemmatize
    except (LookupError, OSError, ValueError):
        try:
            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)
            from nltk.stem import WordNetLemmatizer

            lemmatizer = WordNetLemmatizer()
            lemmatizer.lemmatize("running")
            return lemmatizer.lemmatize
        except (LookupError, OSError, ValueError):
            def _fallback_lemmatize(word: str) -> str:
                if len(word) > 4 and word.endswith("ies"):
                    return word[:-3] + "y"
                if len(word) > 4 and word.endswith("ing"):
                    return word[:-3]
                if len(word) > 3 and word.endswith("ed"):
                    return word[:-2]
                if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
                    return word[:-1]
                return word

            return _fallback_lemmatize


STOP_WORDS = _load_stopwords()
TOKENIZE_FN = _load_tokenizer()
LEMMATIZE_FN = _load_lemmatizer()


def preprocess_text(text: str) -> str:
    """Clean, tokenize, remove stopwords, and lemmatize a news article string."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    cleaned = re.sub(r"[^a-zA-Z]", " ", text).lower()
    tokens = TOKENIZE_FN(cleaned)
    processed = [
        LEMMATIZE_FN(tok)
        for tok in tokens
        if tok not in STOP_WORDS and len(tok) > 1
    ]
    return " ".join(processed)
