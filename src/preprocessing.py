import re
import string

try:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
except Exception:
    ENGLISH_STOP_WORDS = set()

PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def clean_text(text: str) -> str:
    text = "" if text is None else str(text)
    text = text.lower()
    text = text.translate(PUNCT_TABLE)
    tokens = re.findall(r"\b\w+\b", text)
    tokens = [tok for tok in tokens if tok not in ENGLISH_STOP_WORDS]
    return " ".join(tokens)
