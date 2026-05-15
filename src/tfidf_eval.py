from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessing import clean_text


def tfidf_cosine(source_text: str, summary_text: str) -> float:
    cleaned_source = clean_text(source_text)
    cleaned_summary = clean_text(summary_text)
    if not cleaned_source.strip() or not cleaned_summary.strip():
        return 0.0
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform([cleaned_source, cleaned_summary])
    return float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
