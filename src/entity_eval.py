import string

import spacy

from config import ENTITY_LABELS

PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def load_ner_model():
    try:
        return spacy.load("en_core_web_sm")
    except OSError as exc:
        raise RuntimeError(
            "spaCy model en_core_web_sm is not installed. Run: python -m spacy download en_core_web_sm"
        ) from exc


def normalize_entity(text: str) -> str:
    return str(text).lower().translate(PUNCT_TABLE).strip()


def extract_entities(nlp, text: str) -> list[str]:
    doc = nlp("" if text is None else str(text))
    entities = []
    for ent in doc.ents:
        if ent.label_ in ENTITY_LABELS:
            normalized = normalize_entity(ent.text)
            if normalized:
                entities.append(normalized)
    return sorted(set(entities))


def entity_hallucination(nlp, source_text: str, summary_text: str) -> dict:
    source_entities = set(extract_entities(nlp, source_text))
    summary_entities = extract_entities(nlp, summary_text)
    unsupported = sorted(ent for ent in summary_entities if ent not in source_entities)
    count = len(summary_entities)
    unsupported_count = len(unsupported)
    return {
        "summary_entity_count": count,
        "unsupported_entity_count": unsupported_count,
        "unsupported_entities": "; ".join(unsupported),
        "entity_hallucination_rate": unsupported_count / max(count, 1),
    }
