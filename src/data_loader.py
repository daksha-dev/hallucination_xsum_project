import pandas as pd
from datasets import load_dataset

from config import DATASET_NAME, SAMPLED_DATA_PATH
from src.preprocessing import clean_text


def load_or_create_sample(split: str, sample_size: int, seed: int, force: bool = False) -> pd.DataFrame:
    if SAMPLED_DATA_PATH.exists() and not force:
        df = pd.read_csv(SAMPLED_DATA_PATH)
        if len(df) == sample_size and "split" in df.columns and str(df["split"].iloc[0]) == split:
            return df

    dataset = load_dataset(DATASET_NAME, split=split)
    if sample_size > len(dataset):
        raise ValueError(f"Requested sample_size={sample_size}, but split '{split}' has only {len(dataset)} rows.")
    sampled = dataset.shuffle(seed=seed).select(range(sample_size))
    df = pd.DataFrame(
        {
            "sample_id": list(range(sample_size)),
            "xsum_id": sampled["id"],
            "split": split,
            "document": sampled["document"],
            "reference_summary": sampled["summary"],
        }
    )
    df["cleaned_document"] = df["document"].map(clean_text)
    df["cleaned_reference_summary"] = df["reference_summary"].map(clean_text)
    SAMPLED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SAMPLED_DATA_PATH, index=False)
    return df
