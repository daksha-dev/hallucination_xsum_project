import gc
import json
import time
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from config import GENERATED_SUMMARIES_PATH, GENERATION_METADATA_PATH, MODEL_SPECS


def resolve_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    return "cuda" if torch.cuda.is_available() else "cpu"


def cuda_setup_message() -> str:
    return (
        "CUDA was requested but torch.cuda.is_available() is False.\n"
        "This usually means either the NVIDIA driver is not available to Python, "
        "or CPU-only PyTorch is installed.\n\n"
        "Check the driver:\n"
        "  nvidia-smi\n\n"
        "Create/activate a clean environment and install CUDA-enabled PyTorch:\n"
        "  python -m venv .venv\n"
        "  .venv\\Scripts\\activate\n"
        "  python -m pip install --upgrade pip\n"
        "  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126\n"
        "  pip install -r requirements.txt\n"
        "  python -m spacy download en_core_web_sm\n\n"
        "If cu126 fails, use the official PyTorch install selector for Windows, Pip, Python, CUDA."
    )


def require_cuda_available(device: str, require_cuda: bool = False) -> None:
    if device.startswith("cuda") or require_cuda:
        if not torch.cuda.is_available():
            raise RuntimeError(cuda_setup_message())


def print_device_details(device: str) -> None:
    print(f"Requested/selected device: {device}")
    print(f"torch version: {torch.__version__}")
    print(f"torch.version.cuda: {torch.version.cuda}")
    print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        index = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        print(f"GPU name: {torch.cuda.get_device_name(index)}")
        print(f"GPU memory: {props.total_memory / (1024 ** 3):.2f} GB")


def _load_generation_metadata() -> dict:
    if GENERATION_METADATA_PATH.exists():
        return json.loads(GENERATION_METADATA_PATH.read_text(encoding="utf-8"))
    return {}


def _save_generation_metadata(metadata: dict) -> None:
    GENERATION_METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    GENERATION_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def _initial_output_frame(sample_df: pd.DataFrame, force: bool) -> pd.DataFrame:
    base_cols = ["sample_id", "xsum_id", "document", "reference_summary"]
    if GENERATED_SUMMARIES_PATH.exists() and not force:
        existing = pd.read_csv(GENERATED_SUMMARIES_PATH)
        if len(existing) == len(sample_df) and set(base_cols).issubset(existing.columns):
            return existing
    out = sample_df[base_cols].copy()
    for short_name in MODEL_SPECS:
        out[f"{short_name}_summary"] = pd.NA
    return out


def _model_max_input_length(tokenizer) -> int:
    max_input_length = min(getattr(tokenizer, "model_max_length", 1024), 1024)
    if max_input_length > 100000:
        max_input_length = 1024
    return max_input_length


def _load_model_and_tokenizer(model_name: str, device: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    kwargs = {}
    if device.startswith("cuda"):
        kwargs["torch_dtype"] = torch.float16
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, **kwargs)
    model.to(device)
    model.eval()
    return tokenizer, model


def _generate_batch(tokenizer, model, documents: list[str], device: str, max_input_length: int) -> list[str]:
    encoded = tokenizer(
        documents,
        truncation=True,
        padding=True,
        max_length=max_input_length,
        return_tensors="pt",
    ).to(device)
    generate_kwargs = {
        "max_new_tokens": 64,
        "num_beams": 4,
        "no_repeat_ngram_size": 3,
    }
    with torch.inference_mode():
        generated = model.generate(**encoded, **generate_kwargs)
    return [text.strip() for text in tokenizer.batch_decode(generated, skip_special_tokens=True)]


def _clear_cuda_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _generate_model_into_frame(
    out: pd.DataFrame,
    short_name: str,
    model_name: str,
    batch_size: int,
    device: str,
    save_every: int,
) -> dict:
    column = f"{short_name}_summary"
    if column not in out.columns:
        out[column] = pd.NA

    pending_indexes = [idx for idx, value in out[column].items() if pd.isna(value) or str(value).strip() == ""]
    if not pending_indexes:
        return {
            "model_name": model_name,
            "method": "real_transformer_generation_reused_existing_csv",
            "real_transformer_generation": True,
            "fallback_used": False,
            "error": "",
            "generated_count": int(len(out)),
        }

    start_time = time.time()
    tokenizer, model = _load_model_and_tokenizer(model_name, device)
    max_input_length = _model_max_input_length(tokenizer)
    effective_batch_size = max(1, int(batch_size))

    try:
        progress = tqdm(total=len(pending_indexes), desc=f"Generating {model_name}")
        cursor = 0
        generated_since_save = 0
        while cursor < len(pending_indexes):
            batch_indexes = pending_indexes[cursor : cursor + effective_batch_size]
            batch_docs = out.loc[batch_indexes, "document"].fillna("").astype(str).tolist()
            try:
                decoded = _generate_batch(tokenizer, model, batch_docs, device, max_input_length)
            except RuntimeError as exc:
                if device.startswith("cuda") and "out of memory" in str(exc).lower() and effective_batch_size > 1:
                    _clear_cuda_memory()
                    effective_batch_size = 1
                    continue
                failing_sample = out.loc[batch_indexes[0], "sample_id"]
                raise RuntimeError(
                    f"Generation failed for model={model_name}, sample_id={failing_sample}, "
                    f"batch_size={effective_batch_size}. Error: {exc}"
                ) from exc

            for idx, summary in zip(batch_indexes, decoded):
                out.at[idx, column] = summary
            cursor += len(batch_indexes)
            generated_since_save += len(batch_indexes)
            progress.update(len(batch_indexes))
            if generated_since_save >= save_every:
                out.to_csv(GENERATED_SUMMARIES_PATH, index=False)
                generated_since_save = 0
        progress.close()
    finally:
        del model
        del tokenizer
        _clear_cuda_memory()

    out.to_csv(GENERATED_SUMMARIES_PATH, index=False)
    return {
        "model_name": model_name,
        "method": "real_transformer_generation",
        "real_transformer_generation": True,
        "fallback_used": False,
        "error": "",
        "generated_count": int(out[column].notna().sum()),
        "elapsed_seconds": round(time.time() - start_time, 2),
        "device": device,
        "torch_dtype": "float16" if device.startswith("cuda") else "float32",
    }


def generate_or_load_summaries(
    sample_df: pd.DataFrame,
    batch_size: int,
    device: str,
    force: bool = False,
    save_every: int = 10,
) -> pd.DataFrame:
    out = _initial_output_frame(sample_df, force)
    GENERATED_SUMMARIES_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(GENERATED_SUMMARIES_PATH, index=False)

    generation_metadata = {} if force else _load_generation_metadata()
    for short_name, model_name in MODEL_SPECS.items():
        meta = _generate_model_into_frame(out, short_name, model_name, batch_size, device, save_every)
        generation_metadata[short_name] = meta
        _save_generation_metadata(generation_metadata)
    return out
