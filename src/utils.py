import json
import platform
import random
import time
from pathlib import Path

import numpy as np


def ensure_dirs(*paths: Path) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def runtime_info(device: str, sample_size: int, split: str, seed: int, batch_size: int) -> dict:
    info = {
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device_requested_or_used": device,
        "sample_size": sample_size,
        "split": split,
        "seed": seed,
        "batch_size": batch_size,
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_cuda_runtime"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_device_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["cuda_total_memory_gb"] = round(props.total_memory / (1024 ** 3), 2)
        else:
            info["cuda_total_memory_gb"] = ""
    except Exception as exc:
        info["torch_error"] = str(exc)
    return info


def markdown_table_from_df(df) -> str:
    if df.empty:
        return ""
    headers = list(df.columns)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in headers) + " |")
    return "\n".join(lines)
