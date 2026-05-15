import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

from config import (
    ENTITY_REPORT_PATH,
    FIGURE_DIR,
    FINAL_REPORT_PATH,
    GENERATED_SUMMARIES_PATH,
    LATEX_SNIPPET_PATH,
    MANUAL_TEMPLATE_PATH,
    METRICS_SUMMARY_PATH,
    OUTPUT_DIR,
    PER_SAMPLE_METRICS_PATH,
    PROJECT_ROOT,
    RUN_METADATA_PATH,
    GENERATION_METADATA_PATH,
)
from src.data_loader import load_or_create_sample
from src.entity_eval import entity_hallucination, load_ner_model
from src.factuality_eval import FactualityEvaluator
from src.plots import plot_all
from src.rouge_eval import rouge_scores
from src.summarizer import generate_or_load_summaries, print_device_details, require_cuda_available, resolve_device
from src.tfidf_eval import tfidf_cosine
from src.utils import ensure_dirs, markdown_table_from_df, runtime_info, set_seed, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate hallucination in XSum summarization models.")
    parser.add_argument("--sample_size", type=int, default=500)
    parser.add_argument("--split", type=str, default="validation")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--skip_generation", action="store_true")
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--require_cuda", action="store_true", help="Stop unless CUDA is available.")
    parser.add_argument("--save_every", type=int, default=10, help="Save partial generation results every N samples.")
    return parser.parse_args()


def build_metrics(generated_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str, str]:
    nlp = load_ner_model()
    factuality = FactualityEvaluator()
    rows = []
    entity_rows = []
    for _, row in generated_df.iterrows():
        for model in ["bart", "pegasus"]:
            summary_col = f"{model}_summary"
            generated_summary = row[summary_col]
            rouge = rouge_scores(row["reference_summary"], generated_summary)
            cosine = tfidf_cosine(row["document"], generated_summary)
            entities = entity_hallucination(nlp, row["document"], generated_summary)
            fact_score = factuality.score(
                row["document"],
                generated_summary,
                cosine,
                entities["entity_hallucination_rate"],
            )
            metric_row = {
                "sample_id": row["sample_id"],
                "model": model,
                **rouge,
                "tfidf_cosine": cosine,
                "factuality_score": fact_score,
                "factuality_metric_name": factuality.metric_name,
                **entities,
            }
            rows.append(metric_row)
            entity_rows.append(
                {
                    "sample_id": row["sample_id"],
                    "model": model,
                    "summary_entity_count": entities["summary_entity_count"],
                    "unsupported_entity_count": entities["unsupported_entity_count"],
                    "entity_hallucination_rate": entities["entity_hallucination_rate"],
                    "unsupported_entities": entities["unsupported_entities"],
                }
            )

    per_sample = pd.DataFrame(rows)
    entity_report = pd.DataFrame(entity_rows)
    summary = (
        per_sample.groupby(["model", "factuality_metric_name"], as_index=False)
        .agg(
            avg_rouge1=("rouge1", "mean"),
            avg_rouge2=("rouge2", "mean"),
            avg_rougeL=("rougeL", "mean"),
            avg_tfidf_cosine=("tfidf_cosine", "mean"),
            avg_factuality_score=("factuality_score", "mean"),
            avg_entity_hallucination_rate=("entity_hallucination_rate", "mean"),
        )
        .sort_values("model")
    )
    ordered = [
        "model",
        "avg_rouge1",
        "avg_rouge2",
        "avg_rougeL",
        "avg_tfidf_cosine",
        "avg_factuality_score",
        "factuality_metric_name",
        "avg_entity_hallucination_rate",
    ]
    summary = summary[ordered]
    numeric_cols = [col for col in summary.columns if col.startswith("avg_")]
    summary[numeric_cols] = summary[numeric_cols].round(4)
    return per_sample, summary, entity_report, factuality.metric_name, factuality.error


def build_manual_template(generated_df: pd.DataFrame, per_sample_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, sample in generated_df.iterrows():
        for model in ["bart", "pegasus"]:
            metric = per_sample_df[(per_sample_df["sample_id"] == sample["sample_id"]) & (per_sample_df["model"] == model)].iloc[0]
            rows.append(
                {
                    "sample_id": sample["sample_id"],
                    "model": model,
                    "document": sample["document"],
                    "reference_summary": sample["reference_summary"],
                    "generated_summary": sample[f"{model}_summary"],
                    "predicted_unsupported_entities": metric["unsupported_entities"],
                    "manual_label": "",
                }
            )
    return pd.DataFrame(rows)


def format_metrics_for_docs(summary_df: pd.DataFrame) -> pd.DataFrame:
    out = summary_df.copy()
    for col in out.columns:
        if col.startswith("avg_"):
            out[col] = out[col].map(lambda value: f"{float(value):.4f}")
    return out


def generation_note() -> str:
    if not GENERATION_METADATA_PATH.exists():
        return "Generation metadata was not available."
    metadata = json.loads(GENERATION_METADATA_PATH.read_text(encoding="utf-8"))
    lines = []
    for model, info in metadata.items():
        method = info.get("method", "unknown")
        error = info.get("error", "")
        lines.append(f"- {model}: {method}" + (f" ({error})" if error else ""))
    return "\n".join(lines)


def generation_methods() -> dict:
    if not GENERATION_METADATA_PATH.exists():
        return {}
    metadata = json.loads(GENERATION_METADATA_PATH.read_text(encoding="utf-8"))
    return {model: info.get("method", "unknown") for model, info in metadata.items()}


def generation_details() -> dict:
    if not GENERATION_METADATA_PATH.exists():
        return {}
    return json.loads(GENERATION_METADATA_PATH.read_text(encoding="utf-8"))


def verify_real_transformer_generation() -> None:
    details = generation_details()
    missing = [model for model in ["bart", "pegasus"] if model not in details]
    if missing:
        raise RuntimeError(f"Missing generation metadata for: {', '.join(missing)}")
    bad = []
    for model in ["bart", "pegasus"]:
        info = details[model]
        if not info.get("real_transformer_generation") or info.get("fallback_used") or "fallback" in info.get("method", ""):
            bad.append(f"{model}: {info}")
    if bad:
        raise RuntimeError("Final run requires real transformer generation for both models. Invalid status: " + " | ".join(bad))


def write_final_report(summary_df: pd.DataFrame, metadata: dict, factuality_metric: str, factuality_error: str) -> None:
    table = markdown_table_from_df(format_metrics_for_docs(summary_df))
    best_rouge = summary_df.sort_values("avg_rougeL", ascending=False).iloc[0]["model"]
    best_fact = summary_df.sort_values("avg_factuality_score", ascending=False).iloc[0]["model"]
    hallucination_low = summary_df.sort_values("avg_entity_hallucination_rate", ascending=True).iloc[0]["model"]
    methods = generation_methods()
    fallback_models = [model for model, method in methods.items() if "fallback" in method]
    fallback_note = ""
    if fallback_models:
        fallback_note = (
            "\n\nImportant interpretation note: "
            + ", ".join(fallback_models)
            + " did not complete transformer generation in this environment. Its rows are retained for pipeline completeness, but they evaluate the documented fallback summaries rather than successful model inference."
        )
    text = f"""# Evaluating Hallucination in Neural Text Summarization Systems Using XSum

## Problem Statement
Neural abstractive summarizers can produce fluent summaries that are not fully supported by the source document. This project evaluates that factual inconsistency problem on XSum by comparing two pretrained transformer summarizers with lexical overlap, document-summary similarity, entity support, and a factuality score.

## Dataset Description
The experiment uses the Hugging Face `EdinburghNLP/xsum` dataset. The executed run used the `{metadata['split']}` split with `{metadata['sample_size']}` sampled examples and seed `{metadata['seed']}`. The sampled rows are saved before inference so both models are evaluated on exactly the same documents.

## Architecture / Workflow
Dataset loading -> deterministic sampling -> preprocessing for TF-IDF -> BART and PEGASUS generation -> ROUGE, TF-IDF, entity hallucination, and factuality scoring -> CSV reports and matplotlib figures.

## Models Used
- `facebook/bart-large-xsum`
- `google/pegasus-xsum`

Generation status:
{generation_note()}

## Metrics Used
ROUGE-1, ROUGE-2, and ROUGE-L compare generated summaries with XSum references. TF-IDF cosine similarity compares cleaned source documents with cleaned generated summaries. Entity hallucination rate measures generated named entities that are not found in the source. The factuality metric used in this run was `{factuality_metric}`.

## Results
{table}

## Discussion
Based on average ROUGE-L, `{best_rouge}` had the better lexical overlap with the reference summaries in this run. Based on average factuality score, `{best_fact}` had the better consistency score. The lower entity hallucination rate was obtained by `{hallucination_low}`. Entity analysis mainly highlights possible extrinsic hallucination: named entities introduced in a generated summary without direct support in the source document. ROUGE and factuality can disagree because ROUGE rewards overlap with the reference summary, while factuality measures whether the generated content is supported by the source document.{fallback_note}

## Limitations
The entity check only detects named-entity mismatches and cannot catch every factual error. TF-IDF similarity is a lightweight lexical proxy. If SummaC is unavailable, the fallback factuality score is not a replacement for human factuality annotation.

## Future Scope
Future work can add human annotation, larger sample sizes, stronger NLI-based factuality metrics, newer summarization models, and error categories for intrinsic and extrinsic hallucination.
"""
    if factuality_error:
        text += f"\n## Factuality Fallback Note\nSummaC was not used successfully. Error or reason captured by the run: `{factuality_error}`\n"
    FINAL_REPORT_PATH.write_text(text, encoding="utf-8")


def latex_escape(text: str) -> str:
    return str(text).replace("_", "\\_")


def write_latex_snippet(summary_df: pd.DataFrame) -> None:
    rows = []
    for _, row in summary_df.iterrows():
        rows.append(
            f"{latex_escape(row['model'])} & {row['avg_rouge1']:.4f} & {row['avg_rouge2']:.4f} & "
            f"{row['avg_rougeL']:.4f} & {row['avg_tfidf_cosine']:.4f} & {row['avg_factuality_score']:.4f} & "
            f"{row['avg_entity_hallucination_rate']:.4f} \\\\"
        )
    best_rouge = summary_df.sort_values("avg_rougeL", ascending=False).iloc[0]["model"]
    best_fact = summary_df.sort_values("avg_factuality_score", ascending=False).iloc[0]["model"]
    content = r"""\begin{table}[t]
\centering
\caption{Automatic evaluation results on XSum.}
\begin{tabular}{lrrrrrr}
\hline
Model & R-1 & R-2 & R-L & TF-IDF & Fact. & Ent. Hall. \\
\hline
""" + "\n".join(rows) + r"""
\hline
\end{tabular}
\end{table}

""" + f"In this run, {latex_escape(best_rouge)} achieved the highest ROUGE-L score, while {latex_escape(best_fact)} achieved the highest factuality score. The entity hallucination rate reports the proportion of generated named entities that were not found in the source document.\n\n" + r"""\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{figures/rouge_comparison.png}
\caption{ROUGE comparison across summarization models.}
\end{figure}

\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{figures/factuality_comparison.png}
\caption{Factuality comparison across summarization models.}
\end{figure}

\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{figures/entity_hallucination_comparison.png}
\caption{Entity hallucination rate comparison.}
\end{figure}

\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{figures/rouge_vs_factuality_scatter.png}
\caption{ROUGE-L versus factuality score for individual samples.}
\end{figure}
"""
    LATEX_SNIPPET_PATH.write_text(content, encoding="utf-8")


def write_readme(summary_df: pd.DataFrame, metadata: dict, factuality_metric: str, factuality_error: str) -> None:
    table = markdown_table_from_df(format_metrics_for_docs(summary_df))
    fallbacks = "None"
    if factuality_metric == "factuality_proxy_score":
        fallbacks = "SummaC was unavailable or failed, so the documented factuality proxy was used."
    if factuality_error:
        fallbacks += f" Captured error: `{factuality_error}`"
    observations = [
        f"The executed sample size was {metadata['sample_size']} on the {metadata['split']} split.",
        f"The factuality metric used was {factuality_metric}.",
        f"{summary_df.sort_values('avg_rougeL', ascending=False).iloc[0]['model']} had the higher average ROUGE-L.",
        "Entity hallucination analysis identifies possible extrinsic hallucinations where generated entities are not supported by the source.",
        "The CSV outputs can be used directly for manual annotation and the later IEEE-style paper.",
    ]
    gen_note = generation_note()
    methods = generation_methods()
    fallback_models = [model for model, method in methods.items() if "fallback" in method]
    if fallback_models:
        observations.insert(
            3,
            "PEGASUS did not complete transformer generation here, so its reported scores are for the documented fallback summaries.",
        )
    else:
        observations.insert(
            3,
            f"{summary_df.sort_values('avg_factuality_score', ascending=False).iloc[0]['model']} had the higher average factuality score.",
        )
        observations.insert(
            4,
            f"{summary_df.sort_values('avg_entity_hallucination_rate', ascending=True).iloc[0]['model']} had the lower entity hallucination rate.",
        )
    obs_md = "\n".join(f"- {item}" for item in observations)
    details = generation_details()
    bart_real = details.get("bart", {}).get("real_transformer_generation", False)
    pegasus_real = details.get("pegasus", {}).get("real_transformer_generation", False)
    generation_fallback_used = any(info.get("fallback_used") or "fallback" in info.get("method", "") for info in details.values())
    interpretation_note = (
        "Both summarization systems used real transformer generation in this run."
        if bart_real and pegasus_real and not generation_fallback_used
        else "At least one generation column did not come from real transformer generation. Do not use this run as final paper-ready model comparison."
    )
    content = f"""# Evaluating Hallucination in Neural Text Summarization Systems Using XSum

## Objective
This project evaluates hallucination and factual inconsistency in neural abstractive summarization using the XSum dataset. It compares BART and PEGASUS summaries with ROUGE, TF-IDF source-summary similarity, named-entity support, and a factuality score.

## Dataset
- Dataset: `EdinburghNLP/xsum`
- Default split: `validation`
- Default sample size: `500`
- Executed sample size in this environment: `{metadata['sample_size']}`
- Sampling seed: `{metadata['seed']}`

## Architecture Diagram
```text
XSum dataset
  -> deterministic sample saved to outputs/sampled_xsum.csv
  -> preprocessing for TF-IDF
  -> BART and PEGASUS generation
  -> ROUGE + TF-IDF + spaCy entity analysis + factuality scoring
  -> CSV reports + figures + final_report.md + LaTeX snippet
```

## Setup
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Windows GPU Setup for RTX 4070
Use a clean virtual environment so CPU-only PyTorch does not accidentally remain installed:

```powershell
python -m venv .venv
.venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

If the `cu126` command fails, open the official PyTorch install selector and choose:
- OS: Windows
- Package: Pip
- Language: Python
- Compute Platform: CUDA

Then use the install command shown by the selector.

The full NVIDIA CUDA Toolkit is usually not required just to run PyTorch inference, because the CUDA-enabled PyTorch wheel includes the needed CUDA runtime. However, the latest NVIDIA driver must be installed and working. Verify the driver and PyTorch CUDA support before the final experiment:

```powershell
nvidia-smi
python check_cuda.py
```

## Commands
Full default command:
```bash
python run_pipeline.py --sample_size 500 --split validation --batch_size 1 --seed 42 --force --device cuda --require_cuda
```

Smoke-test command:
```bash
python run_pipeline.py --sample_size 10 --split validation --batch_size 2 --seed 42 --smoke_test
```

Recommended GPU sequence for an 8GB RTX 4070:
```bash
python run_pipeline.py --sample_size 100 --split validation --batch_size 1 --seed 42 --force --device cuda --require_cuda
python run_pipeline.py --sample_size 500 --split validation --batch_size 1 --seed 42 --force --device cuda --require_cuda
```

Useful options:
- `--force` regenerates sampled data and summaries.
- `--skip_generation` reuses `outputs/generated_summaries.csv`.
- `--device cuda` requests CUDA explicitly.
- `--require_cuda` stops the run unless PyTorch CUDA is available.
- `--device auto` selects CUDA if available, otherwise CPU. Do not use `auto` for final paper-ready runs.
- `--save_every 10` saves partial generation progress every 10 samples.

## Hardware and Runtime Info From Actual Run
```text
Timestamp: {metadata['timestamp_local']}
Platform: {metadata['platform']}
Python: {metadata['python']}
Torch: {metadata.get('torch', 'unavailable')}
Torch CUDA runtime: {metadata.get('torch_cuda_runtime', 'unknown')}
CUDA available: {metadata.get('cuda_available', 'unknown')}
CUDA device: {metadata.get('cuda_device_name', '')}
GPU memory: {metadata.get('cuda_total_memory_gb', '')} GB
Device used/requested: {metadata['device_requested_or_used']}
Batch size: {metadata['batch_size']}
Elapsed seconds: {metadata.get('elapsed_seconds', 'unknown')}
```

## Generation Status From Actual Run
{gen_note}

## Files Generated
- `outputs/generated_summaries.csv`
- `outputs/per_sample_metrics.csv`
- `outputs/metrics_summary.csv`
- `outputs/entity_hallucination_report.csv`
- `outputs/manual_annotation_template.csv`
- `outputs/final_report.md`
- `outputs/latex_results_snippet.tex`
- `outputs/figures/rouge_comparison.png`
- `outputs/figures/factuality_comparison.png`
- `outputs/figures/entity_hallucination_comparison.png`
- `outputs/figures/rouge_vs_factuality_scatter.png`

## Results
{table}

## Interpretation
ROUGE measures overlap with the reference summary, while the entity hallucination and factuality scores focus on support from the source document. A model can therefore score well on ROUGE while still introducing unsupported named entities. {interpretation_note}

## SummaC / Factuality Note
Factuality metric used: `{factuality_metric}`.

Fallback status: {fallbacks}

When SummaC is unavailable, `factuality_proxy_score` is computed as the average of TF-IDF source-summary cosine similarity and entity support ratio `(1 - entity_hallucination_rate)`.

## Limitations
The fallback factuality score is only a proxy. spaCy NER can miss entities or split them differently from human annotators. The automatic metrics should be complemented with manual labels for a stronger research paper.

## Future Work
Add human annotation, evaluate larger sample sizes, include NLI-based factuality metrics, compare more recent summarization models, and analyze intrinsic versus extrinsic hallucination categories.

## Copy This Back to ChatGPT
Exact sample size actually executed: `{metadata['sample_size']}`

Device used: `{metadata['device_requested_or_used']}`

GPU name: `{metadata.get('cuda_device_name', '')}`

GPU memory: `{metadata.get('cuda_total_memory_gb', '')}` GB

BART generation was real transformer generation: `{bart_real}`

PEGASUS generation was real transformer generation: `{pegasus_real}`

Any generation fallback used: `{generation_fallback_used}`

Final metrics table:

{table}

Factuality metric used: `{factuality_metric}`

Generated CSV files:
- `outputs/generated_summaries.csv`
- `outputs/per_sample_metrics.csv`
- `outputs/metrics_summary.csv`
- `outputs/entity_hallucination_report.csv`
- `outputs/manual_annotation_template.csv`

Figure paths:
- `outputs/figures/rouge_comparison.png`
- `outputs/figures/factuality_comparison.png`
- `outputs/figures/entity_hallucination_comparison.png`
- `outputs/figures/rouge_vs_factuality_scatter.png`

Errors or fallbacks:
- {fallbacks}
- Generation status: {gen_note.replace(chr(10), '; ')}

Observations:
{obs_md}
"""
    (PROJECT_ROOT / "README.md").write_text(content, encoding="utf-8")


def main() -> int:
    args = parse_args()
    start_time = time.time()
    ensure_dirs(OUTPUT_DIR, FIGURE_DIR)
    set_seed(args.seed)
    device = resolve_device(args.device)
    require_cuda_available(device, args.require_cuda)
    if args.batch_size is None:
        args.batch_size = 1 if device.startswith("cuda") else 4
    print_device_details(device)

    if args.smoke_test and args.sample_size > 10:
        print("Smoke test requested; reducing sample_size to 10.")
        args.sample_size = 10

    metadata = runtime_info(device, args.sample_size, args.split, args.seed, args.batch_size)
    sample_df = load_or_create_sample(args.split, args.sample_size, args.seed, force=args.force)

    if args.skip_generation:
        if not GENERATED_SUMMARIES_PATH.exists():
            raise FileNotFoundError("--skip_generation was passed but outputs/generated_summaries.csv does not exist.")
        generated_df = pd.read_csv(GENERATED_SUMMARIES_PATH)
    else:
        generated_df = generate_or_load_summaries(
            sample_df,
            args.batch_size,
            device,
            force=args.force,
            save_every=args.save_every,
        )
    if device.startswith("cuda") or args.require_cuda:
        verify_real_transformer_generation()

    per_sample_df, summary_df, entity_report_df, factuality_metric, factuality_error = build_metrics(generated_df)
    per_sample_df.to_csv(PER_SAMPLE_METRICS_PATH, index=False)
    summary_df.to_csv(METRICS_SUMMARY_PATH, index=False)
    entity_report_df.to_csv(ENTITY_REPORT_PATH, index=False)
    build_manual_template(generated_df, per_sample_df).to_csv(MANUAL_TEMPLATE_PATH, index=False)
    plot_all(summary_df, per_sample_df, FIGURE_DIR)

    metadata["elapsed_seconds"] = round(time.time() - start_time, 2)
    metadata["factuality_metric_name"] = factuality_metric
    metadata["factuality_error"] = factuality_error
    write_json(RUN_METADATA_PATH, metadata)
    write_final_report(summary_df, metadata, factuality_metric, factuality_error)
    write_latex_snippet(summary_df)
    write_readme(summary_df, metadata, factuality_metric, factuality_error)

    expected = [
        GENERATED_SUMMARIES_PATH,
        PER_SAMPLE_METRICS_PATH,
        METRICS_SUMMARY_PATH,
        ENTITY_REPORT_PATH,
        MANUAL_TEMPLATE_PATH,
        FINAL_REPORT_PATH,
        LATEX_SNIPPET_PATH,
        FIGURE_DIR / "rouge_comparison.png",
        FIGURE_DIR / "factuality_comparison.png",
        FIGURE_DIR / "entity_hallucination_comparison.png",
        FIGURE_DIR / "rouge_vs_factuality_scatter.png",
    ]
    missing = [str(path) for path in expected if not Path(path).exists()]
    if missing:
        raise RuntimeError(f"Missing expected output files: {missing}")

    print("\nFinal metrics table:")
    print(summary_df.to_string(index=False))
    print(f"\nOutputs written to: {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise SystemExit(130)
