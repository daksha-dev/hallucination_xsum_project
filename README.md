# Evaluating Hallucination in Neural Text Summarization Systems Using XSum

## Objective
This project evaluates hallucination and factual inconsistency in neural abstractive summarization using the XSum dataset. It compares BART and PEGASUS summaries with ROUGE, TF-IDF source-summary similarity, named-entity support, and a factuality score.

## Dataset
- Dataset: `EdinburghNLP/xsum`
- Default split: `validation`
- Default sample size: `500`
- Executed sample size in this environment: `500`
- Sampling seed: `42`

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
.venv\Scripts\activate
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
Timestamp: 2026-05-13 20:56:44
Platform: Windows-10-10.0.26200-SP0
Python: 3.11.9
Torch: 2.12.0+cu126
Torch CUDA runtime: 12.6
CUDA available: True
CUDA device: NVIDIA GeForce RTX 4070 Laptop GPU
GPU memory: 8.0 GB
Device used/requested: cuda
Batch size: 1
Elapsed seconds: 823.23
```

## Generation Status From Actual Run
- bart: real_transformer_generation
- pegasus: real_transformer_generation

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
| model | avg_rouge1 | avg_rouge2 | avg_rougeL | avg_tfidf_cosine | avg_factuality_score | factuality_metric_name | avg_entity_hallucination_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bart | 0.4469 | 0.2188 | 0.3671 | 0.1934 | 0.3611 | factuality_proxy_score | 0.4712 |
| pegasus | 0.4681 | 0.2420 | 0.3922 | 0.1804 | 0.3526 | factuality_proxy_score | 0.4752 |

## Interpretation
ROUGE measures overlap with the reference summary, while the entity hallucination and factuality scores focus on support from the source document. A model can therefore score well on ROUGE while still introducing unsupported named entities. Both summarization systems used real transformer generation in this run.

## SummaC / Factuality Note
Factuality metric used: `factuality_proxy_score`.

Fallback status: SummaC was unavailable or failed, so the documented factuality proxy was used. Captured error: `SummaC initialized but failed during scoring: transformers.tokenization_utils_fast.PreTrainedTokenizerFast._batch_encode_plus() got multiple values for keyword argument 'truncation_strategy'`

When SummaC is unavailable, `factuality_proxy_score` is computed as the average of TF-IDF source-summary cosine similarity and entity support ratio `(1 - entity_hallucination_rate)`.

## Limitations
The fallback factuality score is only a proxy. spaCy NER can miss entities or split them differently from human annotators. The automatic metrics should be complemented with manual labels for a stronger research paper.

## Future Work
Add human annotation, evaluate larger sample sizes, include NLI-based factuality metrics, compare more recent summarization models, and analyze intrinsic versus extrinsic hallucination categories.

## Copy This Back to ChatGPT
Exact sample size actually executed: `500`

Device used: `cuda`

GPU name: `NVIDIA GeForce RTX 4070 Laptop GPU`

GPU memory: `8.0` GB

BART generation was real transformer generation: `True`

PEGASUS generation was real transformer generation: `True`

Any generation fallback used: `False`

Final metrics table:

| model | avg_rouge1 | avg_rouge2 | avg_rougeL | avg_tfidf_cosine | avg_factuality_score | factuality_metric_name | avg_entity_hallucination_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bart | 0.4469 | 0.2188 | 0.3671 | 0.1934 | 0.3611 | factuality_proxy_score | 0.4712 |
| pegasus | 0.4681 | 0.2420 | 0.3922 | 0.1804 | 0.3526 | factuality_proxy_score | 0.4752 |

Factuality metric used: `factuality_proxy_score`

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
- SummaC was unavailable or failed, so the documented factuality proxy was used. Captured error: `SummaC initialized but failed during scoring: transformers.tokenization_utils_fast.PreTrainedTokenizerFast._batch_encode_plus() got multiple values for keyword argument 'truncation_strategy'`
- Generation status: - bart: real_transformer_generation; - pegasus: real_transformer_generation

Observations:
- The executed sample size was 500 on the validation split.
- The factuality metric used was factuality_proxy_score.
- pegasus had the higher average ROUGE-L.
- bart had the higher average factuality score.
- bart had the lower entity hallucination rate.
- Entity hallucination analysis identifies possible extrinsic hallucinations where generated entities are not supported by the source.
- The CSV outputs can be used directly for manual annotation and the later IEEE-style paper.
