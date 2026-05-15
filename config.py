from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
SAMPLED_DATA_PATH = OUTPUT_DIR / "sampled_xsum.csv"
GENERATED_SUMMARIES_PATH = OUTPUT_DIR / "generated_summaries.csv"
PER_SAMPLE_METRICS_PATH = OUTPUT_DIR / "per_sample_metrics.csv"
METRICS_SUMMARY_PATH = OUTPUT_DIR / "metrics_summary.csv"
ENTITY_REPORT_PATH = OUTPUT_DIR / "entity_hallucination_report.csv"
MANUAL_TEMPLATE_PATH = OUTPUT_DIR / "manual_annotation_template.csv"
FINAL_REPORT_PATH = OUTPUT_DIR / "final_report.md"
LATEX_SNIPPET_PATH = OUTPUT_DIR / "latex_results_snippet.tex"
RUN_METADATA_PATH = OUTPUT_DIR / "run_metadata.json"
GENERATION_METADATA_PATH = OUTPUT_DIR / "generation_metadata.json"

DATASET_NAME = "EdinburghNLP/xsum"
MODEL_SPECS = {
    "bart": "facebook/bart-large-xsum",
    "pegasus": "google/pegasus-xsum",
}

ENTITY_LABELS = {
    "PERSON",
    "ORG",
    "GPE",
    "LOC",
    "DATE",
    "NORP",
    "FAC",
    "EVENT",
    "PRODUCT",
    "WORK_OF_ART",
    "MONEY",
}
