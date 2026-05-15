from pathlib import Path

import matplotlib.pyplot as plt


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_all(summary_df, per_sample_df, figure_dir: Path) -> None:
    models = summary_df["model"].tolist()

    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(models))
    width = 0.25
    ax.bar([i - width for i in x], summary_df["avg_rouge1"], width, label="ROUGE-1")
    ax.bar(list(x), summary_df["avg_rouge2"], width, label="ROUGE-2")
    ax.bar([i + width for i in x], summary_df["avg_rougeL"], width, label="ROUGE-L")
    ax.set_xticks(list(x), models)
    ax.set_ylabel("Average F1")
    ax.set_title("ROUGE Comparison")
    ax.legend()
    _save(fig, figure_dir / "rouge_comparison.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(models, summary_df["avg_factuality_score"], color=["#4477AA", "#66CC99"])
    ax.set_ylabel("Average factuality score")
    ax.set_title("Factuality Comparison")
    _save(fig, figure_dir / "factuality_comparison.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(models, summary_df["avg_entity_hallucination_rate"], color=["#CC6677", "#AA4499"])
    ax.set_ylabel("Average rate")
    ax.set_title("Entity Hallucination Rate")
    _save(fig, figure_dir / "entity_hallucination_comparison.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    for model, group in per_sample_df.groupby("model"):
        ax.scatter(group["rougeL"], group["factuality_score"], alpha=0.7, label=model)
    ax.set_xlabel("ROUGE-L")
    ax.set_ylabel("Factuality score")
    ax.set_title("ROUGE-L vs Factuality")
    ax.legend()
    _save(fig, figure_dir / "rouge_vs_factuality_scatter.png")
