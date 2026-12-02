"""Regenerate the report's vector figures and paired-ablation statistics."""

from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, MultipleLocator


REPORT = Path(__file__).resolve().parent
EXPERIMENTS = REPORT.parent / "experiments"
FULL = EXPERIMENTS / "results_full_cpu_corrected"
ABLATION = EXPERIMENTS / "results_lambda_ablation"
FULL_WEIGHT = EXPERIMENTS / "results_lambda_full_movielens"
FIGURES = REPORT / "figures"
DATASETS = {
    "Grocery_and_Gourmet_Food": "Amazon Grocery",
    "ML_1MTOPK": "MovieLens-1M",
}
PILOTS = {"Grocery_Pilot": "Grocery pilot", "ML_1M_Pilot": "MovieLens pilot"}
MODELS = ["BPRMF", "LightGCN", "SimGCL"]
SEEDS = (2026, 2027, 2028)
RATES = (0.20, 0.01)
ACCENT = "#195574"
SECOND = "#B45430"
SEED_COLORS = ("#8096A6", "#4F879D", "#B78C72")
TEST_METRICS = ("HR@10", "NDCG@10", "HR@20", "NDCG@20")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.labelcolor": "#263747",
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#DBE4E9",
    "grid.linewidth": 0.65, "text.color": "#263747", "pdf.fonttype": 42,
})


def save(fig, name):
    fig.savefig(FIGURES / name, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)


def full_results(full):
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 2.75), sharey=True, layout="constrained")
    for ax, (dataset, title) in zip(axes, DATASETS.items()):
        scores = full.loc[full.dataset == dataset].set_index("model").loc[MODELS]
        positions = np.arange(len(MODELS))
        for metric, offset, color in (("HR@20", -0.18, ACCENT), ("NDCG@20", 0.18, SECOND)):
            bars = ax.bar(positions + offset, scores[metric], width=0.34, label=metric, color=color)
            ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        ax.set(title=title, xticks=positions, xticklabels=MODELS, ylim=(0, 0.80))
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
    axes[0].set_ylabel("Test score")
    axes[0].legend(loc="upper right", frameon=False, ncol=2, fontsize=8)
    save(fig, "full_results.pdf")


def final_metrics(text, split):
    matches = re.findall(rf"{split}\s+After Training: \(([^\n]+)\)", text)
    return {key: float(value) for key, value in
            (part.strip().split(":") for part in matches[-1].split(","))} if matches else {}


def training_log(folder, scores):
    for log in sorted(folder.glob("*/attempt-*.txt"), key=lambda path: path.name, reverse=True):
        text = log.read_bytes().decode("utf-8", errors="ignore")
        metrics = final_metrics(text, "Test")
        if metrics and all(metrics[key] == scores[key] for key in TEST_METRICS):
            return text
    raise ValueError(f"No complete log matches the result in {folder}.")


def validation_curves(full):
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 2.75), layout="constrained")
    epoch_pattern = r"Epoch\s+(\d+)\s+loss=[^\r\n]*?dev=\([^\r\n]*?NDCG@20:([0-9.]+)"
    for ax, (dataset, title) in zip(axes, DATASETS.items()):
        scores = full.loc[(full.dataset == dataset) & (full.model == "SimGCL")].iloc[0]
        text = training_log(FULL / "runs" / dataset / "SimGCL", scores)
        curve = [(int(n), float(value)) for n, value in re.findall(epoch_pattern, text)]
        best = int(re.search(r"Best Iter\(dev\)=\s*(\d+)", text)[1])
        x, y = zip(*curve)
        ax.plot(x, y, color=ACCENT, linewidth=1.8, marker="o" if len(x) < 12 else None)
        ax.scatter(best, dict(curve)[best], color=SECOND, s=44, zorder=3, label=f"Best: epoch {best}")
        ax.set(title=title, xlabel="Training epoch", ylabel="Dev NDCG@20")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.legend(loc="best", frameon=False, fontsize=8)
    save(fig, "validation_curves.pdf")


def full_weight_results(full):
    dataset = "ML_1MTOPK"
    movie = full.loc[full.dataset == dataset].set_index("model")
    sample = (FULL_WEIGHT / "evaluation" / "SimGCL-low-sampled.txt").read_text(encoding="utf-8")
    items = (
        ("LightGCN", "", "reference", movie.loc["LightGCN"]),
        ("SimGCL", "0.20", "reference", movie.loc["SimGCL"]),
        ("SimGCL", "0.01", "low", final_metrics(sample, "Test")),
    )
    rows = []
    latex = []
    for model, weight, tag, scores in items:
        if tag == "reference":
            fit = training_log(FULL / "runs" / dataset / model, scores)
            epoch = int(re.search(r"Best Iter\(dev\)=\s*(\d+)", fit)[1])
            dev = final_metrics(fit, "Dev")["NDCG@20"]
        else:
            fit = (FULL_WEIGHT / "epoch1-fit.txt").read_text(encoding="utf-8")
            epoch = 1
            dev = final_metrics(sample, "Dev")["NDCG@20"]
            fit_dev = re.search(r"Epoch\s+1\s+loss=[^\n]+NDCG@20:([0-9.]+)", fit)[1]
            if float(fit_dev) != dev:
                raise ValueError("The first-epoch snapshot does not match its validation log.")
        if epoch != 1:
            raise ValueError("The matched-budget table requires first-epoch checkpoints.")
        catalog_path = FULL_WEIGHT / "evaluation" / f"{model}-{tag}-catalog.txt"
        catalog = final_metrics(catalog_path.read_text(encoding="utf-8"), "Test")
        row = {
            "model": model, "cl_rate": weight, "checkpoint_epoch": epoch, "dev_NDCG@20": dev,
            "test_sampled_NDCG@20": scores["NDCG@20"], "test_sampled_HR@20": scores["HR@20"],
            "test_catalog_NDCG@20": catalog["NDCG@20"], "test_catalog_HR@20": catalog["HR@20"],
        }
        rows.append(row)
        latex.append(f"{model} & {'--' if model == 'LightGCN' else weight}"
                     f" & {dev:.4f} & {scores['NDCG@20']:.4f} & {scores['HR@20']:.4f}"
                     f" & {catalog['NDCG@20']:.4f} & {catalog['HR@20']:.4f} " + r"\\")
    pd.DataFrame(rows).to_csv(FULL_WEIGHT / "comparison.csv", index=False, float_format="%.4f")
    definitions = [
        rf"\newcommand{{\MovieFullLowTest}}{{{rows[-1]['test_sampled_NDCG@20']:.4f}}}",
        rf"\newcommand{{\MovieFullLowDev}}{{{rows[-1]['dev_NDCG@20']:.4f}}}",
        rf"\newcommand{{\MovieFullLowCatalog}}{{{rows[-1]['test_catalog_NDCG@20']:.4f}}}",
        "\\newcommand{\\FullWeightRows}{%\n" + "\n".join(latex) + "\n}",
    ]
    (FIGURES / "full_weight_values.tex").write_text("\n".join(definitions) + "\n", encoding="utf-8")


def ablation_results():
    rows = pd.concat(
        [pd.read_csv(ABLATION / f"simgcl_tuning_seed{s}.csv") for s in SEEDS],
        ignore_index=True,
    )
    actual = set(rows[["dataset", "seed", "cl_rate"]].itertuples(index=False, name=None))
    expected = {(dataset, seed, rate) for dataset in PILOTS for seed in SEEDS for rate in RATES}
    if len(rows) != len(expected) or actual != expected or not rows.include_ego.eq(0).all():
        raise ValueError("Expected exactly one paired result per dataset, seed and weight.")
    scores = ["dev_NDCG@20", "test_NDCG@20", "test_HR@20"]
    if not np.isfinite(rows[scores].to_numpy()).all():
        raise ValueError("Missing or non-finite ablation scores.")
    grouped = rows.groupby(["dataset", "cl_rate"])[scores].agg(["mean", "std"])
    grouped.columns = ["_".join(key) for key in grouped.columns]
    grouped.to_csv(ABLATION / "summary.csv", float_format="%.6f")

    fig, axes = plt.subplots(1, 2, figsize=(8.3, 2.75), layout="constrained")
    latex_rows = []
    definitions = []
    for ax, (dataset, title), labels, prefix in zip(
        axes, PILOTS.items(), ("Grocery 子集", "MovieLens 子集"), ("Grocery", "Movie"),
    ):
        paired = rows[rows.dataset.eq(dataset)].pivot(index="seed", columns="cl_rate", values="test_NDCG@20")
        for (seed, scores_for_seed), color in zip(paired.iterrows(), SEED_COLORS):
            ax.plot([0, 1], scores_for_seed[list(RATES)], color=color, linewidth=1.1,
                    marker="o", markersize=3.5, label=f"Seed {seed}")
        ax.plot([0, 1], paired[list(RATES)].mean(), color=ACCENT, linewidth=2.5,
                marker="D", markersize=5.5, label="Mean")
        ax.set(title=title, ylabel="Test NDCG@20", xlabel="Contrastive weight",
               xticks=[0, 1], xticklabels=["0.20", "0.01"], xlim=(-0.14, 1.14))
        ax.legend(frameon=False, fontsize=7, loc="best", ncol=2)
        for rate, tag in zip(RATES, ("Base", "Low")):
            data = grouped.loc[(dataset, rate)]
            d, t = data["dev_NDCG@20_mean"], data["test_NDCG@20_mean"]
            ds, ts = data["dev_NDCG@20_std"], data["test_NDCG@20_std"]
            latex_rows.append(f"{labels} & {rate:.2f} & " +
                              rf"\({d:.4f}\pm{ds:.4f}\) & \({t:.4f}\pm{ts:.4f}\) \\")
            definitions.append(rf"\newcommand{{\{prefix}{tag}Mean}}{{{t:.4f}}}")
        delta = paired[0.01] - paired[0.20]
        definitions.append(rf"\newcommand{{\{prefix}Delta}}{{{delta.mean():+.4f}}}")
        print(f"{title} — paired test changes: {', '.join(f'{x:+.4f}' for x in delta)}")
    definitions.append("\\newcommand{\\AblationRows}{%\n" + "\n".join(latex_rows) + "\n}")
    (FIGURES / "ablation_values.tex").write_text("\n".join(definitions) + "\n", encoding="utf-8")
    save(fig, "lambda_ablation.pdf")


def main():
    FIGURES.mkdir(exist_ok=True)
    full = pd.read_csv(FULL / "results.csv")
    full_results(full)
    validation_curves(full)
    ablation_results()
    full_weight_results(full)


if __name__ == "__main__":
    main()
