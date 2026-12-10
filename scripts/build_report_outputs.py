#!/usr/bin/env python
"""Build every report figure and table from saved pipeline artifacts.

Figures are drawn at the exact width they occupy in the report, with 12-point
fonts, so the text in every figure is 12 pt in the compiled PDF.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nlp_project.paths import LOCAL_ARTIFACT_DIR, LOCAL_DATA_DIR, REPORT_DIR

# Widths in inches: US Letter with 1-inch margins gives a 6.5-inch text block.
FULL_WIDTH = 6.5
HALF_WIDTH = 3.9  # minipage of 0.6 textwidth
NARROW_WIDTH = 2.4  # minipage of 0.37 textwidth

TABLE_LABELS = {
    "M0": "M0 controls",
    "M1": "M1 + TF-IDF",
    "M2": "M2 + topics",
    "M3": "M3 + FinBERT",
    "M4": "M4 + surprise",
    "M5": "M5 + tone",
    "T1": "TF-IDF only",
    "T2": "Topics only",
    "T3": "FinBERT only",
}
MODEL_SHORT = {
    "M1": "M1 TF-IDF",
    "M2": "M2 topics",
    "M3": "M3 FinBERT",
    "M4": "M4 +surprise",
    "M5": "M5 +tone disp.",
}
SHORT_TOPICS = {
    0: "Cloud & AI",
    1: "Banking",
    2: "Supply chain & pricing",
    3: "Clinical trials",
    4: "Real estate",
    5: "Media & streaming",
    6: "Retail brands",
    7: "Oil & gas",
    8: "Utilities",
    9: "Boilerplate",
}

plt.rcParams.update(
    {
        "font.size": 12,
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def latex_escape(text: str) -> str:
    return str(text).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("$", r"\$")


def signed(value: float) -> str:
    """Format a number with a math minus sign and an explicit plus sign."""
    if round(value, 4) == 0:
        return f"{0:.4f}"
    sign = "$-$" if value < 0 else "+"
    return f"{sign}{abs(value):.4f}"


def figure_topic_grid(grid: pd.DataFrame, k: int, out: Path) -> None:
    panels = [
        ("coherence_npmi", "Coherence"),
        ("stability", "Stability"),
        ("diversity", "Diversity"),
        ("heldout_error", "Held-out error"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(FULL_WIDTH, 2.3))
    for ax, (col, title) in zip(axes, panels, strict=True):
        std = grid.get(f"{col}_std", pd.Series(0, index=grid.index)).fillna(0)
        ax.errorbar(grid.index, grid[f"{col}_mean"], yerr=std, marker="o", ms=3, lw=1, capsize=2)
        ax.axvline(k, color="tab:red", ls="--", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("K")
        ax.set_xticks([10, 20, 30])
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def figure_prevalence(prevalence: pd.DataFrame, out: Path) -> None:
    rel = prevalence / prevalence.mean(axis=0)
    rel.columns = [SHORT_TOPICS[int(c.split("_")[1])] for c in rel.columns]
    years = rel.index.astype(int)
    fig, ax = plt.subplots(figsize=(FULL_WIDTH, 3.4))
    image = ax.imshow(rel.T.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=0.5, vmax=1.5)
    ax.set_xticks(range(len(years)), [f"'{str(y)[-2:]}" for y in years])
    ax.set_yticks(range(rel.shape[1]), rel.columns)
    ax.set_xlabel("Year")
    fig.colorbar(image, ax=ax, label="Share / topic average", fraction=0.04, pad=0.01)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def figure_model_comparison(folds: pd.DataFrame, boot: pd.DataFrame, out: Path) -> None:
    base = folds.loc[folds["model"] == "M0"].set_index("fold")["mae"]
    models = [m for m in ["M1", "M2", "M3", "M4", "M5"] if m in set(folds["model"])]
    dev_folds = [f for f in folds["fold"].unique() if f != "holdout"]
    markers = ["o", "s", "^"]
    fig, ax = plt.subplots(figsize=(HALF_WIDTH, 2.9))
    for i, model in enumerate(models):
        y = len(models) - 1 - i  # first model at the top
        rows = folds.loc[folds["model"] == model].set_index("fold")
        for j, fold in enumerate(dev_folds):
            ax.scatter(
                (rows.loc[fold, "mae"] - base[fold]) * 100,
                y + 0.15,
                marker=markers[j % 3],
                color="gray",
                s=28,
            )
        hold = boot.loc[(boot["scope"] == "holdout") & (boot["model"] == model)].iloc[0]
        xerr = [
            [(hold["delta_mae"] - hold["delta_mae_low"]) * 100],
            [(hold["delta_mae_high"] - hold["delta_mae"]) * 100],
        ]
        ax.errorbar(
            hold["delta_mae"] * 100,
            y - 0.15,
            xerr=xerr,
            fmt="D",
            color="tab:blue",
            ms=5,
            capsize=3,
        )
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(range(len(models)), [MODEL_SHORT[m] for m in reversed(models)])
    ax.set_xlabel(r"$\Delta$MAE vs M0 ($\times 100$)")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def figure_surprise(surprise: pd.DataFrame, out: Path) -> None:
    data = surprise.dropna(subset=["topic_surprise", "impact"])
    data = data.loc[data["year"] >= 2018].copy()
    data["decile"] = pd.qcut(data["topic_surprise"], 10, labels=False)
    fig, ax = plt.subplots(figsize=(NARROW_WIDTH, 2.9))
    for mask, color in (
        (data["year"] <= 2023, "gray"),
        (data["year"] >= 2024, "tab:blue"),
    ):
        g = data.loc[mask].groupby("decile")["impact"]
        mean, se = g.mean(), g.std() / np.sqrt(g.count())
        ax.errorbar(mean.index + 1, mean, yerr=1.96 * se, marker="o", ms=3, capsize=2, color=color)
    ax.set_xticks([2, 4, 6, 8, 10])
    ax.set_xlabel("Surprise decile")
    ax.set_ylabel("Mean reaction size")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def table_sample(flow: pd.DataFrame, text_stats: dict, table: pd.DataFrame) -> str:
    lines = [r"\begin{tabular}{lr}", r"\toprule", r"Step & Calls \\", r"\midrule"]
    for row in flow.itertuples():
        value = f"{row.calls:,}"
        if row.Index not in (0, len(flow) - 1) and row.calls:
            value = f"$-${value}"
        lines.append(f"{latex_escape(row.step)} & {value} \\\\")
    lines += [
        r"\midrule",
        f"Firms (tickers) & {table['symbol'].nunique():,} \\\\",
        f"Calls with tone dispersion & {table['tone_dispersion'].notna().mean():.1%} \\\\".replace(
            "%", r"\%"
        ),
        f"Median Q\\&A length (words) & {table['qa_words'].median():,.0f} \\\\",
        f"Q\\&A documents for topic modeling (2017--2025) & {text_stats['documents']:,} \\\\",
        f"Vocabulary after preprocessing, 2017--2023 & {text_stats['dev_tfidf_vocab']:,} "
        f"({text_stats['dev_tfidf_unigrams']:,} uni / {text_stats['dev_tfidf_bigrams']:,} bi) \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    return "\n".join(lines)


def table_topics(topics: pd.DataFrame, labels: pd.DataFrame, n_terms: int = 5) -> str:
    merged = topics.merge(labels, on="topic", how="left").sort_values(
        "mean_share_dev", ascending=False
    )
    lines = [
        r"\begin{tabular}{@{}r>{\raggedright\arraybackslash}p{2.3in}"
        r">{\raggedright\arraybackslash}p{3.1in}r@{}}",
        r"\toprule",
        r"\# & Label & Top terms & Share \\",
        r"\midrule",
    ]
    for row in merged.itertuples():
        terms = ", ".join(row.top_terms.split(", ")[:n_terms])
        lines.append(
            f"{row.topic} & {latex_escape(row.label)} & {latex_escape(terms)} & "
            f"{row.mean_share_dev:.1%} \\\\".replace("%", r"\%")
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_results(folds: pd.DataFrame, boot: pd.DataFrame) -> str:
    dev = folds.loc[folds["fold"] != "holdout"].groupby("model")["mae"].mean()
    hold = folds.loc[folds["fold"] == "holdout"].set_index("model")
    hboot = boot.loc[boot["scope"] == "holdout"].set_index("model")
    lines = [
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"Model & Dev.\ MAE & MAE & $R^2_{oos}$ & $\Delta$MAE [95\% CI] & AUC \\",
        r"\midrule",
    ]
    for model in TABLE_LABELS:
        if model == "T1":
            lines.append(r"\midrule \multicolumn{6}{@{}l}{\textit{Text only (no controls)}} \\")
        if model not in hboot.index:  # M0 is the reference; T1-T3 have no baseline bootstrap
            delta = "--"
        else:
            b = hboot.loc[model]
            delta = (
                f"{signed(b['delta_mae'])} "
                f"[{signed(b['delta_mae_low'])}, {signed(b['delta_mae_high'])}]"
            )
        h = hold.loc[model]
        lines.append(
            f"{TABLE_LABELS[model]} & {dev.loc[model]:.4f} & {h['mae']:.4f} & "
            f"{h['r2_oos']:.3f} & {delta} & {h['auc_up']:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--artifacts", type=Path, default=LOCAL_ARTIFACT_DIR)
    parser.add_argument("--processed-dir", type=Path, default=LOCAL_DATA_DIR / "processed")
    parser.add_argument("--output", type=Path, default=REPORT_DIR)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    figures, tables = args.output / "figures", args.output / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    grid = pd.read_csv(args.artifacts / "topic_grid" / "grid_summary.csv", index_col="k")
    figure_topic_grid(grid, args.k, figures / "topic_grid.pdf")

    labels = pd.read_csv(args.output / "topic_labels.csv")
    topics = pd.read_csv(args.artifacts / "topics" / "topics.csv")
    prevalence = pd.read_csv(args.artifacts / "topics" / "prevalence_by_year.csv", index_col="year")
    figure_prevalence(prevalence, figures / "topic_prevalence.pdf")
    (tables / "topics.tex").write_text(table_topics(topics, labels))

    table = pd.read_parquet(args.processed_dir / "model_table.parquet")
    flow = pd.read_csv(args.processed_dir / "sample_flow.csv")
    text_stats = json.loads((args.processed_dir / "text_stats.json").read_text())
    (tables / "sample.tex").write_text(table_sample(flow, text_stats, table))

    exp = args.artifacts / "experiments"
    folds = pd.read_csv(exp / "fold_metrics.csv")
    boot = pd.read_csv(exp / "bootstrap.csv")
    figure_model_comparison(folds, boot, figures / "model_comparison.pdf")
    (tables / "results.tex").write_text(table_results(folds, boot))
    figure_surprise(
        pd.read_parquet(exp / "holdout_fold_surprise.parquet"), figures / "surprise.pdf"
    )
    print(
        "Wrote",
        sorted(p.name for p in figures.iterdir()),
        sorted(p.name for p in tables.iterdir()),
    )


if __name__ == "__main__":
    main()
