#!/usr/bin/env python
"""Build every report figure and table from saved pipeline artifacts."""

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

MODEL_LABELS = {
    "M0": "M0: controls only",
    "M1": "M1: + TF-IDF",
    "M2": "M2: + NMF topics",
    "M3": "M3: + FinBERT",
    "M4": "M4: + topics + surprise",
    "M5": "M5: + surprise + tone disp.",
    "T1": "TF-IDF only",
    "T2": "NMF topics only",
    "T3": "FinBERT only",
}
SHORT_LABELS = {
    "M1": "M1\nTF-IDF",
    "M2": "M2\ntopics",
    "M3": "M3\nFinBERT",
    "M4": "M4\n+surprise",
    "M5": "M5\n+tone",
}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def latex_escape(text: str) -> str:
    return str(text).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("$", r"\$")


def figure_topic_grid(grid: pd.DataFrame, k: int, out: Path) -> None:
    panels = [
        ("coherence_npmi", "NPMI coherence (higher better)"),
        ("stability", "Stability across subsamples"),
        ("diversity", "Topic diversity"),
        ("heldout_error", "Held-out reconstruction error"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 1.9))
    for ax, (col, title) in zip(axes, panels, strict=True):
        std = grid.get(f"{col}_std", pd.Series(0, index=grid.index)).fillna(0)
        ax.errorbar(grid.index, grid[f"{col}_mean"], yerr=std, marker="o", ms=3, lw=1, capsize=2)
        ax.axvline(k, color="tab:red", ls="--", lw=0.8)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("K")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def figure_prevalence(prevalence: pd.DataFrame, labels: pd.Series, out: Path) -> None:
    rel = prevalence / prevalence.mean(axis=0)
    rel.columns = [labels.get(int(c.split("_")[1]), c) for c in rel.columns]
    fig, ax = plt.subplots(figsize=(7.2, 0.28 * rel.shape[1] + 0.8))
    image = ax.imshow(rel.T.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=0.5, vmax=1.5)
    ax.set_xticks(range(len(rel.index)), rel.index.astype(int))
    ax.set_yticks(range(rel.shape[1]), rel.columns, fontsize=7.5)
    fig.colorbar(image, ax=ax, label="Share / topic average", fraction=0.03, pad=0.01)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def figure_model_comparison(folds: pd.DataFrame, boot: pd.DataFrame, out: Path) -> None:
    base = folds.loc[folds["model"] == "M0"].set_index("fold")["mae"]
    models = [m for m in ["M1", "M2", "M3", "M4", "M5"] if m in set(folds["model"])]
    fig, ax = plt.subplots(figsize=(4.4, 2.6))
    dev_folds = [f for f in folds["fold"].unique() if f != "holdout"]
    markers = ["o", "s", "^"]
    for i, model in enumerate(models):
        rows = folds.loc[folds["model"] == model].set_index("fold")
        for j, fold in enumerate(dev_folds):
            ax.scatter(
                i - 0.15,
                (rows.loc[fold, "mae"] - base[fold]) * 100,
                marker=markers[j % 3],
                color="gray",
                s=14,
                label=fold.replace("validate_", "dev ") if i == 0 else None,
            )
        hold = boot.loc[(boot["scope"] == "holdout") & (boot["model"] == model)].iloc[0]
        ax.errorbar(
            i + 0.15,
            hold["delta_mae"] * 100,
            yerr=[
                [(hold["delta_mae"] - hold["delta_mae_low"]) * 100],
                [(hold["delta_mae_high"] - hold["delta_mae"]) * 100],
            ],
            fmt="D",
            color="tab:blue",
            ms=5,
            capsize=3,
            label="holdout (95% CI)" if i == 0 else None,
        )
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(models)), [SHORT_LABELS[m] for m in models], fontsize=8)
    ax.set_ylabel(r"$\Delta$MAE vs M0 ($\times 100$)")
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.3))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def figure_surprise(surprise: pd.DataFrame, out: Path) -> None:
    data = surprise.dropna(subset=["topic_surprise", "impact"])
    data = data.loc[data["year"] >= 2018].copy()
    data["decile"] = pd.qcut(data["topic_surprise"], 10, labels=False)
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for period, mask, color in (
        ("2018-2023", data["year"] <= 2023, "gray"),
        ("2024-2025 (holdout)", data["year"] >= 2024, "tab:blue"),
    ):
        g = data.loc[mask].groupby("decile")["impact"]
        mean, se = g.mean(), g.std() / np.sqrt(g.count())
        ax.errorbar(
            mean.index + 1,
            mean,
            yerr=1.96 * se,
            marker="o",
            ms=3,
            capsize=2,
            color=color,
            label=period,
        )
    ax.set_xlabel("Topic-surprise decile")
    ax.set_ylabel("Mean reaction magnitude $y$")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def table_sample(
    flow: pd.DataFrame, text_stats: dict, topic_summary: dict, table: pd.DataFrame
) -> str:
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


def table_topics(topics: pd.DataFrame, labels: pd.DataFrame, n_terms: int = 7) -> str:
    merged = topics.merge(labels, on="topic", how="left").sort_values(
        "mean_share_dev", ascending=False
    )
    lines = [
        r"\begin{tabular}{@{}rlp{7.4cm}r@{}}",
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
    dev = folds.loc[folds["fold"] != "holdout"].groupby("model")[["mae", "r2_oos", "auc_up"]].mean()
    hold = folds.loc[folds["fold"] == "holdout"].set_index("model")
    hboot = boot.loc[boot["scope"] == "holdout"].set_index("model")
    lines = [
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Development (2021--23 mean)}"
        r" & \multicolumn{4}{c}{Final holdout (2024--25)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(l){5-8}",
        r"Model & MAE & $R^2_{oos}$ & AUC & MAE & $R^2_{oos}$"
        r" & $\Delta$MAE vs M0 [95\% CI] & AUC \\",
        r"\midrule",
    ]
    for model in [m for m in MODEL_LABELS if m in dev.index]:
        if model == "T1":
            lines.append(r"\midrule \multicolumn{8}{@{}l}{\textit{Text only (no controls)}} \\")
        delta = "--"
        if model in hboot.index:
            b = hboot.loc[model]
            low, mid, high = (
                f"{v:+.4f}".replace("-0.0000", "0.0000").replace("+0.0000", "0.0000")
                for v in (b["delta_mae_low"], b["delta_mae"], b["delta_mae_high"])
            )
            delta = f"{mid} [{low}, {high}]"
        d, h = dev.loc[model], hold.loc[model]
        lines.append(
            f"{MODEL_LABELS[model]} & {d['mae']:.4f} & {d['r2_oos']:.3f} & {d['auc_up']:.3f} & "
            f"{h['mae']:.4f} & {h['r2_oos']:.3f} & {delta} & {h['auc_up']:.3f} \\\\"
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
    label_map = labels.set_index("topic")["label"]
    topics = pd.read_csv(args.artifacts / "topics" / "topics.csv")
    prevalence = pd.read_csv(args.artifacts / "topics" / "prevalence_by_year.csv", index_col="year")
    figure_prevalence(prevalence, label_map, figures / "topic_prevalence.pdf")
    (tables / "topics.tex").write_text(table_topics(topics, labels))

    table = pd.read_parquet(args.processed_dir / "model_table.parquet")
    flow = pd.read_csv(args.processed_dir / "sample_flow.csv")
    text_stats = json.loads((args.processed_dir / "text_stats.json").read_text())
    topic_summary = json.loads((args.artifacts / "topics" / "summary.json").read_text())
    (tables / "sample.tex").write_text(table_sample(flow, text_stats, topic_summary, table))

    exp = args.artifacts / "experiments"
    folds = pd.read_csv(exp / "fold_metrics.csv")
    boot = pd.read_csv(exp / "bootstrap.csv")
    figure_model_comparison(folds, boot, figures / "model_comparison.pdf")
    (tables / "results.tex").write_text(table_results(folds, boot))
    figure_surprise(
        pd.read_parquet(exp / "holdout_fold_surprise.parquet"), figures / "surprise.pdf"
    )
    print(
        "Wrote", sorted(p.name for p in figures.iterdir()), sorted(p.name for p in tables.iterdir())
    )


if __name__ == "__main__":
    main()
