#!/usr/bin/env python
"""Nested chronological evaluation of text representations for reaction magnitude."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

from nlp_project.config import load_yaml
from nlp_project.features.text import load_counts
from nlp_project.modeling.evaluate import clustered_bootstrap_delta, regression_metrics
from nlp_project.modeling.features import build_fold_features, design, prepare_table
from nlp_project.modeling.splits import FIRST_MODEL_YEAR, outer_folds
from nlp_project.paths import CONFIG_DIR, LOCAL_ARTIFACT_DIR, LOCAL_DATA_DIR

MODELS: dict[str, list[str]] = {
    "M0": ["controls"],
    "M1": ["controls", "tfidf"],
    "M2": ["controls", "topics"],
    "M3": ["controls", "finbert"],
    "M4": ["controls", "topics", "surprise"],
    "M5": ["controls", "topics", "surprise", "tone"],
    "T1": ["tfidf"],
    "T2": ["topics"],
    "T3": ["finbert"],
}
ALPHAS = [1.0, 10.0, 100.0, 1000.0, 10000.0]
SCALES = {"tfidf": [3.0, 10.0, 30.0], "dense": [0.1, 0.3, 1.0]}
LOGISTIC_C = [0.001, 0.01, 0.1]


def scale_grid(blocks: list[str]) -> list[float]:
    if blocks == ["controls"]:
        return [1.0]
    return SCALES["tfidf"] if "tfidf" in blocks else SCALES["dense"]


def fit_predict_ridge(features, blocks, alpha, scale, y_train):
    x_tr, x_ev = design(features, blocks, scale)
    model = Ridge(alpha=alpha).fit(x_tr, y_train)
    return model, model.predict(x_ev)


def tune(features, blocks, y_tr, y_ev, up_tr, up_ev):
    best_reg, best_clf = None, None
    for scale in scale_grid(blocks):
        x_tr, x_ev = design(features, blocks, scale)
        for alpha in ALPHAS:
            pred = Ridge(alpha=alpha).fit(x_tr, y_tr).predict(x_ev)
            mae = float(np.mean(np.abs(y_ev - pred)))
            if best_reg is None or mae < best_reg[0]:
                best_reg = (mae, alpha, scale)
        for c in LOGISTIC_C:
            clf = LogisticRegression(C=c, max_iter=2000, solver="liblinear").fit(x_tr, up_tr)
            auc = float(roc_auc_score(up_ev, clf.predict_proba(x_ev)[:, 1]))
            if best_clf is None or auc > best_clf[0]:
                best_clf = (auc, c, scale)
    return {"alpha": best_reg[1], "scale": best_reg[2], "inner_mae": best_reg[0]}, {
        "C": best_clf[1],
        "scale": best_clf[2],
        "inner_auc": best_clf[0],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=LOCAL_DATA_DIR / "processed")
    parser.add_argument("--output-dir", type=Path, default=LOCAL_ARTIFACT_DIR / "experiments")
    parser.add_argument("--n-topics", type=int, required=True)
    parser.add_argument("--target", default="impact")
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--bootstrap", type=int, default=1000)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    started = time.time()
    rep = load_yaml(CONFIG_DIR / "topics.yaml")["representation"]
    seed = int(load_yaml(CONFIG_DIR / "data.yaml")["project"]["random_seed"])
    folds = outer_folds(load_yaml(CONFIG_DIR / "splits.yaml"))
    tfidf_params = {
        "min_df": rep["minimum_document_frequency"],
        "max_df": rep["maximum_document_frequency"],
        "max_features": rep["maximum_features"],
        "sublinear_tf": rep["sublinear_term_frequency"],
    }

    table = prepare_table(pd.read_parquet(args.processed_dir / "model_table.parquet"))
    counts, terms = load_counts(str(args.processed_dir / "qa"))
    rows = pd.read_parquet(args.processed_dir / "qa_rows.parquet")["call_id"]
    position = pd.Series(np.arange(len(rows)), index=rows.to_numpy())
    if not table["call_id"].isin(position.index).all():
        raise RuntimeError("Some model-table calls are missing from the count matrix")
    counts = counts[position.loc[table["call_id"]].to_numpy()]

    finbert_path = args.processed_dir / "finbert_features.npz"
    finbert = None
    if finbert_path.exists():
        fb = np.load(finbert_path)
        stat_columns = fb["stat_columns"].tolist()
        keep = [i for i, c in enumerate(stat_columns) if c != "finbert_windows"]
        values = np.hstack([fb["embedding"].astype(float), fb["stats"][:, keep].astype(float)])
        lookup = pd.Series(np.arange(len(fb["call_id"])), index=fb["call_id"])
        if not table["call_id"].isin(lookup.index).all():
            raise RuntimeError("Some model-table calls are missing FinBERT features")
        finbert = values[lookup.loc[table["call_id"]].to_numpy()]
    model_names = [
        m for m in args.models.split(",") if finbert is not None or "finbert" not in MODELS[m]
    ]

    years = table["year"]
    y_all = table[args.target].to_numpy(dtype=float)
    up_all = table["car_up"].to_numpy(dtype=int)
    in_sample = years.ge(FIRST_MODEL_YEAR).to_numpy()

    predictions, fold_rows, params_log = [], [], {}
    for fold in folds:
        print(f"[{time.time() - started:.0f}s] fold {fold.name}", flush=True)
        inner = fold.inner()
        in_tr, in_ev = (m & in_sample for m in inner.masks(years))
        inner_features = build_fold_features(
            table,
            counts,
            finbert,
            in_tr,
            in_ev,
            tfidf_params=tfidf_params,
            n_topics=args.n_topics,
            seed=seed,
        )
        out_tr, out_ev = (m & in_sample for m in fold.masks(years))
        outer_features = build_fold_features(
            table,
            counts,
            finbert,
            out_tr,
            out_ev,
            tfidf_params=tfidf_params,
            n_topics=args.n_topics,
            seed=seed,
        )
        y_tr, y_ev = y_all[out_tr], y_all[out_ev]
        train_mean = float(y_tr.mean())
        for name in model_names:
            blocks = MODELS[name]
            reg_params, clf_params = tune(
                inner_features, blocks, y_all[in_tr], y_all[in_ev], up_all[in_tr], up_all[in_ev]
            )
            model, pred = fit_predict_ridge(
                outer_features, blocks, reg_params["alpha"], reg_params["scale"], y_tr
            )
            x_tr, x_ev = design(outer_features, blocks, clf_params["scale"])
            clf = LogisticRegression(C=clf_params["C"], max_iter=2000, solver="liblinear")
            prob = clf.fit(x_tr, up_all[out_tr]).predict_proba(x_ev)[:, 1]
            metrics = regression_metrics(y_ev, pred, train_mean)
            metrics["auc_up"] = float(roc_auc_score(up_all[out_ev], prob))
            fold_rows.append(
                {"fold": fold.name, "model": name, "n_eval": int(out_ev.sum()), **metrics}
            )
            params_log[f"{fold.name}/{name}"] = {
                "regression": reg_params,
                "classification": clf_params,
            }
            predictions.append(
                pd.DataFrame(
                    {
                        "call_id": table.loc[out_ev, "call_id"].to_numpy(),
                        "permno": table.loc[out_ev, "permno"].to_numpy(),
                        "fold": fold.name,
                        "model": name,
                        "y": y_ev,
                        "pred": pred,
                        "prob_up": prob,
                        "up": up_all[out_ev],
                        "train_mean": train_mean,
                    }
                )
            )
            print(
                f"   {name}: MAE={metrics['mae']:.4f} R2={metrics['r2_oos']:.4f} "
                f"AUC={metrics['auc_up']:.3f} params={reg_params}",
                flush=True,
            )

            if fold.name == "holdout" and name in {"M1", "M4"}:
                _save_interpretation(
                    args.output_dir, name, model, outer_features, blocks, terms, table
                )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    preds = pd.concat(predictions, ignore_index=True)
    preds.to_parquet(args.output_dir / "predictions.parquet", index=False)
    fold_metrics = pd.DataFrame(fold_rows)
    fold_metrics.to_csv(args.output_dir / "fold_metrics.csv", index=False)
    (args.output_dir / "selected_params.json").write_text(json.dumps(params_log, indent=2))

    boot_rows = []
    for scope, frame in (
        ("development", preds.loc[preds["fold"] != "holdout"]),
        ("holdout", preds.loc[preds["fold"] == "holdout"]),
    ):
        for name in model_names:
            if name == "M0" or name.startswith("T"):
                continue
            result = clustered_bootstrap_delta(frame, name, replicates=args.bootstrap, seed=seed)
            boot_rows.append({"scope": scope, "model": name, **result})
    pd.DataFrame(boot_rows).to_csv(args.output_dir / "bootstrap.csv", index=False)
    print(fold_metrics.pivot(index="model", columns="fold", values="mae").round(4))
    print(pd.DataFrame(boot_rows).round(4))
    print(f"done in {time.time() - started:.0f}s")


def _save_interpretation(output_dir, name, model, features, blocks, terms, table):
    output_dir.mkdir(parents=True, exist_ok=True)
    widths = [features.blocks[b][0].shape[1] for b in blocks]
    offsets = np.cumsum([0, *widths])
    coef = model.coef_
    if name == "M1":
        tfidf = features.extras["tfidf"]
        i = blocks.index("tfidf")
        weights = coef[offsets[i] : offsets[i + 1]]
        vocab = tfidf.vocabulary(terms)
        order = np.argsort(weights)
        pd.DataFrame(
            {
                "term_negative": vocab[order[:25]],
                "coef_negative": weights[order[:25]],
                "term_positive": vocab[order[::-1][:25]],
                "coef_positive": weights[order[::-1][:25]],
            }
        ).to_csv(output_dir / "tfidf_top_coefficients.csv", index=False)
    if name == "M4":
        i, j = blocks.index("topics"), blocks.index("surprise")
        pd.DataFrame(
            {
                "feature": [f"topic_{k}" for k in range(widths[i])]
                + ["topic_surprise", "no_history"],
                "coef": np.concatenate(
                    [coef[offsets[i] : offsets[i + 1]], coef[offsets[j] : offsets[j + 1]]]
                ),
            }
        ).to_csv(output_dir / "m4_coefficients.csv", index=False)
        surprise = features.extras["surprise"].assign(
            call_id=table["call_id"].to_numpy(),
            impact=table["impact"].to_numpy(),
            year=table["year"].to_numpy(),
            permno=table["permno"].to_numpy(),
        )
        surprise.to_parquet(output_dir / "holdout_fold_surprise.parquet", index=False)


if __name__ == "__main__":
    main()
