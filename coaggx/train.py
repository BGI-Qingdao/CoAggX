"""Train the coaggregation model with species-grouped cross-validation."""
from __future__ import annotations

import argparse
import math
import pickle
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .manifest import index_by, load_manifest, measured_rate, write_tsv


def safe_corr(fn, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return NaN when the correlation is undefined."""
    if len(y_true) < 3 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        return float("nan")
    return float(fn(y_true, y_pred).statistic)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Summarize out-of-fold regression performance."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
        "pearson_r": safe_corr(pearsonr, y_true, y_pred),
        "spearman_r": safe_corr(spearmanr, y_true, y_pred),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-npz", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--model-out", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    with np.load(args.embedding_npz, allow_pickle=False) as data:
        sample_names = data["sample_names"].astype(str)
        x = data["x_embedding"].astype(np.float32)
        y = data["y"].astype(np.float32)
        chunk_counts = data["chunk_counts"].astype(int) if "chunk_counts" in data else np.zeros(len(sample_names), dtype=int)
    manifest = index_by(load_manifest(args.manifest), "sample_name")
    if sample_names.ndim != 1 or len(set(sample_names)) != len(sample_names) or set(sample_names) != set(manifest):
        raise ValueError("Embedding and measured manifest sample IDs must match.")
    if x.ndim != 2 or x.shape[0] != len(sample_names) or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("Invalid embedding matrix.")
    rates = np.array([measured_rate(manifest[name]) for name in sample_names], dtype=np.float32)
    if y.shape != rates.shape or not np.allclose(y, rates, atol=1e-4, rtol=0):
        raise ValueError("Embedding labels differ from the measured manifest.")
    if chunk_counts.shape != rates.shape or np.any(chunk_counts < 0):
        raise ValueError("Invalid per-sample chunk counts.")
    if len(sample_names) < 8:
        raise ValueError("Training requires at least eight measured samples.")
    groups = np.array([manifest[name]["species"] for name in sample_names], dtype=object)
    labels = np.array([manifest[name].get("label_class", "") for name in sample_names], dtype=object)
    n_groups = len(set(groups))
    n_splits = args.folds
    if not 2 <= n_splits <= n_groups:
        raise ValueError(f"Choose 2–{n_groups} species-grouped folds.")
    splitter = GroupKFold(n_splits=n_splits)

    alphas = np.logspace(-3, 4, 16)
    predictions: list[list[object]] = []
    y_pred_all = np.zeros_like(y, dtype=np.float32)
    fold_iter = splitter.split(x, y, groups)
    for fold, (train_idx, test_idx) in enumerate(fold_iter, start=1):
        model = Pipeline([
            ("scale", StandardScaler()),
            ("ridge", RidgeCV(alphas=alphas)),
        ])
        model.fit(x[train_idx], y[train_idx])
        pred = model.predict(x[test_idx]).astype(np.float32)
        y_pred_all[test_idx] = pred
        for idx, value in zip(test_idx, pred):
            predictions.append([
                fold,
                sample_names[idx],
                groups[idx],
                labels[idx],
                f"{float(y[idx]):.6g}",
                f"{float(value):.6g}",
                f"{float(value - y[idx]):.6g}",
                int(chunk_counts[idx]),
            ])

    overall = metrics(y, y_pred_all)
    metric_rows = [["cv_scheme", "group_kfold_by_species"]]
    metric_rows.extend([
        ["samples", len(sample_names)],
        ["species_groups", n_groups],
        ["folds", n_splits],
        ["features", x.shape[1]],
    ])
    metric_rows.extend([[k, f"{v:.6g}" if isinstance(v, float) else v] for k, v in overall.items()])

    final_model = Pipeline([
        ("scale", StandardScaler()),
        ("ridge", RidgeCV(alphas=alphas)),
    ])
    final_model.fit(x, y)
    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.model_out).open("wb") as fh:
        pickle.dump({"model": final_model, "sample_names": sample_names, "metrics": overall}, fh)

    pred_header = ["fold", "sample_name", "species", "label_class", "coaggregation_rate", "predicted_rate", "residual", "chunk_count"]
    predictions.sort(key=lambda row: (int(row[0]), str(row[2]), str(row[1])))
    write_tsv(Path(args.predictions), pred_header, predictions)
    write_tsv(Path(args.metrics), ["metric", "value"], metric_rows)
    print(f"samples={len(sample_names)} mae={overall['mae']:.4f} rmse={overall['rmse']:.4f}")


if __name__ == "__main__":
    main()
