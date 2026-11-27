"""Apply a trained CoAggX regressor to an unlabeled batch."""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

from .manifest import index_by, load_manifest, write_tsv


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict coaggregation rates for unlabeled genomes.")
    parser.add_argument("--embedding", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--rate-source", default="model_prediction")
    args = parser.parse_args()

    with np.load(args.embedding, allow_pickle=False) as data:
        names = data["sample_names"].astype(str)
        x = data["x_embedding"].astype(np.float32)
        chunk_counts = data["chunk_counts"].astype(int)
    rows = index_by(load_manifest(Path(args.manifest), primary_only=True), "sample_name")
    if names.ndim != 1 or len(set(names)) != len(names) or set(names) != set(rows):
        raise ValueError("Embedding and prediction manifest sample IDs must match.")
    if x.ndim != 2 or x.shape[0] != len(names) or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("Invalid embedding matrix.")
    if chunk_counts.shape != names.shape or np.any(chunk_counts < 0):
        raise ValueError("Invalid per-sample chunk counts.")

    with Path(args.model).open("rb") as handle:
        model = pickle.load(handle)["model"]
    if x.shape[1] != model.n_features_in_:
        raise ValueError(f"Model expects {model.n_features_in_} features, received {x.shape[1]}.")
    raw = model.predict(x).astype(np.float64)
    if not np.isfinite(raw).all():
        raise ValueError("The model produced non-finite predictions.")
    clipped = np.clip(raw, 0.0, 100.0)

    output_rows = []
    for name, value, bounded, chunks in zip(names, raw, clipped, chunk_counts):
        row = rows[name]
        output_rows.append([
            name,
            row["assembly_accession"],
            row["species"],
            row.get("row_index", ""),
            row.get("cluster_id", ""),
            f"{value:.6f}",
            f"{bounded:.6f}",
            int(chunks),
            args.rate_source,
        ])
    output_rows.sort(key=lambda row: float(row[5]), reverse=True)
    write_tsv(
        Path(args.predictions),
        [
            "sample_name",
            "assembly_accession",
            "species",
            "row_index",
            "cluster_id",
            "predicted_rate_raw",
            "predicted_rate_clipped",
            "chunk_count",
            "rate_source",
        ],
        output_rows,
    )

    quantiles = np.quantile(raw, [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1])
    summary = [
        ["samples", len(raw)],
        ["model", args.model],
        ["features", x.shape[1]],
        ["mean", f"{raw.mean():.6f}"],
        ["std", f"{raw.std():.6f}"],
        *[[name, f"{value:.6f}"] for name, value in zip(["min", "p05", "p25", "median", "p75", "p95", "max"], quantiles)],
        ["predicted_le_20", int(np.count_nonzero(raw <= 20))],
        ["predicted_20_to_50", int(np.count_nonzero((raw > 20) & (raw < 50)))],
        ["predicted_ge_50", int(np.count_nonzero(raw >= 50))],
        ["raw_below_0", int(np.count_nonzero(raw < 0))],
        ["raw_above_100", int(np.count_nonzero(raw > 100))],
    ]
    write_tsv(Path(args.summary), ["metric", "value"], summary)
    print(f"predicted samples={len(raw)} mean={raw.mean():.3f} range=({raw.min():.3f}, {raw.max():.3f})")


if __name__ == "__main__":
    main()
