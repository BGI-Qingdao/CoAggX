"""Evaluate strain representations with the same saved species-grouped folds."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from coaggx.manifest import index_by, read_tsv

REPRESENTATIONS = {
    "onehot": ("One-hot", 256, "chunk_counts"),
    "kmer": ("4/5-mer", 1280, "chunk_counts"),
    "dnabert2": ("DNABERT-2", 1536, "subchunk_counts"),
    "prokbert": ("ProkBERT", 768, "chunk_counts"),
}


def read_features(path: Path, reference: np.ndarray, width: int, count_field: str):
    with np.load(path, allow_pickle=False) as archive:
        names = archive["sample_names"].astype(str)
        vectors = archive["x_embedding"]
        counts = archive[count_field]
    if names.ndim != 1 or len(set(names)) != len(names) or set(names) != set(reference):
        raise ValueError(f"Sample identifiers differ in {path}")
    if vectors.shape != (len(names), width) or not np.isfinite(vectors).all():
        raise ValueError(f"Invalid representation matrix in {path}")
    if counts.shape != names.shape or np.any(counts < 1):
        raise ValueError(f"Invalid chunk counts in {path}")
    positions = {name: index for index, name in enumerate(names)}
    order = [positions[name] for name in reference]
    return vectors[order], counts[order]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evo", type=Path, required=True)
    parser.add_argument("--folds", type=Path, required=True, help="Out-of-fold TSV from coaggx.train")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    for method in REPRESENTATIONS:
        parser.add_argument(f"--{method}", type=Path, required=True)
    args = parser.parse_args()

    with np.load(args.evo, allow_pickle=False) as data:
        samples = data["sample_names"].astype(str)
        labels = data["y"]
    if labels.shape != samples.shape or not np.isfinite(labels).all():
        raise ValueError("Invalid Evo labels.")
    evo, evo_counts = read_features(args.evo, samples, 8192, "chunk_counts")
    base = index_by(read_tsv(args.folds), "sample_name")
    if set(samples) != set(base):
        raise ValueError("Saved folds and Evo samples differ.")
    if not np.allclose(labels, [float(base[name]["coaggregation_rate"]) for name in samples], atol=1e-4, rtol=0):
        raise ValueError("Saved fold labels and Evo labels differ.")
    folds = np.array([int(base[name]["fold"]) for name in samples])
    species = np.array([base[name]["species"] for name in samples])
    reference = np.array([float(base[name]["predicted_rate"]) for name in samples])
    if set(folds) != set(range(1, 6)) or not np.isfinite(reference).all():
        raise ValueError("Provide finite predictions and exactly five saved validation folds.")
    for name in set(species):
        if not name or len(set(folds[species == name])) != 1:
            raise ValueError(f"Invalid or split species group: {name!r}")

    matrices = {"Evo": evo}
    for method, (name, width, count_field) in REPRESENTATIONS.items():
        features, counts = read_features(getattr(args, method), samples, width, count_field)
        valid = np.all((evo_counts <= counts) & (counts <= 2 * evo_counts)) if method == "dnabert2" else np.array_equal(counts, evo_counts)
        if not valid:
            raise ValueError(f"{name} chunk counts differ from the Evo input windows.")
        matrices[name] = features

    constructors = {
        "Ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 16))),
        "Random forest": lambda: RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, max_features=0.33, random_state=42, n_jobs=args.jobs,
        ),
        "SVR": lambda: TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), SVR(C=1, epsilon=0.1)), transformer=StandardScaler(),
        ),
    }
    results = []
    for name, matrix in matrices.items():
        for regressor, build in constructors.items():
            for fold in range(1, 6):
                test = folds == fold
                if np.count_nonzero(test) < 2:
                    raise ValueError(f"Fold {fold} has too few observations.")
                if (name, regressor) == ("Evo", "Ridge"):
                    pred = reference[test]
                else:
                    pred = build().fit(matrix[~test], labels[~test]).predict(matrix[test])
                score = r2_score(labels[test], pred)
                correlation = pearsonr(labels[test], pred).statistic
                results.append((name, regressor, fold, score, correlation))
    if not np.isfinite([row[3:] for row in results]).all():
        raise ValueError("At least one fold has an undefined performance metric.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["representation", "regressor", "fold", "r2", "pearson_r"])
        writer.writerows(results)
    print(f"Wrote {len(results)} fold metrics.")


if __name__ == "__main__":
    main()
