"""Generate synthetic strain features and exercise the normal train/predict CLIs."""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def main() -> None:
    rng = np.random.default_rng(42)
    train_names = [f"demo_train_{i:02d}" for i in range(20)]
    test_names = [f"demo_predict_{i:02d}" for i in range(4)]
    x_train = rng.normal(size=(len(train_names), 12)).astype(np.float32)
    x_test = rng.normal(size=(len(test_names), 12)).astype(np.float32)
    y = (50 + 10 * x_train[:, 0] - 5 * x_train[:, 1]).astype(np.float32)
    root = Path(__file__).resolve().parents[1]

    with TemporaryDirectory(prefix="coaggx-demo-") as tmp:
        work = Path(tmp)
        for prefix, names, matrix in (("train", train_names, x_train), ("unlabeled", test_names, x_test)):
            kwargs = {"y": y} if prefix == "train" else {}
            np.savez_compressed(work / f"{prefix}.npz", sample_names=np.array(names),
                                x_embedding=matrix, chunk_counts=np.ones(len(names), dtype=int), **kwargs)
            with (work / f"{prefix}.tsv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle, delimiter="\t")
                writer.writerow(["sample_name", "species", "assembly_accession", "coaggregation_rate"])
                for i, name in enumerate(names):
                    writer.writerow([name, f"Demo species {i // 4}", f"DEMO_{name}",
                                     f"{y[i]:.7f}" if prefix == "train" else ""])

        subprocess.run([
            sys.executable, "-m", "coaggx.train", "--manifest", str(work / "train.tsv"),
            "--embedding-npz", str(work / "train.npz"), "--predictions", str(work / "oof.tsv"),
            "--metrics", str(work / "metrics.tsv"), "--model-out", str(work / "ridge.pkl"),
        ], cwd=root, check=True)
        subprocess.run([
            sys.executable, "-m", "coaggx.predict", "--manifest", str(work / "unlabeled.tsv"),
            "--embedding", str(work / "unlabeled.npz"), "--model", str(work / "ridge.pkl"),
            "--predictions", str(work / "predictions.tsv"), "--summary", str(work / "summary.tsv"),
        ], cwd=root, check=True)

        with (work / "oof.tsv").open(encoding="utf-8") as handle:
            oof = list(csv.DictReader(handle, delimiter="\t"))
        with (work / "predictions.tsv").open(encoding="utf-8") as handle:
            predicted = list(csv.DictReader(handle, delimiter="\t"))
        if len(oof) != len(train_names) or len(predicted) != len(test_names):
            raise RuntimeError("Demo output row counts are incorrect.")
        if {row["sample_name"] for row in predicted} != set(test_names):
            raise RuntimeError("Demo prediction identifiers changed.")
        if not all(0 <= float(row["predicted_rate_clipped"]) <= 100 for row in predicted):
            raise RuntimeError("Demo predictions are outside 0–100.")
        print("CoAggX demo passed: 20 synthetic measured samples, five folds, four predictions.")


if __name__ == "__main__":
    main()
