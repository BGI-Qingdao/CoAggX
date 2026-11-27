"""Extract Evo representations from local genome FASTA files."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .manifest import clean_dna, iter_fasta, load_manifest, write_tsv


def iter_chunks(
    genome_fna: Path,
    chunk_size: int,
    min_chunk_len: int,
    quality: dict[str, int],
):
    """Yield non-overlapping chunks and report filtering by contig."""
    for _, seq in iter_fasta(genome_fna):
        clean = clean_dna(seq)
        quality["original_bp"] += len(clean)
        quality["n_count"] += clean.count("N")
        for start in range(0, len(clean), chunk_size):
            chunk = clean[start:start + chunk_size]
            if len(chunk) < min_chunk_len:
                quality["short_tail_bp"] += len(chunk)
                continue
            if "N" in chunk:
                quality["n_filtered_bp"] += len(chunk)
                continue
            quality["kept_bp"] += len(chunk)
            quality["chunk_count"] += 1
            yield chunk


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--evo-source", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--config-name", default="evo-1-8k-base_inference.yml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quality", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--chunk-dtype", choices=("float16", "float32"), default="float16")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")

    from .evo import hidden_mean_max, load_local_evo_model
    from .manifest import measured_rate

    rows = load_manifest(args.manifest, require_genomes=True)
    labeled = [row.get("coaggregation_rate", "").strip().casefold() not in {"", "nan"} for row in rows]
    if any(labeled) and not all(labeled):
        parser.error("Use separate manifests for measured and unlabeled samples.")
    model, tokenizer = load_local_evo_model(
        args.model_dir, args.evo_source.resolve(), config_name=args.config_name, device=args.device,
    )
    vectors = []
    quality_rows = []
    for row in rows:
        quality = dict(original_bp=0, n_count=0, kept_bp=0, n_filtered_bp=0, short_tail_bp=0, chunk_count=0)
        batch = []
        means = []
        maxima = []

        def pool_batch() -> None:
            mean, maximum = hidden_mean_max(model, tokenizer, batch, args.device)
            means.append(mean.astype(args.chunk_dtype).astype(np.float32))
            maxima.append(maximum.astype(args.chunk_dtype).astype(np.float32))
            batch.clear()

        for chunk in iter_chunks(Path(row["genome_fna"]), 8192, 512, quality):
            batch.append(chunk)
            if len(batch) == args.batch_size:
                pool_batch()
        if batch:
            pool_batch()
        if not means:
            raise ValueError(f"No eligible genome chunks for {row['sample_name']}")
        vector = np.concatenate([np.concatenate(means).mean(axis=0), np.concatenate(maxima).max(axis=0)])
        if vector.shape != (8192,) or not np.isfinite(vector).all():
            raise ValueError(f"Invalid Evo-1-8k-base representation for {row['sample_name']}: {vector.shape}")
        vectors.append(vector)
        quality_rows.append([
            row["sample_name"], row["assembly_accession"], quality["original_bp"], quality["n_count"],
            quality["kept_bp"], quality["n_filtered_bp"], quality["short_tail_bp"], quality["chunk_count"],
            f"{quality['kept_bp'] / quality['original_bp']:.9f}",
        ])
    payload = {
        "sample_names": np.array([row["sample_name"] for row in rows]),
        "x_embedding": np.stack(vectors),
        "chunk_counts": np.array([row[-2] for row in quality_rows], dtype=np.int32),
    }
    if all(labeled):
        payload["y"] = np.array([measured_rate(row) for row in rows], dtype=np.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    write_tsv(args.quality, [
        "sample_name", "assembly_accession", "original_bp", "n_count", "kept_bp",
        "n_filtered_bp", "short_tail_bp", "chunk_count", "retained_fraction",
    ], quality_rows)
    print(f"Embedded {len(vectors)} samples into {payload['x_embedding'].shape[1]} features.")


if __name__ == "__main__":
    main()
