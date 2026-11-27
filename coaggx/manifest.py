"""Read and validate local sample manifests and assemble a ranking cohort."""
from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path
from typing import Iterable

PATH_FIELDS = ("genome_fna", "protein_faa", "pfam_result", "psortb_result")


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"Missing or duplicate column names in {path}")
        rows = list(reader)
        if any(None in row or None in row.values() for row in rows):
            raise ValueError(f"Row width does not match the header in {path}")
        return rows


def write_tsv(path: Path, header: Iterable[str], rows: Iterable[Iterable[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(header)
        writer.writerows(rows)


def index_by(rows: list[dict[str, str]], field: str) -> dict[str, dict[str, str]]:
    index = {}
    for row in rows:
        key = row.get(field, "").strip()
        if not key or key in index:
            raise ValueError(f"Missing or duplicate {field}: {key!r}")
        index[key] = row
    return index


def load_manifest(
    path: Path, *, require_genomes: bool = False, primary_only: bool = False,
) -> list[dict[str, str]]:
    """Load one row per assembly and resolve file paths relative to the TSV."""
    rows = read_tsv(path)
    if primary_only:
        rows = [row for row in rows if row.get("assembly_primary_record", "1") == "1"]
    if not rows:
        raise ValueError(f"No samples in {path}")
    for row in rows:
        for field in ("sample_name", "species", "assembly_accession"):
            row[field] = row.get(field, "").strip()
            if not row[field]:
                raise ValueError(f"Missing {field} in {path}")
        for field in PATH_FIELDS:
            if row.get(field):
                row[field] = str((path.parent / row[field]).resolve())
        if require_genomes and not Path(row.get("genome_fna", "")).is_file():
            raise FileNotFoundError(f"Genome FASTA missing for {row['sample_name']}")
    index_by(rows, "sample_name")
    index_by(rows, "assembly_accession")
    return rows


def iter_fasta(path: Path) -> Iterable[tuple[str, str]]:
    header = ""
    chunks: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if line.startswith(">"):
                if header:
                    yield header, "".join(chunks)
                header, chunks = line[1:].strip(), []
            elif line:
                chunks.append(line)
    if header:
        yield header, "".join(chunks)


def clean_dna(sequence: str) -> str:
    return re.sub(r"[^ACGTN]", "N", sequence.upper().replace("U", "T"))


def measured_rate(row: dict[str, str]) -> float:
    value = float(row["coaggregation_rate"])
    if not 0 <= value <= 100:
        raise ValueError(f"Measured coaggregation rate must be 0–100: {row['sample_name']}")
    return value


def evidence_group(rate: float, source: str) -> str:
    if rate >= 50:
        return f"{source}_high"
    if rate <= 20:
        return f"{source}_low"
    return f"{source}_mid"


def combine(measured_path: Path, background_path: Path, prediction_path: Path, output: Path) -> None:
    measured = load_manifest(measured_path)
    background = load_manifest(background_path, primary_only=True)
    predictions = index_by(read_tsv(prediction_path), "assembly_accession")
    if set(predictions) != {row["assembly_accession"] for row in background}:
        raise ValueError("Prediction and background manifest assemblies must match.")
    measured_assemblies = {row["assembly_accession"] for row in measured}
    header = [
        "analysis_id", "data_source", "sample_name", "species", "assembly_accession",
        "coaggregation_rate", "coaggregation_rate_raw", "rate_source", "evidence_group",
        "annotation_available", "protein_faa", "pfam_result", "psortb_result",
    ]
    combined = []
    for source, rows in (("measured", measured), ("predicted", background)):
        for row in rows:
            assembly = row["assembly_accession"]
            if source == "measured":
                raw = rate = measured_rate(row)
                rate_source = source
                record_id = row["sample_name"]
            else:
                if assembly in measured_assemblies:
                    continue
                prediction = predictions[assembly]
                raw = float(prediction["predicted_rate_raw"])
                rate = float(prediction["predicted_rate_clipped"])
                if not math.isfinite(raw) or not math.isclose(rate, min(100, max(0, raw)), abs_tol=1e-6):
                    raise ValueError(f"Invalid raw/clipped prediction for {assembly}")
                rate_source = prediction.get("rate_source") or "model_prediction"
                record_id = row.get("record_id") or assembly
            annotations = [row.get(field, "") for field in PATH_FIELDS[1:]]
            for value in annotations:
                if value and not Path(value).is_file():
                    raise FileNotFoundError(f"Missing annotation input for {assembly}: {value}")
            available = int(all(annotations))
            combined.append([
                f"{source}/{record_id}", source, row["sample_name"], row["species"], assembly,
                f"{rate:.6f}", f"{raw:.6f}", rate_source, evidence_group(rate, source),
                available, *annotations,
            ])
    if len({row[0] for row in combined}) != len(combined):
        raise ValueError("Joint analysis identifiers are duplicated.")
    write_tsv(output, header, combined)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="Validate a sample TSV and resolve paths")
    prepare.add_argument("--input", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--primary-only", action="store_true")
    joint = sub.add_parser("combine", help="Combine measured and predicted cohorts by assembly")
    for name in ("measured", "background", "predictions", "output"):
        joint.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        rows = load_manifest(args.input, require_genomes=True, primary_only=args.primary_only)
        header = list(rows[0])
        write_tsv(args.output, header, ([row.get(field, "") for field in header] for row in rows))
    else:
        combine(args.measured, args.background, args.predictions, args.output)


if __name__ == "__main__":
    main()
