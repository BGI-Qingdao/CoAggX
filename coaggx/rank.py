"""Rank protein candidates with the fixed CoAggX PFAM scoring rules."""
from __future__ import annotations

import argparse
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

from .manifest import iter_fasta, read_tsv, write_tsv


KEPT_LOCATIONS = {"Cellwall", "Extracellular", "CytoplasmicMembrane", "Unknown"}
FEATURES = [
    "measured_effect", "measured_significance", "predicted_effect", "predicted_significance",
    "measured_support", "predicted_support", "cross_source_consistency", "cellwall_or_extracellular",
    "cytoplasmic_membrane", "unknown_location", "rate_bonus", "multi_domain_bonus", "sequence_recurrence",
    "measured_candidate",
]
DEFAULT_WEIGHTS = np.array([2.0, 0.75, 0.50, 0.25, 2.0, 0.75, 1.0, 2.0, 1.0, 0.25, 1.0, 1.0, 0.75, 1.0])


def parse_psortb(path: Path) -> dict[str, tuple[str, float]]:
    """Read the final localization and confidence for each protein."""
    result: dict[str, tuple[str, float]] = {}
    current = ""
    waiting = False
    with path.open(encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.strip()
            if line.startswith("SeqID:"):
                current = line.split(":", 1)[1].strip().split()[0]
                waiting = False
            elif line.startswith("Final Prediction:"):
                waiting = True
            elif waiting and current and line:
                parts = line.split()
                try:
                    score = float(parts[1])
                except (IndexError, ValueError):
                    score = float("nan")
                result[current] = (parts[0], score)
                waiting = False
    return result


def parse_pfam(path: Path, kept_ids: set[str]) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Read distinct PFAM families per retained protein from HMMER domtblout."""
    protein_domains: dict[str, set[str]] = defaultdict(set)
    names: dict[str, str] = {}
    with path.open(encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            if not raw or raw.startswith("#"):
                continue
            parts = raw.split(maxsplit=5)
            if len(parts) < 5 or parts[0] not in kept_ids:
                continue
            protein_id, pfam_name, pfam_accession = parts[0], parts[3], parts[4]
            protein_domains[protein_id].add(pfam_accession)
            names.setdefault(pfam_accession, pfam_name)
    return {protein: sorted(domains) for protein, domains in protein_domains.items()}, names


def bh_fdr(items: list[tuple[str, float]]) -> dict[str, float]:
    """Apply Benjamini–Hochberg correction within one source."""
    ordered = sorted(items, key=lambda item: item[1])
    result: dict[str, float] = {}
    previous = 1.0
    total = len(ordered)
    for reverse_index, (key, pvalue) in enumerate(reversed(ordered), start=1):
        rank = total - reverse_index + 1
        previous = min(previous, pvalue * total / max(rank, 1), 1.0)
        result[key] = previous
    return result


def log2_ratio(high: float, low: float, pseudocount: float = 1e-4) -> float:
    """Calculate the log2 ratio of normalized group abundances."""
    return math.log2((high + pseudocount) / (low + pseudocount))


def choose_analysis_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Use one annotated high or low case per assembly and source."""
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["annotation_available"] == "1" and row["evidence_group"].endswith(("_high", "_low")):
            grouped[(row["data_source"], row["assembly_accession"])].append(row)
    selected = []
    for key, group in grouped.items():
        labels = {row["evidence_group"] for row in group}
        if len(labels) != 1:
            raise RuntimeError(f"Conflicting high and low labels for the same source and assembly: {key}: {sorted(labels)}")
        group.sort(key=lambda row: (row["sample_name"], row["analysis_id"]))
        selected.append(group[0])
    return sorted(selected, key=lambda row: (row["data_source"], row["assembly_accession"]))


def group_statistics(
    domains: list[str], high_ids: list[str], low_ids: list[str],
    sample_counts: dict[str, Counter[str]], sample_totals: Counter[str],
) -> dict[str, dict[str, float]]:
    """Estimate enrichment and adjust the one-sided Fisher p-values."""
    temporary: dict[str, dict[str, float]] = {}
    pvalues: list[tuple[str, float]] = []
    for domain in domains:
        high_present = sum(sample_counts[sample][domain] > 0 for sample in high_ids)
        low_present = sum(sample_counts[sample][domain] > 0 for sample in low_ids)
        high_norm = np.mean([
            sample_counts[sample][domain] / max(sample_totals[sample], 1) for sample in high_ids
        ]) if high_ids else 0.0
        low_norm = np.mean([
            sample_counts[sample][domain] / max(sample_totals[sample], 1) for sample in low_ids
        ]) if low_ids else 0.0
        pvalue = float(fisher_exact(
            [[high_present, len(high_ids) - high_present], [low_present, len(low_ids) - low_present]],
            alternative="greater",
        ).pvalue)
        temporary[domain] = {
            "high_present": high_present,
            "low_present": low_present,
            "high_mean_norm": float(high_norm),
            "low_mean_norm": float(low_norm),
            "log2_norm_ratio": log2_ratio(float(high_norm), float(low_norm)),
            "fisher_right_p": pvalue,
        }
        pvalues.append((domain, pvalue))
    fdr = bh_fdr(pvalues)
    for domain in domains:
        temporary[domain]["fdr"] = fdr[domain]
    return temporary


def sequence_hashes(protein_faa: Path, candidate_ids: set[str]) -> dict[str, str]:
    """Group identical sequences when counting recurrence across assemblies."""
    annotations: dict[str, str] = {}
    if not protein_faa.is_file():
        return annotations
    for header, sequence in iter_fasta(protein_faa):
        protein_id = header.split()[0]
        if protein_id not in candidate_ids:
            continue
        annotations[protein_id] = hashlib.sha1(sequence.encode("utf-8")).hexdigest()
    return annotations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Joint manifest from coaggx.manifest combine")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = choose_analysis_rows(read_tsv(args.manifest))
    observed_groups = {row["evidence_group"] for row in rows}
    if not {"measured_high", "measured_low"}.issubset(observed_groups):
        parser.error("Ranking requires annotated measured high and low assemblies.")
    if not {"predicted_high", "predicted_low"}.issubset(observed_groups):
        parser.error("Ranking requires annotated predicted high and low assemblies.")

    sample_counts: dict[str, Counter[str]] = defaultdict(Counter)
    sample_totals: Counter[str] = Counter()
    domain_names: dict[str, Counter[str]] = defaultdict(Counter)
    high_proteins: list[dict[str, object]] = []
    source_group_ids: dict[str, list[str]] = defaultdict(list)

    for index, row in enumerate(rows, start=1):
        unit_id = f"{row['data_source']}|{row['assembly_accession']}"
        source_group_ids[row["evidence_group"]].append(unit_id)
        psortb = parse_psortb(Path(row["psortb_result"]))
        kept = {protein for protein, (location, _) in psortb.items() if location in KEPT_LOCATIONS}
        pfam, names = parse_pfam(Path(row["pfam_result"]), kept)
        sample_totals[unit_id] = len(kept)
        for protein_id, domains in pfam.items():
            sample_counts[unit_id].update(domains)
        for accession, name in names.items():
            domain_names[accession][name] += 1

        if row["evidence_group"].endswith("_high"):
            sequence_map = sequence_hashes(Path(row["protein_faa"]), set(pfam))
            for protein_id in sorted(kept):
                domains = pfam.get(protein_id, [])
                if not domains:
                    continue
                location, psortb_score = psortb[protein_id]
                high_proteins.append({
                    "candidate_id": f"{row['analysis_id']}|{protein_id}",
                    "analysis_id": row["analysis_id"],
                    "data_source": row["data_source"],
                    "evidence_group": row["evidence_group"],
                    "sample_name": row["sample_name"],
                    "species": row["species"],
                    "assembly_accession": row["assembly_accession"],
                    "coaggregation_rate": float(row["coaggregation_rate"]),
                    "protein_id": protein_id,
                    "psortb_location": location,
                    "psortb_score": psortb_score,
                    "pfam_accessions": domains,
                    "protein_seq_sha1": sequence_map.get(protein_id, ""),
                })
        if index % 100 == 0:
            print(f"[parse] analysis_units={index}/{len(rows)} high_proteins={len(high_proteins)}", flush=True)

    domains = sorted({domain for counts in sample_counts.values() for domain in counts})
    measured = group_statistics(
        domains, source_group_ids["measured_high"], source_group_ids["measured_low"], sample_counts, sample_totals
    )
    predicted = group_statistics(
        domains, source_group_ids["predicted_high"], source_group_ids["predicted_low"], sample_counts, sample_totals
    )

    evidence: dict[str, dict[str, object]] = {}
    selected_domains: set[str] = set()
    for domain in domains:
        m, p = measured[domain], predicted[domain]
        measured_ok = m["log2_norm_ratio"] > 0.5 and m["fdr"] <= 0.20 and m["high_present"] >= 2
        predicted_ok = p["log2_norm_ratio"] > 0.5 and p["fdr"] <= 0.05 and p["high_present"] >= 5
        consistent = measured_ok and predicted_ok
        if measured_ok or predicted_ok:
            selected_domains.add(domain)
        evidence[domain] = {
            "pfam_accession": domain,
            "pfam_name": domain_names[domain].most_common(1)[0][0] if domain_names[domain] else "",
            "measured_high_present": int(m["high_present"]),
            "measured_low_present": int(m["low_present"]),
            "measured_log2_norm_ratio": float(m["log2_norm_ratio"]),
            "measured_fdr": float(m["fdr"]),
            "predicted_high_present": int(p["high_present"]),
            "predicted_low_present": int(p["low_present"]),
            "predicted_log2_norm_ratio": float(p["log2_norm_ratio"]),
            "predicted_fdr": float(p["fdr"]),
            "measured_support": int(measured_ok),
            "predicted_support": int(predicted_ok),
            "cross_source_consistency": int(consistent),
        }

    candidate_rows: list[dict[str, object]] = []
    feature_rows: list[list[float]] = []
    sequence_assemblies: dict[str, set[str]] = defaultdict(set)
    for protein in high_proteins:
        sequence_hash = str(protein["protein_seq_sha1"])
        if sequence_hash:
            sequence_assemblies[sequence_hash].add(str(protein["assembly_accession"]))
    for protein in high_proteins:
        supported = [domain for domain in protein["pfam_accessions"] if domain in selected_domains]
        if not supported:
            continue
        def default_domain_score(domain: str) -> float:
            """Calculate the fixed contribution of one PFAM family."""
            row = evidence[domain]
            return (
                min(max(float(row["measured_log2_norm_ratio"]), 0.0), 6.0) * DEFAULT_WEIGHTS[0]
                + min(-math.log10(max(float(row["measured_fdr"]), 1e-12)), 6.0) * DEFAULT_WEIGHTS[1]
                + min(max(float(row["predicted_log2_norm_ratio"]), 0.0), 6.0) * DEFAULT_WEIGHTS[2]
                + min(-math.log10(max(float(row["predicted_fdr"]), 1e-12)), 6.0) * DEFAULT_WEIGHTS[3]
                + int(row["measured_support"]) * DEFAULT_WEIGHTS[4]
                + int(row["predicted_support"]) * DEFAULT_WEIGHTS[5]
                + int(row["cross_source_consistency"]) * DEFAULT_WEIGHTS[6]
            )
        chosen = sorted(supported, key=lambda domain: (-default_domain_score(domain), domain))[:3]
        vector = np.zeros(len(FEATURES), dtype=np.float64)
        for domain in chosen:
            row = evidence[domain]
            vector[0] += min(max(float(row["measured_log2_norm_ratio"]), 0.0), 6.0)
            vector[1] += min(-math.log10(max(float(row["measured_fdr"]), 1e-12)), 6.0)
            vector[2] += min(max(float(row["predicted_log2_norm_ratio"]), 0.0), 6.0)
            vector[3] += min(-math.log10(max(float(row["predicted_fdr"]), 1e-12)), 6.0)
            vector[4] += int(row["measured_support"])
            vector[5] += int(row["predicted_support"])
            vector[6] += int(row["cross_source_consistency"])
        location = str(protein["psortb_location"])
        vector[7] = int(location in {"Cellwall", "Extracellular"})
        vector[8] = int(location == "CytoplasmicMembrane")
        vector[9] = int(location == "Unknown")
        vector[10] = max(float(protein["coaggregation_rate"]) - 50.0, 0.0) / 20.0
        vector[11] = max(len(chosen) - 1, 0)
        sequence_hash = str(protein["protein_seq_sha1"])
        vector[12] = min(len(sequence_assemblies.get(sequence_hash, set())), 5) if sequence_hash else 0
        vector[13] = int(protein["evidence_group"] == "measured_high")
        candidate_rows.append({
            **protein,
            "supported_pfam_accessions": "|".join(supported),
            "selected_pfam_accessions": "|".join(chosen),
            "selected_pfam_names": "|".join(str(evidence[domain]["pfam_name"]) for domain in chosen),
        })
        feature_rows.append(vector.tolist())

    matrix = np.asarray(feature_rows, dtype=np.float64)

    scores = matrix @ DEFAULT_WEIGHTS if len(matrix) else np.empty(0)
    candidate_ids = np.asarray([row["candidate_id"] for row in candidate_rows], dtype=str)
    order = np.lexsort((candidate_ids, -scores))
    fields = [
        "candidate_id", "data_source", "sample_name", "species", "assembly_accession",
        "coaggregation_rate", "protein_id", "psortb_location", "psortb_score",
        "selected_pfam_accessions", "supported_pfam_accessions", "selected_pfam_names",
    ]
    write_tsv(
        args.out_dir / "candidate_ranking.tsv", ["rank", *fields, "candidate_score"],
        (
            [rank, *(candidate_rows[index][field] for field in fields), f"{scores[index]:.6f}"]
            for rank, index in enumerate(order, 1)
        ),
    )
    evidence_fields = [
        "pfam_accession", "pfam_name", "measured_high_present", "measured_low_present",
        "measured_log2_norm_ratio", "measured_fdr", "predicted_high_present",
        "predicted_low_present", "predicted_log2_norm_ratio", "predicted_fdr",
        "measured_support", "predicted_support", "cross_source_consistency",
    ]
    evidence_rows = sorted(evidence.values(), key=lambda row: (
        -int(row["cross_source_consistency"]), -int(row["measured_support"]),
        -float(row["measured_log2_norm_ratio"]), str(row["pfam_accession"]),
    ))
    write_tsv(args.out_dir / "domain_evidence.tsv", evidence_fields,
              ([row[field] for field in evidence_fields] for row in evidence_rows))
    print(f"assemblies={len(rows)} tested_domains={len(domains)} candidates={len(candidate_rows)}")


if __name__ == "__main__":
    main()
