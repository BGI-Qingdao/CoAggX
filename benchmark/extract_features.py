"""Extract One-hot, 4/5-mer, DNABERT-2 or ProkBERT features for benchmarking."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from coaggx.manifest import clean_dna, iter_fasta, load_manifest


BASE_MAP = np.full(256, -1, dtype=np.int8)
for idx, ch in enumerate(b"ACGT"):
    BASE_MAP[ch] = idx


def iter_clean_chunks(genome_fna: Path, chunk_size: int = 8192, min_chunk_len: int = 512):
    """Yield the same N-free windows as the Evo workflow."""
    for _header, seq in iter_fasta(genome_fna):
        clean = clean_dna(seq)
        for offset in range(0, len(clean), chunk_size):
            chunk = clean[offset:offset + chunk_size]
            if len(chunk) < min_chunk_len or "N" in chunk:
                continue
            yield chunk


def extract_onehot_strain(genome_fna: Path, n_bins: int = 32, chunk_size: int = 8192, min_chunk_len: int = 512) -> tuple[np.ndarray, int]:
    """Pool 32 per-chunk position bins across the strain to 256 features."""
    chunk_vecs = []
    for chunk in iter_clean_chunks(genome_fna, chunk_size=chunk_size, min_chunk_len=min_chunk_len):
        arr = np.frombuffer(chunk.encode("ascii"), dtype=np.uint8)
        codes = BASE_MAP[arr]
        oh = np.zeros((len(codes), 4), dtype=np.float32)
        valid = codes >= 0
        oh[valid, codes[valid]] = 1.0
        # Pad or split evenly into n_bins
        splits = np.array_split(oh, n_bins, axis=0)
        binned = np.stack([s.mean(axis=0) if len(s) > 0 else np.zeros(4, dtype=np.float32) for s in splits], axis=0)
        chunk_vecs.append(binned.reshape(-1))
    if not chunk_vecs:
        dim = n_bins * 4 * 2
        return np.zeros(dim, dtype=np.float32), 0
    mat = np.stack(chunk_vecs, axis=0)
    return np.concatenate([mat.mean(axis=0), mat.max(axis=0)]).astype(np.float32), len(chunk_vecs)


def extract_kmer_strain(genome_fna: Path, chunk_size: int = 8192, min_chunk_len: int = 512) -> tuple[np.ndarray, int]:
    """Concatenate normalized frequencies for all 4-mers and 5-mers."""
    c4 = np.zeros(256, dtype=np.float64)
    c5 = np.zeros(1024, dtype=np.float64)
    n_chunks = 0
    for chunk in iter_clean_chunks(genome_fna, chunk_size=chunk_size, min_chunk_len=min_chunk_len):
        n_chunks += 1
        arr = np.frombuffer(chunk.encode("ascii"), dtype=np.uint8)
        codes = BASE_MAP[arr].astype(np.int32)
        if len(codes) >= 4:
            idx4 = (codes[:-3] << 6) | (codes[1:-2] << 4) | (codes[2:-1] << 2) | codes[3:]
            c4 += np.bincount(idx4, minlength=256)
        if len(codes) >= 5:
            idx5 = (codes[:-4] << 8) | (codes[1:-3] << 6) | (codes[2:-2] << 4) | (codes[3:-1] << 2) | codes[4:]
            c5 += np.bincount(idx5, minlength=1024)
    f4 = c4 / max(c4.sum(), 1.0)
    f5 = c5 / max(c5.sum(), 1.0)
    return np.concatenate([f4, f5]).astype(np.float32), n_chunks


def load_dnabert2(model_dir: Path, device: str):
    import torch
    from transformers import AutoConfig, AutoTokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    model_dir = str(model_dir.resolve())
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    if not hasattr(cfg, "pad_token_id") or cfg.pad_token_id is None:
        cfg.pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    cls = get_class_from_dynamic_module("bert_layers.BertModel", model_dir, local_files_only=True)
    sys.modules[cls.__module__].flash_attn_qkvpacked_func = None
    model = cls(cfg, add_pooling_layer=False)
    sd = torch.load(f"{model_dir}/pytorch_model.bin", map_location="cpu", weights_only=True)
    sd_clean = {k[len("bert."):] if k.startswith("bert.") else k: v for k, v in sd.items() if not k.startswith("cls.")}
    missing, unexpected = model.load_state_dict(sd_clean, strict=False)
    if any(not key.endswith(("position_ids", "token_type_ids")) for key in missing) or unexpected:
        raise ValueError(f"Unexpected DNABERT-2 checkpoint keys: {missing}, {unexpected}")
    model = model.to(device=device, dtype=torch.float32).eval()
    return model, tok


def load_prokbert(model_dir: Path, source_dir: Path, device: str):
    import torch

    sys.path.insert(0, str(source_dir.resolve()))
    from models import ProkBertConfig, ProkBertModel
    from tokenizer import LCATokenizer

    config = ProkBertConfig.from_pretrained(model_dir, local_files_only=True)
    model, info = ProkBertModel.from_pretrained(
        model_dir, config=config, add_pooling_layer=False, output_loading_info=True, local_files_only=True,
    )
    if getattr(model.encoder.layer[0].attention.self, "distance_embedding", None) is None:
        raise ValueError("ProkBERT-mini-long requires relative-distance attention. Use Transformers 4.57.6.")
    if info["missing_keys"] or any(not key.startswith("cls.") for key in info["unexpected_keys"]):
        raise ValueError(f"Incompatible ProkBERT weights: {info}")
    tokenizer = LCATokenizer(vocab_file=str(model_dir / "vocab.txt"), kmer=config.kmer, shift=config.shift)
    return model.eval().to(device=device, dtype=torch.bfloat16), tokenizer


def dnabert_features(model, tokenizer, chunks: list[str], device: str, batch_size: int):
    import torch

    windows = [chunk[start:start + 4096] for chunk in chunks
               for start in range(0, len(chunk), 4096) if len(chunk) - start >= 512]
    means, maxima = [], []
    with torch.inference_mode():
        for start in range(0, len(windows), batch_size):
            encoded = tokenizer(windows[start:start + batch_size], padding=True, truncation=True,
                                max_length=2048, return_tensors="pt").to(device)
            hidden = model(**encoded)[0].float()
            mask = encoded["attention_mask"].bool()
            means.append(((hidden * mask[..., None]).sum(1)
                          / mask.sum(1, keepdim=True).clamp(min=1)).cpu().numpy())
            maxima.append(hidden.masked_fill(~mask[..., None], -torch.inf).amax(1).cpu().numpy())
    return np.concatenate([np.concatenate(means).mean(0), np.concatenate(maxima).max(0)]), len(windows)


def prokbert_features(model, tokenizer, chunks: list[str], device: str, batch_size: int):
    import torch

    windows = sorted(
        (chunk[start:start + 1024] for chunk in chunks for start in range(0, len(chunk), 1024)), key=len,
    )
    total, maximum, tokens = None, None, 0
    with torch.inference_mode(), torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
        for start in range(0, len(windows), batch_size):
            encoded = tokenizer(windows[start:start + batch_size], padding=True, return_tensors="pt").to(device)
            mask = encoded["attention_mask"].bool()
            for special_token in tokenizer.all_special_ids:
                mask &= encoded["input_ids"] != special_token
            keep = mask.any(dim=1)
            if not keep.any():
                continue
            encoded = {key: value[keep] for key, value in encoded.items()}
            mask = mask[keep]
            hidden = model(**encoded)[0].float()
            subtotal = (hidden * mask[..., None]).sum((0, 1))
            peak = hidden.masked_fill(~mask[..., None], -torch.inf).amax((0, 1))
            total = subtotal if total is None else total + subtotal
            maximum = peak if maximum is None else torch.maximum(maximum, peak)
            tokens += mask.sum()
    if total is None:
        raise ValueError("No valid ProkBERT tokens in the genome.")
    return torch.cat((total / tokens, maximum)).cpu().numpy(), len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--method", choices=("onehot", "kmer", "dnabert2", "prokbert"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--prokbert-source", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    rows = load_manifest(args.manifest, require_genomes=True)
    classical = {"onehot": extract_onehot_strain, "kmer": extract_kmer_strain}
    if args.method in {"dnabert2", "prokbert"} and not args.model_dir:
        parser.error("--model-dir is required for neural features.")
    if args.method == "dnabert2":
        model, tokenizer = load_dnabert2(args.model_dir, args.device)
    elif args.method == "prokbert":
        if not args.prokbert_source:
            parser.error("--prokbert-source is required for ProkBERT.")
        model, tokenizer = load_prokbert(args.model_dir, args.prokbert_source, args.device)
    vectors, counts = [], []
    for row in rows:
        genome = Path(row["genome_fna"])
        if args.method in classical:
            vector, count = classical[args.method](genome)
        else:
            chunks = list(iter_clean_chunks(genome))
            if not chunks:
                raise ValueError(f"No eligible genome chunks for {row['sample_name']}")
            extractor = dnabert_features if args.method == "dnabert2" else prokbert_features
            vector, count = extractor(model, tokenizer, chunks, args.device, args.batch_size)
        width = {"onehot": 256, "kmer": 1280, "dnabert2": 1536, "prokbert": 768}[args.method]
        if not count or vector.shape != (width,) or not np.isfinite(vector).all():
            raise ValueError(f"Invalid {args.method} features for {row['sample_name']}: {vector.shape}")
        vectors.append(vector)
        counts.append(count)
    fields = {"subchunk_counts" if args.method == "dnabert2" else "chunk_counts": np.asarray(counts, dtype=np.int32)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as handle:
        np.savez_compressed(handle, sample_names=np.array([row["sample_name"] for row in rows]),
                            x_embedding=np.stack(vectors), **fields)
    print(f"Extracted {len(vectors)} {args.method} representations.")


if __name__ == "__main__":
    main()
