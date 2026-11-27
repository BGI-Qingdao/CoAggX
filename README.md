# CoAggX

[简体中文](README.zh-CN.md) | English

CoAggX predicts strain-level coaggregation rates and ranks candidate proteins. It extracts strain representations from genome FASTA files with Evo, evaluates ridge regression with species-grouped cross-validation, and predicts rates for background strains. Candidate ranking combines measured and predicted coaggregation rates with Pfam domains and PSORTb localization.

## Installation and quick start

Run these commands from the repository root. Training, prediction, ranking, and benchmarking with precomputed representations can run on a CPU.

```bash
conda env create -f environment.yml
conda activate coaggx
python examples/demo.py
```

The demo generates 20 synthetic training samples and four synthetic prediction samples, runs the standard training and prediction commands, and removes its temporary files afterward.

To extract neural representations from FASTA files, prepare CUDA-enabled PyTorch, the model dependencies, and local weights. The Evo command requires the [Evo source code and dependencies](https://github.com/evo-design/evo) and [Evo-1-8k-base safetensors weights](https://huggingface.co/togethercomputer/evo-1-8k-base). It supports both a single weights file and indexed shards. The Evo source directory should contain `evo/configs/evo-1-8k-base_inference.yml`. See [Model benchmarking](#model-benchmarking) for the DNABERT-2 and ProkBERT requirements. Use model files you generated or obtained from a trusted source.

## Inputs

Prepare two UTF-8 TSV manifests, one for measured samples and one for background samples, with one row per assembly. Supply the input files locally. Relative file paths are resolved from the directory containing each manifest.

| Field | Purpose |
|---|---|
| `sample_name`, `species`, `assembly_accession` | Sample identifier, species group, and genome assembly identifier. Sample and assembly identifiers must be unique within each manifest. |
| `genome_fna` | Uncompressed genome FASTA for representation extraction. |
| `coaggregation_rate` | Measured coaggregation rate as a percentage from 0 to 100. Leave it blank in prediction manifests. |
| `protein_faa`, `pfam_result`, `psortb_result` | Protein FASTA, Pfam hits in HMMER `hmmsearch --domtblout` format, and PSORTb output with `SeqID` and `Final Prediction` fields. Use matching protein identifiers across all three files. |
| `assembly_primary_record` | Optional. If the background manifest includes multiple records for an assembly, mark the selected record as `1` and pass `--primary-only` when preparing the manifest. |
| `label_class`, `record_id`, `row_index`, `cluster_id` | Optional labels and source metadata. |

Use measured and background manifests whose genome assembly assignments have been verified. To rerun an analysis from archived inputs, you can provide saved representations that match the manifests. NPZ files must contain `sample_names`, the two-dimensional matrix `x_embedding`, and `chunk_counts`. Training and benchmarking also require `y`.

## Main workflow

This example uses a GPU and local manifests at `data/measured.tsv` and `data/background.tsv`. Set `EVO_SOURCE` and `EVO_WEIGHTS` to your local paths.

```bash
EVO_SOURCE=/path/to/evo
EVO_WEIGHTS=/path/to/evo-1-8k-base

python -m coaggx.manifest prepare --input data/measured.tsv --output outputs/measured.tsv
python -m coaggx.manifest prepare --input data/background.tsv --primary-only --output outputs/background.tsv

for cohort in measured background; do
  python -m coaggx.embed --manifest "outputs/$cohort.tsv" \
    --evo-source "$EVO_SOURCE" --model-dir "$EVO_WEIGHTS" \
    --output "outputs/$cohort.npz" --quality "outputs/${cohort}_quality.tsv"
done

python -m coaggx.train --manifest outputs/measured.tsv --embedding-npz outputs/measured.npz \
  --folds 5 --predictions outputs/oof.tsv --metrics outputs/cv_metrics.tsv \
  --model-out outputs/ridge.pkl

python -m coaggx.predict --manifest outputs/background.tsv --embedding outputs/background.npz \
  --model outputs/ridge.pkl --predictions outputs/predictions.tsv --summary outputs/prediction_summary.tsv

python -m coaggx.manifest combine --measured outputs/measured.tsv --background outputs/background.tsv \
  --predictions outputs/predictions.tsv --output outputs/combined.tsv

python -m coaggx.rank --manifest outputs/combined.tsv --out-dir outputs/ranking
```

- **Representations.** Divide each contig into nonoverlapping 8,192 bp chunks. Discard chunks containing `N` and terminal chunks shorter than 512 bp. Take the mean and maximum of Evo's final normalized hidden states across valid tokens, then take the mean of the chunk means and the maximum of the chunk maxima. Concatenate the results into an 8,192-dimensional strain vector. Chunk representations use float16 precision by default and are aggregated in float32. Use `--chunk-dtype float32` to change the chunk precision.
- **Regression.** Fit `StandardScaler + RidgeCV` within each training fold. The five folds are grouped by species. `oof.tsv` contains one out-of-fold prediction per strain. The model used to predict new strains is fitted on all measured samples. The prediction table includes both raw estimates and display values clipped to 0–100.
- **Ranking.** Exclude background predictions that share an assembly with a measured sample. Define high (≥50%) and low (≤20%) groups separately for measured and predicted rates, using clipped rates for background samples. Evaluate normalized domain abundance with a one-sided Fisher's exact test and Benjamini–Hochberg correction. The fixed ranking score uses up to three of the highest-scoring supported domains per candidate, along with localization, coaggregation rate, the presence of multiple domains, recurrence of identical protein sequences across assemblies, and whether the candidate comes from a measured strain. The command writes `domain_evidence.tsv` and `candidate_ranking.tsv`. The ranking prioritizes candidates for follow-up. Protein function requires further validation.

To analyze additional strains, run representation extraction and prediction for those strains using the saved regression model. The full workflow requires local data, weights, and annotations.

## Model benchmarking

Compare one-hot, 4/5-mer, DNABERT-2, ProkBERT, and Evo representations on the same five folds. The benchmark uses the main workflow's Evo + Ridge out-of-fold predictions as the reference and evaluates each representation with ridge regression, random forest, and SVR. It reports R² and Pearson's r for each fold.

```bash
for method in onehot kmer; do
  python -m benchmark.extract_features --manifest outputs/measured.tsv \
    --method "$method" --output "outputs/$method.npz"
done

python -m benchmark.extract_features --manifest outputs/measured.tsv --method dnabert2 \
  --model-dir /path/to/dnabert-2-117m --output outputs/dnabert2.npz
python -m benchmark.extract_features --manifest outputs/measured.tsv --method prokbert \
  --model-dir /path/to/prokbert-mini-long --prokbert-source /path/to/prokbert-source \
  --output outputs/prokbert.npz

python -m benchmark.evaluate --evo outputs/measured.npz --folds outputs/oof.tsv \
  --onehot outputs/onehot.npz --kmer outputs/kmer.npz --dnabert2 outputs/dnabert2.npz \
  --prokbert outputs/prokbert.npz --output outputs/benchmark_fold_metrics.csv
```

Neural feature extraction uses local copies of [DNABERT-2-117M](https://huggingface.co/zhihan1996/DNABERT-2-117M) and [ProkBERT-mini-long](https://huggingface.co/neuralbioinfo/prokbert-mini-long). ProkBERT also needs the [upstream custom source code](https://huggingface.co/neuralbioinfo/nbrg-transformers) containing `models.py` and `tokenizer.py`. After installing CUDA-enabled PyTorch, install the dependencies below for GPU-based benchmarking. Transformers 4.57.6 preserves ProkBERT's relative position attention. The Evo command uses Evo and StripedHyena directly.

```bash
python -m pip install "transformers==4.57.6" "einops>=0.8,<0.9" safetensors
```
