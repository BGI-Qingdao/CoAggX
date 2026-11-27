# CoAggX

简体中文 | [English](README.en.md)

CoAggX 用于菌株共聚率回归和候选蛋白排序。流程从基因组 FASTA 提取菌株级 Evo 表征，通过物种分组交叉验证评估岭回归，再对背景菌株做预测。候选步骤结合两组共聚率、PFAM 结构域和 PSORTb 定位进行排序。

## 安装与快速验证

在仓库根目录执行。回归、预测、排名和已有表征的基准评估可在 CPU 上运行。

```bash
conda env create -f environment.yml
conda activate coaggx
python examples/demo.py
```

示例现场生成 20 条模拟训练记录和 4 条模拟预测记录，调用正式训练和预测入口，结束后清理临时文件。

从 FASTA 提取神经网络表征时，另准备 CUDA 版 PyTorch、模型依赖和本地权重。Evo 入口需要 [Evo 源码及其依赖](https://github.com/evo-design/evo) 和 [Evo-1-8k-base safetensors 权重](https://huggingface.co/togethercomputer/evo-1-8k-base)，支持单文件及有索引的分片权重。Evo 源码目录内应有 `evo/configs/evo-1-8k-base_inference.yml`。DNABERT-2 和 ProkBERT 的依赖见基准对比一节。用自己产生或来源可信的本地模型文件。

## 输入

准备两个 UTF-8 TSV 清单，每个 assembly 一行。下述文件都由使用者提供。清单里的相对文件路径以清单所在目录为基准。

| 字段 | 用途 |
|---|---|
| `sample_name`、`species`、`assembly_accession` | 样本 ID、物种分组和组装 ID。样本 ID 和组装 ID 在各自清单中唯一。 |
| `genome_fna` | 未压缩的基因组 FASTA。用于提取表征。 |
| `coaggregation_rate` | 实测共聚率，单位为百分数，范围 0–100。预测清单可留空。 |
| `protein_faa`、`pfam_result`、`psortb_result` | 候选排名需要的蛋白 FASTA、HMMER `hmmsearch --domtblout` 格式的 PFAM 命中，以及含 `SeqID` 和 `Final Prediction` 的 PSORTb 结果。三份文件用同一套蛋白 ID。 |
| `assembly_primary_record` | 可选。背景清单含同一组装的多条来源记录时，以 `1` 标出用于分析的记录，并在准备清单时加 `--primary-only`。 |
| `label_class`、`record_id`、`row_index`、`cluster_id` | 可选的标签和来源信息。 |

正式分析使用经过组装核对的实测和背景清单。从归档复算时，也可以直接传入与清单对应的已保存表征。NPZ 至少包括 `sample_names`、二维矩阵 `x_embedding` 和 `chunk_counts`，训练与基准评估还需要 `y`。

## 正式流程

下面以本地 `data/measured.tsv`、`data/background.tsv` 和 GPU 为例。`EVO_SOURCE` 和 `EVO_WEIGHTS` 填实际路径。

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

- **表征。** 按 contig 切非重叠的 8,192 bp 片段，去掉含 `N` 的片段和不足 512 bp 的尾段。Evo 最后一层归一化隐藏状态先按有效 token 做均值和最大值池化，再跨片段分别取均值和最大值，拼成 8,192 维菌株向量。默认以 float16 保存片段表征的数值精度，再以 float32 聚合，可用 `--chunk-dtype float32` 改变片段精度。
- **回归。** `StandardScaler + RidgeCV` 在每个训练折内拟合。五折按物种分组，`oof.tsv` 每行给出一个菌株的折外预测。全部实测样本用于拟合随后预测新菌株的模型。预测表同时保留原始预测和截断到 0–100 的展示值。
- **排名。** 联合清单剔除与实测样本共用 assembly 的背景预测。实测与预测两侧各自定义高组（≥50%）和低组（≤20%），使用结构域归一化丰度、右尾 Fisher 检验和 BH 校正。背景侧采用截断后的预测值。每个候选最多累计三个得分最高的支持结构域，并结合定位、共聚率、多结构域、完全相同蛋白序列的组装复现和实测来源计算固定总分。输出 `domain_evidence.tsv` 和 `candidate_ranking.tsv`。排名用于候选优先级判断，蛋白功能需要后续验证。

新增菌株可单独经过表征和预测，使用已有回归模型。完整计算需要本地数据、权重和注释，仓库提供的是代码和运行接口。

## 模型基准对比

在相同五折上比较 One-hot、4/5-mer、DNABERT-2、ProkBERT 和 Evo。保留正式 Evo + Ridge 折外预测作为参考，每种表征均与 Ridge、随机森林和 SVR 对比。输出每折 R² 和 Pearson r。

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

神经表征使用已下载的 [DNABERT-2-117M](https://huggingface.co/zhihan1996/DNABERT-2-117M) 和 [ProkBERT-mini-long](https://huggingface.co/neuralbioinfo/prokbert-mini-long)。ProkBERT 还需要包含 `models.py` 和 `tokenizer.py` 的 [上游自定义源码](https://huggingface.co/neuralbioinfo/nbrg-transformers)。安装 CUDA 版 PyTorch 后，基准 GPU 入口还需要以下依赖。Transformers 4.57.6 保留 ProkBERT 的相对位置注意力。Evo 入口直接使用 Evo 和 StripedHyena。

```bash
python -m pip install "transformers==4.57.6" "einops>=0.8,<0.9" safetensors
```
