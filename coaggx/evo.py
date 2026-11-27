"""Load local Evo checkpoints and pool the final hidden representation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml


def ensure_evo_source(evo_source: Path) -> None:
    """输入: Evo 源码目录; 输出: sys.path 更新; 作用: 优先使用本机修过的 Evo 代码。"""
    source = str(evo_source.resolve())
    if source not in sys.path:
        sys.path.insert(0, source)


def load_local_evo_model(
    model_dir: Path,
    evo_source: Path,
    config_name: str = "evo-1-8k-base_inference.yml",
    device: str = "cuda:0",
):
    """输入: 权重目录和设备; 输出: (model, tokenizer); 作用: 从本地 safetensors 加载 Evo。"""
    ensure_evo_source(evo_source)
    from evo.tokenizer import CharLevelTokenizer
    from safetensors.torch import load_file
    from stripedhyena.model import StripedHyena
    from stripedhyena.utils import dotdict

    config_path = evo_source / "evo" / "configs" / config_name
    with config_path.open(encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    global_config = dotdict(config, Loader=yaml.FullLoader)

    index_path = model_dir / "model.safetensors.index.json"
    single_path = model_dir / "model.safetensors"
    raw_state_dict = {}
    if index_path.exists():
        with index_path.open(encoding="utf-8") as fh:
            index = json.load(fh)
        for shard_name in sorted(set(index["weight_map"].values())):
            raw_state_dict.update(load_file(str(model_dir / shard_name)))
    elif single_path.exists():
        raw_state_dict = load_file(str(single_path))
    else:
        raise FileNotFoundError(f"未找到 Evo safetensors 权重: {model_dir}")

    state_dict = {}
    for key, value in raw_state_dict.items():
        clean_key = key[len("backbone."):] if key.startswith("backbone.") else key
        state_dict[clean_key] = value
    del raw_state_dict
    if "unembed.weight" not in state_dict and "embedding_layer.weight" in state_dict:
        state_dict["unembed.weight"] = state_dict["embedding_layer.weight"]

    model = StripedHyena(global_config)
    model.load_state_dict(state_dict, strict=True)
    model.to_bfloat16_except_poles_residues()
    model = model.to(device)
    model.eval()
    return model, CharLevelTokenizer(512)


def encode_batch(tokenizer, sequences: list[str], device: str):
    """输入: DNA 序列 batch; 输出: input_ids、padding_mask、长度数组; 作用: 为可变长 chunk 生成 padded batch。"""
    lengths = [len(seq) for seq in sequences]
    max_len = max(lengths)
    pad_id = getattr(tokenizer, "pad_id", 1)
    ids = torch.full((len(sequences), max_len), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((len(sequences), max_len), dtype=torch.float32, device=device)
    for i, seq in enumerate(sequences):
        toks = torch.tensor(tokenizer.tokenize(seq), dtype=torch.long, device=device)
        ids[i, :toks.numel()] = toks
        mask[i, :toks.numel()] = 1.0
    return ids, mask, np.array(lengths, dtype=np.int32)


@torch.inference_mode()
def hidden_mean_max(model, tokenizer, sequences: list[str], device: str) -> tuple[np.ndarray, np.ndarray]:
    """输入: Evo 模型和 DNA 序列 batch; 输出: mean/max embedding; 作用: 提取 unembed 前隐藏层表征。"""
    input_ids, padding_mask, _ = encode_batch(tokenizer, sequences, device)
    x = model.embedding_layer.embed(input_ids)
    model_padding_mask = padding_mask.to(dtype=x.dtype)
    x, _ = model.stateless_forward(x, padding_mask=model_padding_mask)
    x = model.norm(x).float()
    mask = padding_mask.to(dtype=x.dtype)
    summed = (x * mask[..., None]).sum(dim=1)
    mean = summed / torch.clamp(mask.sum(dim=1, keepdim=True), min=1.0)
    masked_x = x.masked_fill(mask[..., None] == 0, -torch.inf)
    maxv = masked_x.max(dim=1).values
    maxv = torch.nan_to_num(maxv, nan=0.0, posinf=0.0, neginf=0.0)
    return mean.cpu().numpy(), maxv.cpu().numpy()
