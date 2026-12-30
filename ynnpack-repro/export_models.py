#!/usr/bin/env python3
"""Export synthetic-weight models that reproduce YNNPACK vs XNNPACK performance on LiteRT 2.5.0.

No external HuggingFace checkpoints are needed: Qwen2-0.5B models are initialized with
deterministic seeded random weights matching the CosyVoice3 Qwen2-0.5B topology
(24 layers, hidden=896, intermediate=4864, 14 Q heads, 2 KV heads, head_dim=64).

Usage:
  python export_models.py [--out work/models] [--mode all|fc|llm]
"""
import argparse
import gc
import os
import shutil
import tempfile

import litert_torch
import torch
import torch.nn as nn
from litert_quantizer import quantizer as qlib, recipe
from litert_torch.generative.export_hf import export as export_hf
from transformers import Qwen2Config, Qwen2ForCausalLM


class SingleFC(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features, bias=False)
        nn.init.normal_(self.fc.weight, mean=0.0, std=0.02)

    def forward(self, x):
        return self.fc(x)


def quantize_file(src_fp32: str, dst_path: str, quant_recipe):
    qt = qlib.Quantizer(src_fp32)
    qt.load_quantization_recipe(quant_recipe)
    qt.quantize().export_model(dst_path, overwrite=True)
    print(f"  wrote {dst_path} ({os.path.getsize(dst_path) / 1e6:.2f} MB)")


def export_fc_models(out_dir: str, tmp_dir: str):
    print("Exporting single-FC microbenchmark models...")
    specs = [
        # (name, M, K, N, recipe)
        ("fc_w4b32_m1_n4864", 1, 896, 4864, recipe.dynamic_wi4b32_afp32()),
        ("fc_w4b32_m1_n6761", 1, 896, 6761, recipe.dynamic_wi4b32_afp32()),
        ("fc_w4b64_m1_n4864", 1, 896, 4864, recipe.dynamic_wi4b64_afp32()),
        ("fc_w4c_m1_n4864", 1, 896, 4864, recipe.dynamic_wi4c_afp32()),
        ("fc_w4c_m1_n6761", 1, 896, 6761, recipe.dynamic_wi4c_afp32()),
        ("fc_w4c_m128_n4864", 128, 896, 4864, recipe.dynamic_wi4c_afp32()),
        ("fc_w8c_m1_n4864", 1, 896, 4864, recipe.dynamic_wi8c_afp32()),
        ("fc_w8c_m1_n6761", 1, 896, 6761, recipe.dynamic_wi8c_afp32()),
        ("fc_w8c_m128_n4864", 128, 896, 4864, recipe.dynamic_wi8c_afp32()),
        ("fc_wo_w4_m1_n4864", 1, 896, 4864, recipe.weight_only_wi4_afp32()),
    ]
    for name, m, k, n, rec in specs:
        dst = os.path.join(out_dir, f"{name}.tflite")
        if os.path.exists(dst):
            print(f"  exists {dst}, skipping")
            continue
        torch.manual_seed(0)
        mod = SingleFC(k, n).eval()
        raw = os.path.join(tmp_dir, f"{name}_fp32.tflite")
        litert_torch.convert(mod, (torch.randn(1, m, k),)).export(raw)
        quantize_file(raw, dst, rec)
        os.remove(raw)


def save_synthetic_qwen2(hf_dir: str, vocab_size: int):
    torch.manual_seed(42)
    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=896,
        intermediate_size=4864,
        num_hidden_layers=24,
        num_attention_heads=14,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        max_position_embeddings=32768,
        tie_word_embeddings=False,
        dtype="float32",
    )
    model = Qwen2ForCausalLM(cfg).eval()
    model.save_pretrained(hf_dir, safe_serialization=True)
    del model
    gc.collect()


def export_qwen2_fp32(hf_dir: str, exp_dir: str, prefill_lengths: list[int]) -> str:
    export_hf.export(
        model=hf_dir,
        output_dir=exp_dir,
        target="cpu_gpu",
        externalize_embedder=True,
        externalize_weights=False,
        bundle_litert_lm=False,
        prefill_lengths=prefill_lengths,
        cache_length=1024,
        enable_gpu_dynamic_cache=False,
        apply_gpu_composites=False,
        use_bool_mask=False,
        quantization_recipe="none",
        keep_temporary_files=True,
    )
    return os.path.join(exp_dir, "model.tflite")


def export_llm_group(out_dir: str, tmp_dir: str, vocab: int, pf_lens: list[int], target_specs: list[tuple[str, str]]):
    recipes = {
        "w4b32": recipe.dynamic_wi4b32_afp32,
        "w4c": recipe.dynamic_wi4c_afp32,
        "w8c": recipe.dynamic_wi8c_afp32,
    }
    missing = [(n, r) for n, r in target_specs if not os.path.exists(os.path.join(out_dir, n))]
    if not missing:
        for n, _ in target_specs:
            print(f"  exists {os.path.join(out_dir, n)}, skipping")
        return
    tag = f"v{vocab}_pf{'_'.join(map(str, pf_lens)) or 'none'}"
    work = os.path.join(tmp_dir, f"grp_{tag}")
    hf_dir = os.path.join(work, "hf")
    exp_dir = os.path.join(work, "exp")
    os.makedirs(work, exist_ok=True)
    try:
        save_synthetic_qwen2(hf_dir, vocab)
        raw = export_qwen2_fp32(hf_dir, exp_dir, pf_lens)
        shutil.rmtree(hf_dir, ignore_errors=True)
        for name, rkey in missing:
            quantize_file(raw, os.path.join(out_dir, name), recipes[rkey]())
    finally:
        shutil.rmtree(work, ignore_errors=True)


def export_llm_models(out_dir: str, tmp_dir: str):
    import subprocess, sys

    print("Exporting synthetic 24-layer Qwen2-0.5B models (isolated subprocess per group)...")
    groups = [
        (6761, [], [("qwen2_dec_w4b32_v6761.tflite", "w4b32")]),
        (6762, [], [("qwen2_dec_w4c_v6762.tflite", "w4c"), ("qwen2_dec_w8c_v6762.tflite", "w8c")]),
        (6761, [128], [("qwen2_pf128_w4b32_v6761.tflite", "w4b32")]),
        (6762, [128], [("qwen2_pf128_w4c_v6762.tflite", "w4c"), ("qwen2_pf128_w8c_v6762.tflite", "w8c")]),
    ]
    for idx, (vocab, pf_lens, targets) in enumerate(groups):
        if all(os.path.exists(os.path.join(out_dir, n)) for n, _ in targets):
            for n, _ in targets:
                print(f"  exists {os.path.join(out_dir, n)}, skipping")
            continue
        subprocess.run(
            [sys.executable, __file__, "--out", out_dir, "--tmp", tmp_dir, "--mode", "llm", "--llm-group", str(idx)],
            check=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="work/models")
    ap.add_argument("--tmp", default="work/tmp")
    ap.add_argument("--mode", choices=["all", "fc", "llm"], default="all")
    ap.add_argument("--llm-group", type=int, default=-1)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.tmp, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix="ynn_", dir=args.tmp)
    try:
        if args.llm_group >= 0:
            groups = [
                (6761, [], [("qwen2_dec_w4b32_v6761.tflite", "w4b32")]),
                (6762, [], [("qwen2_dec_w4c_v6762.tflite", "w4c"), ("qwen2_dec_w8c_v6762.tflite", "w8c")]),
                (6761, [128], [("qwen2_pf128_w4b32_v6761.tflite", "w4b32")]),
                (6762, [128], [("qwen2_pf128_w4c_v6762.tflite", "w4c"), ("qwen2_pf128_w8c_v6762.tflite", "w8c")]),
            ]
            vocab, pf_lens, targets = groups[args.llm_group]
            export_llm_group(args.out, tmp_dir, vocab, pf_lens, targets)
            return
        if args.mode in ("all", "fc"):
            export_fc_models(args.out, tmp_dir)
        if args.mode in ("all", "llm"):
            export_llm_models(args.out, tmp_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
