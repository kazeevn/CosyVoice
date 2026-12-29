"""Export the CosyVoice3 speech-token LLM for hybrid LiteRT execution:
  - text_emb.bin: int8 text embedding table with per-row fp32 scales
  - speech_emb.bin: fp32 speech embedding table (6761 x 896)
  - llm_prefill_gpu.tflite: stateless GPU OpenCL FP16 prefill (prefill_192, prefill_256;
    4D GQA without 5D reshapes, odml.rms_norm FP32 composites, layer-23 attn/MLP omitted)
  - llm_decode_cpu.tflite: single-signature decode-only pure CPU XNNPACK model (cache_length=1024,
    w4b32 body + w8 lm_head)

Usage: export_llm.py HF_DIR/llm.rl.pt OUT_DIR
"""
import gc
import json
import os
import shutil
import sys
import tempfile

import litert_torch
import numpy as np
import torch
import torch.nn as nn
from litert_quantizer import quantizer as qlib, recipe
from litert_torch.generative.export_hf import export as export_hf
from litert_torch.generative.layers.normalization import rms_norm_with_hlfb
from transformers import Qwen2Config, Qwen2ForCausalLM


class StatelessPrefill(nn.Module):
    """Stateless Qwen2 prefill outputting K [1,2,T,64] and V [1,2,64,T] for every layer."""

    def __init__(self, qwen_model: Qwen2ForCausalLM):
        super().__init__()
        self.model = qwen_model.model
        self.num_layers = qwen_model.config.num_hidden_layers
        self.num_heads = qwen_model.config.num_attention_heads
        self.num_kv_heads = qwen_model.config.num_key_value_heads
        self.head_dim = qwen_model.config.hidden_size // self.num_heads
        self.gqa = self.num_heads // self.num_kv_heads
        self.scale = self.head_dim ** -0.5
        self.register_buffer('ones', torch.ones(qwen_model.config.hidden_size, dtype=torch.float32))

    def _rms_norm(self, x, ln):
        # Fused FP32 RMSNorm composite: Qwen2 residual activations exceed 1000 in deeper layers,
        # so unfused x.pow(2) overflows FP16 (max 65504) on Mali OpenCL.
        return rms_norm_with_hlfb(x, ln.weight, float(ln.variance_epsilon), self.ones)

    def _rotate_half(self, x):
        half = self.head_dim // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    def forward(self, embeddings, cos, sin, mask):
        x = embeddings
        t = x.shape[1]
        outs = {}
        for i, layer in enumerate(self.model.layers):
            residual = x
            x = self._rms_norm(x, layer.input_layernorm)
            attn = layer.self_attn
            q = attn.q_proj(x).view(1, t, self.num_heads, self.head_dim).transpose(1, 2)
            k = attn.k_proj(x).view(1, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = attn.v_proj(x).view(1, t, self.num_kv_heads, self.head_dim).transpose(1, 2)

            q = q * cos + self._rotate_half(q) * sin
            k = k * cos + self._rotate_half(k) * sin

            outs[f'k_{i}'] = k
            outs[f'v_{i}'] = v.transpose(-2, -1)
            if i == self.num_layers - 1:
                break

            # Pure 4D grouped attention (batch=1) avoids 5D reshapes unsupported by LiteRT GPU.
            q_g = q.reshape(1, self.num_kv_heads, self.gqa * t, self.head_dim)
            scores = torch.matmul(q_g, k.transpose(-2, -1)) * self.scale
            scores = scores.reshape(1, self.num_heads, t, t) + mask
            probs = torch.softmax(scores, dim=-1)
            attn_out = torch.matmul(probs.reshape(1, self.num_kv_heads, self.gqa * t, t), v)
            attn_out = attn_out.reshape(1, self.num_heads, t, self.head_dim).transpose(1, 2).reshape(1, t, -1)
            x = residual + attn.o_proj(attn_out)

            residual = x
            x = self._rms_norm(x, layer.post_attention_layernorm)
            mlp = layer.mlp
            x = residual + mlp.down_proj(torch.nn.functional.silu(mlp.gate_proj(x)) * mlp.up_proj(x))
        return outs


def build_hf_checkpoint(src: str, out: str, hf_dir: str):
    cfg_raw = json.load(open(os.path.join(os.path.dirname(src), 'CosyVoice-BlankEN/config.json')))
    sd = torch.load(src, map_location='cpu', mmap=True, weights_only=True)

    # 1. Text embedding table (int8 + per-row scale)
    e = sd['llm.model.model.embed_tokens.weight']
    with open(f'{out}/text_emb.bin', 'wb') as f:
        f.write(np.array(e.shape, np.int32).tobytes())
        scale = e.float().abs().amax(1).numpy() / 127
        f.write(scale.astype(np.float32).tobytes())
        for i in range(0, len(e), 8192):
            a = e[i:i + 8192].float().numpy() / np.maximum(scale[i:i + 8192, None], 1e-12)
            f.write(np.round(a).astype(np.int8).tobytes())
    print('text_emb.bin', tuple(e.shape))

    # 2. Speech embedding table (fp32)
    se = sd['speech_embedding.weight'].float().contiguous()
    se.numpy().tofile(f'{out}/speech_emb.bin')
    print('speech_emb.bin', tuple(se.shape))

    # 3. Speech-vocab Qwen2 checkpoint for LiteRT export
    cfg = Qwen2Config(
        vocab_size=se.shape[0],
        hidden_size=cfg_raw['hidden_size'],
        intermediate_size=cfg_raw['intermediate_size'],
        num_hidden_layers=cfg_raw['num_hidden_layers'],
        num_attention_heads=cfg_raw['num_attention_heads'],
        num_key_value_heads=cfg_raw['num_key_value_heads'],
        rms_norm_eps=cfg_raw['rms_norm_eps'],
        rope_theta=cfg_raw['rope_theta'],
        max_position_embeddings=cfg_raw.get('max_position_embeddings', 32768),
        tie_word_embeddings=False,
        dtype='float32',
    )
    model = Qwen2ForCausalLM(cfg).eval()
    mapped = {
        'model.embed_tokens.weight': se,
        'lm_head.weight': sd['llm_decoder.weight'].float(),
        'model.norm.weight': sd['llm.model.model.norm.weight'].float(),
    }
    for k, v in sd.items():
        if k.startswith('llm.model.model.layers.'):
            mapped['model.' + k[len('llm.model.model.'):]] = v.float()
    model.load_state_dict(mapped, strict=True)
    model.save_pretrained(hf_dir, safe_serialization=True)
    return model


def export_prefill(model: Qwen2ForCausalLM, out: str, tmp: str):
    pf = StatelessPrefill(model).eval()
    conv = litert_torch.signature(
        'prefill_192',
        pf,
        sample_kwargs={
            'embeddings': torch.zeros(1, 192, model.config.hidden_size),
            'cos': torch.ones(1, 1, 192, 64),
            'sin': torch.zeros(1, 1, 192, 64),
            'mask': torch.zeros(1, 1, 192, 192),
        },
    ).signature(
        'prefill_256',
        pf,
        sample_kwargs={
            'embeddings': torch.zeros(1, 256, model.config.hidden_size),
            'cos': torch.ones(1, 1, 256, 64),
            'sin': torch.zeros(1, 1, 256, 64),
            'mask': torch.zeros(1, 1, 256, 256),
        },
    )
    raw = os.path.join(tmp, 'prefill_f32.tflite')
    conv.convert().export(raw)
    qt = qlib.Quantizer(raw)
    qt.load_quantization_recipe(recipe.dynamic_wi4b32_afp32())
    dst = f'{out}/llm_prefill_gpu.tflite'
    qt.quantize().export_model(dst, overwrite=True)
    os.remove(raw)
    print('llm_prefill_gpu.tflite', f'{os.path.getsize(dst) / 1e6:.1f} MB')


def export_decode(hf_dir: str, out: str, tmp: str):
    dec_dir = os.path.join(tmp, 'decode')
    export_hf.export(
        model=hf_dir,
        output_dir=dec_dir,
        target='cpu_gpu',
        externalize_embedder=True,
        externalize_weights=False,
        bundle_litert_lm=False,
        prefill_lengths=[],
        cache_length=1024,
        enable_gpu_dynamic_cache=False,
        apply_gpu_composites=False,
        use_bool_mask=False,
        quantization_recipe='none',
        keep_temporary_files=True,
    )
    raw = os.path.join(dec_dir, 'model.tflite')
    r_mix = recipe.dynamic_wi4b32_afp32() + recipe.dynamic_wi8c_afp32(
        regex=r'.*lm_head.*', operation_name=recipe.TFLOperationName.FULLY_CONNECTED
    )
    qt = qlib.Quantizer(raw)
    qt.load_quantization_recipe(r_mix)
    dst = f'{out}/llm_decode_cpu.tflite'
    qt.quantize().export_model(dst, overwrite=True)
    print('llm_decode_cpu.tflite', f'{os.path.getsize(dst) / 1e6:.1f} MB')


def main():
    src, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix='cv3_llm_')
    try:
        hf_dir = os.path.join(tmp, 'hf')
        model = build_hf_checkpoint(src, out, hf_dir)
        export_prefill(model, out, tmp)
        del model
        gc.collect()
        export_decode(hf_dir, out, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
