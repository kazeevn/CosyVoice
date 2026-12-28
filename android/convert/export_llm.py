"""The speech-token LLM -> GGUF for llama.cpp, plus the text embedding table.

Only speech tokens are ever sampled, so the GGUF's vocabulary is the 6761 speech tokens
(input table: speech_embedding, output: llm_decoder). Text only occurs in the prompt, whose
embeddings the app looks up itself in text_emb.bin (int8 rows with a scale per row) and passes
to llama.cpp as vectors.

Usage: export_llm.py HF_DIR/llm.rl.pt OUT_DIR [q8_0 q4_0 f16 ...]
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../third_party/llama.cpp/gguf-py'))
import gguf  # noqa: E402

src, out = sys.argv[1:3]
types = sys.argv[3:] or ['q8_0']
cfg = json.load(open(os.path.join(os.path.dirname(src), 'CosyVoice-BlankEN/config.json')))
sd = torch.load(src, map_location='cpu', mmap=True, weights_only=True)
os.makedirs(out, exist_ok=True)
NAMES = {'input_layernorm.weight': 'attn_norm.weight', 'post_attention_layernorm.weight': 'ffn_norm.weight',
         'mlp.gate_proj.weight': 'ffn_gate.weight', 'mlp.up_proj.weight': 'ffn_up.weight',
         'mlp.down_proj.weight': 'ffn_down.weight', 'self_attn.o_proj.weight': 'attn_output.weight',
         **{f'self_attn.{a}_proj.{b}': f'attn_{a}.{b}' for a in 'qkv' for b in ('weight', 'bias')}}
T = gguf.GGMLQuantizationType
f32 = lambda n: sd[n].float().numpy()  # noqa: E731


def write(kind):
    # the few input/output rows matter most and cost little
    body = T[kind.upper()]
    edge = body if kind == 'f16' else T.Q8_0
    w = gguf.GGUFWriter(f'{out}/llm-{kind}.gguf', 'qwen2')
    n = cfg['num_hidden_layers']
    w.add_block_count(n)
    w.add_context_length(4096)
    w.add_embedding_length(cfg['hidden_size'])
    w.add_feed_forward_length(cfg['intermediate_size'])
    w.add_head_count(cfg['num_attention_heads'])
    w.add_head_count_kv(cfg['num_key_value_heads'])
    w.add_layer_norm_rms_eps(cfg['rms_norm_eps'])
    w.add_rope_freq_base(cfg['rope_theta'])
    w.add_vocab_size(sd['speech_embedding.weight'].shape[0])
    w.add_tokenizer_model('no_vocab')
    w.add_file_type(gguf.LlamaFileType[{'f16': 'MOSTLY_F16'}.get(kind, 'MOSTLY_' + kind.upper())])

    def add(name, a, t):
        if t == T.F32:
            w.add_tensor(name, a.astype(np.float32))
        elif t == T.F16:
            w.add_tensor(name, a.astype(np.float16))
        else:
            w.add_tensor(name, gguf.quants.quantize(a, t), raw_dtype=t)
    add('token_embd.weight', f32('speech_embedding.weight'), edge)
    add('output.weight', f32('llm_decoder.weight'), edge)
    add('output_norm.weight', f32('llm.model.model.norm.weight'), T.F32)
    for i in range(n):
        for a, b in NAMES.items():
            v = f32(f'llm.model.model.layers.{i}.{a}')
            add(f'blk.{i}.{b}', v, T.F32 if v.ndim == 1 else body)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(kind, os.path.getsize(f'{out}/llm-{kind}.gguf') / 1e6, 'MB')


e = sd['llm.model.model.embed_tokens.weight']
with open(f'{out}/text_emb.bin', 'wb') as f:
    f.write(np.array(e.shape, np.int32).tobytes())
    scale = e.float().abs().amax(1).numpy() / 127
    f.write(scale.astype(np.float32).tobytes())
    for i in range(0, len(e), 8192):
        a = e[i:i + 8192].float().numpy() / np.maximum(scale[i:i + 8192, None], 1e-12)
        f.write(np.round(a).astype(np.int8).tobytes())
print('text_emb', tuple(e.shape))
for k in types:
    write(k)
