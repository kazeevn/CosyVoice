#!/bin/bash
# Downloads Fun-CosyVoice3-0.5B-2512 and makes the app's model assets. Python 3.12 environment: convert/requirements.txt.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
HF=work/hf OUT=${OUT:-work/models} A=${ASSETS:-app/src/main/assets/cosyvoice}
mkdir -p $OUT $A
[ -f $HF/flow.pt ] || $PY -c "from huggingface_hub import snapshot_download as d; d('FunAudioLLM/Fun-CosyVoice3-0.5B-2512', local_dir='$HF', allow_patterns=['*.pt', '*.onnx', 'CosyVoice-BlankEN/*'])"
./setup.sh
$PY convert/export_llm.py $HF/llm.rl.pt $OUT
$PY convert/export_flow.py $HF $OUT
$PY convert/aot.py "$OUT/tpu" "$OUT/dit_full.tflite"
$PY convert/export_hift.py $HF $OUT
$PY convert/export_tokenizer.py $HF $OUT app/src/test/resources
$PY convert/export_clone.py $HF $OUT
cp --remove-destination $OUT/{llm_prefill_gpu.tflite,llm_decode_cpu.tflite,speech_emb.bin,text_emb.bin,flow.bin,f0.tflite,hift_mixed.tflite,hift.bin,tokenizer.bin,speech_tokenizer.onnx,campplus.onnx} "$OUT/tpu/dit_full.tflite" "$A/"
# Avoid packaging the obsolete flow and vocoder graphs when updating an existing checkout.
rm -f "$A"/dit_{a,b}.tflite "$A"/hift.tflite
