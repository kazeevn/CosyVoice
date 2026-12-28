"""Models for voice cloning: the speech tokenizer (int8 weights) and the speaker encoder, for ONNX Runtime.

    export_clone.py HF_DIR OUT_DIR"""
import os, shutil, sys

from onnxruntime.quantization import QuantType, quantize_dynamic


def main():
    hf, out = sys.argv[1:]
    quantize_dynamic(f'{hf}/speech_tokenizer_v3.onnx', f'{out}/speech_tokenizer.onnx', op_types_to_quantize=['MatMul'],
                     per_channel=True, weight_type=QuantType.QInt8, extra_options={'MatMulConstBOnly': True, 'DefaultTensorType': 1})
    shutil.copy(f'{hf}/campplus.onnx', f'{out}/campplus.onnx')
    print(*(f'{f} {os.path.getsize(f"{out}/{f}") / 1e6:.0f} MB' for f in ('speech_tokenizer.onnx', 'campplus.onnx')))


if __name__ == '__main__':
    main()
