"""Compile LiteRT graphs for the Tensor G3 TPU. Usage: aot.py OUT_DIR MODEL.tflite [...] [--trunc half]"""
import argparse
import mmap
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import ai_edge_litert
from ai_edge_litert import schema_py_generated as schema
import ai_edge_litert_sdk_google_tensor as tensor


def check_dispatch(path):
    with path.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        model = schema.Model.GetRootAsModel(data, 0)
        if model.SubgraphsLength() != 1 or model.Subgraphs(0).OperatorsLength() != 1:
            raise ValueError('expected a single fully compiled TPU partition')
        op = model.Subgraphs(0).Operators(0)
        if model.OperatorCodes(op.OpcodeIndex()).CustomCode() != b'DISPATCH_OP':
            raise ValueError('missing LiteRT TPU dispatch')


def compile_model(src, out, trunc):
    # Use the same plugin as aot_compile directly. Its Python wrapper keeps an
    # extra model copy in memory while the 22-block compiler worker is running.
    litert = Path(ai_edge_litert.__file__).parent
    plugin = Path(tensor.__file__).parent / 'vendors/google_tensor/compiler'
    libs = os.pathsep.join([str(tensor.path_to_sdk_libs()), str(litert)])
    with tempfile.TemporaryDirectory(dir=out.resolve()) as tmp:
        dst = Path(tmp) / src.name
        env = dict(os.environ, TMPDIR=tmp, LD_LIBRARY_PATH=libs,
                   MALLOC_ARENA_MAX='2', MALLOC_TRIM_THRESHOLD_='131072')
        subprocess.run([litert / 'tools/apply_plugin_main', '--cmd=apply', f'--model={src.resolve()}',
                        f'--o={dst}', '--soc_manufacturer=Google', '--soc_model=Tensor_G3', '--err=--',
                        f'--libs={plugin}', f'--google_tensor_truncation_type={trunc}'], env=env, check=True)
        check_dispatch(dst)
        dst.replace(out / src.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('models', nargs='+', type=Path)
    ap.add_argument('--trunc', default='half')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    failed = False
    for src in args.models:
        start = time.monotonic()
        try:
            compile_model(src, args.out, args.trunc)
            size = (args.out / src.name).stat().st_size
            print(f'{src.stem}: ok {size / 1e6:.1f} MB {time.monotonic() - start:.0f} s', flush=True)
        except (OSError, subprocess.CalledProcessError, ValueError) as e:
            failed = True
            print(f'{src.stem}: FAILED {e}', file=sys.stderr)
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
