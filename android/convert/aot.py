"""Compiles LiteRT graphs for the Tensor G3's TPU. Usage: aot.py OUT_DIR MODEL.tflite [...] [--trunc half]"""
import argparse, os, shutil, sys, tempfile, time

ap = argparse.ArgumentParser()
ap.add_argument('out')
ap.add_argument('models', nargs='+')
ap.add_argument('--trunc', default='half')
a = ap.parse_args()
from ai_edge_litert.aot import aot_compile  # noqa: E402
from ai_edge_litert.aot.vendors.google_tensor import target  # noqa: E402

os.makedirs(a.out, exist_ok=True)
bad = 0
for src in a.models:
    t0 = time.time()
    name = os.path.basename(src).removesuffix('.tflite')
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(src))) as tmp:
        try:
            r = aot_compile.aot_compile(shutil.copy(src, tmp), target=[target.Target(target.SocModel.TENSOR_G3)],
                                        keep_going=False, google_tensor_truncation_type=a.trunc)
            r.export(tmp + '/out', model_name='m')
            dst = f'{a.out}/{name}.tflite'
            shutil.move(tmp + '/out/m_Google_Tensor_G3.tflite', dst)
            rep = r.compilation_report()
            full = 'fully compiled' in rep and 'partially' not in rep.lower()
            print(f'{name}: {"ok" if full else "PARTIAL " + rep} {os.path.getsize(dst) / 1e6:.1f} MB {time.time() - t0:.0f} s', flush=True)
            bad += not full
        except Exception as e:  # keep compiling the others
            bad += 1
            print(f'{name}: FAILED {str(e)[-600:]} {time.time() - t0:.0f} s', flush=True)
sys.exit(bool(bad))
