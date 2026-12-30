#!/usr/bin/env python3
"""Push models + binary to an Android device over adb and run the YNNPACK vs XNNPACK benchmark suite.

Captures:
  1. Single-FC delegation matrix, error messages, latency (M=1 & M=128, T=1/2/4 on A715 & T=1 on X3),
     and numerical equivalence (max_abs_diff vs XNNPACK).
  2. Full 24-layer Qwen2-0.5B decode-only and prefill_128+decode models (w4b32 v6761, w4c v6762, w8c v6762):
     delegation partition counts, load time, steady-state prefill ms & decode tok/s, peak RSS,
     numerical equivalence, and optional Pixel 5-rail SoC power measurement.

Usage:
  python run_bench.py [--models work/models] [--out results/bench.json] [--suite all|fc|llm|power]
"""
import argparse
import collections
import json
import os
import re
import subprocess
import sys
import time

REMOTE = "/data/local/tmp/ynnpack_repro"


def adb(*args, check=True):
    cmd = ["adb", *args]
    res = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if check and res.returncode != 0:
        raise RuntimeError(f"adb failed ({res.returncode}): {' '.join(cmd)}\n{res.stderr}")
    return res.stdout


def adb_shell(script: str, check=True) -> str:
    return adb("shell", script, check=check)


def device_info() -> dict:
    info = {}
    for k, prop in [
        ("model", "ro.product.model"),
        ("hardware", "ro.hardware"),
        ("android_release", "ro.build.version.release"),
        ("sdk", "ro.build.version.sdk"),
        ("fingerprint", "ro.build.fingerprint"),
    ]:
        info[k] = adb_shell(f"getprop {prop}").strip()
    info["kernel"] = adb_shell("uname -a").strip()
    cpuinfo = adb_shell("cat /proc/cpuinfo")
    parts = re.findall(r"CPU part\s*:\s*(\S+)", cpuinfo)
    feats = re.search(r"Features\s*:\s*(.+)", cpuinfo)
    info["cpu_parts"] = dict(collections.Counter(parts))
    info["cpu_features"] = feats.group(1).strip() if feats else ""
    freqs = {}
    for cpu in [0, 4, 8]:
        v = adb_shell(f"cat /sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq 2>/dev/null || true").strip()
        if v.isdigit():
            freqs[f"cpu{cpu}_max_mhz"] = int(v) // 1000
    info["max_freqs"] = freqs
    return info


def thermal_state():
    out = adb_shell(
        "dumpsys thermalservice 2>/dev/null | grep -E 'mName=VIRTUAL-SKIN,' || true; "
        "cat /sys/devices/system/cpu/cpu4/cpufreq/scaling_max_freq 2>/dev/null || echo 0"
    )
    skin = re.findall(r"mValue=([\d.]+), mType=3, mName=VIRTUAL-SKIN", out)
    freqs = re.findall(r"^(\d+)$", out, re.M)
    skin_v = float(skin[-1]) if skin else -1.0
    a715 = int(freqs[-1]) // 1000 if freqs else -1
    return skin_v, a715


def wait_cool(min_a715_mhz=2300, max_wait=60):
    t0 = time.time()
    while time.time() - t0 < max_wait:
        skin, a715 = thermal_state()
        if a715 <= 0 or a715 >= min_a715_mhz:
            return skin, a715
        time.sleep(4)
    return thermal_state()


def parse_result(raw: str) -> dict:
    m = re.search(r"^RESULT (.+)$", raw, re.M)
    if not m:
        raise RuntimeError(f"No RESULT line found:\n{raw[-1500:]}")
    rec = {}
    for tok in m.group(1).split():
        k, v = tok.split("=", 1)
        try:
            rec[k] = int(v) if re.fullmatch(r"-?\d+", v) else float(v)
        except ValueError:
            rec[k] = v

    # Extract delegation partition lines and unique YNNPACK errors
    delegates = re.findall(
        r"Replacing (\d+) out of (\d+) node\(s\) with delegate \(([^)]+)\) node, yielding (\d+) partitions for subgraph (\d+) \(([^)]*)\)",
        raw,
    )
    rec["delegations"] = [
        {
            "replaced": int(d[0]),
            "total": int(d[1]),
            "delegate": d[2],
            "partitions": int(d[3]),
            "subgraph": int(d[4]),
            "name": d[5],
        }
        for d in delegates
    ]
    errs = collections.Counter(re.findall(r"^ERROR: (.+)$", raw, re.M))
    rec["errors"] = dict(errs)
    return rec


def run_remote(cmd: str, measure_power: bool = False) -> dict:
    skin0, a715_0 = thermal_state()
    log = None
    if measure_power:
        log = subprocess.Popen(
            ["adb", "logcat", "-T", "1", "-v", "epoch", "-s", "pixel-thermal:I"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            errors="replace",
        )
    raw = adb_shell(f"cd {REMOTE} && LD_LIBRARY_PATH=lib {cmd} 2>&1")
    power = None
    if log is not None:
        time.sleep(0.5)
        log.terminate()
        log_out, _ = log.communicate()
        rails = []
        for line in log_out.splitlines():
            if "SOC binded power rails" not in line:
                continue
            sample = {k: float(v) for k, v in re.findall(r"\((\w+): ([\d.]+) mW\)", line)}
            if sample:
                rails.append(sample)
        if len(rails) > 2:
            rails = rails[1:]  # drop first sample spanning idle/load
        if rails:
            keys = ["S2S_VDD_G3D", "S2M_VDD_CPUCL2", "S7M_VDD_TPU", "S3M_VDD_CPUCL1", "S4M_VDD_CPUCL0"]
            mean_w = {k: sum(r.get(k, 0.0) for r in rails) / len(rails) / 1000.0 for k in keys}
            power = {"samples": len(rails), "total_w": sum(mean_w.values()), "rails_w": mean_w}
    skin1, a715_1 = thermal_state()
    rec = parse_result(raw)
    rec["skin_c"] = [skin0, skin1]
    rec["a715_max_mhz"] = [a715_0, a715_1]
    if power is not None:
        rec["power"] = power
    return rec


def stage_device(models_dir: str):
    adb_shell(f"mkdir -p {REMOTE}/lib {REMOTE}/models {REMOTE}/refs")
    adb("push", "work/litert/lib/libLiteRt.so", f"{REMOTE}/lib/libLiteRt.so")
    adb("push", "work/bin/ynnpack_bench", f"{REMOTE}/ynnpack_bench")
    adb_shell(f"chmod +x {REMOTE}/ynnpack_bench")
    for fname in sorted(os.listdir(models_dir)):
        if not fname.endswith(".tflite"):
            continue
        local = os.path.join(models_dir, fname)
        remote = f"{REMOTE}/models/{fname}"
        rsize = adb_shell(f"stat -c %s {remote} 2>/dev/null || echo 0").strip()
        if rsize == str(os.path.getsize(local)):
            continue
        print(f"Pushing {fname} ({os.path.getsize(local) / 1e6:.1f} MB)...", flush=True)
        adb("push", local, remote)


def run_fc_suite() -> list[dict]:
    results = []
    # 1. Delegation + M=1 comparison at T=4 on 4x A715 across all quantization formats
    fc_models = [
        "fc_w4b32_m1_n4864.tflite",
        "fc_w4b32_m1_n6761.tflite",
        "fc_w4b64_m1_n4864.tflite",
        "fc_w4c_m1_n4864.tflite",
        "fc_w4c_m1_n6761.tflite",
        "fc_w8c_m1_n4864.tflite",
        "fc_w8c_m1_n6761.tflite",
        "fc_wo_w4_m1_n4864.tflite",
    ]
    print("\n=== FC Suite 1: Quantization delegation & M=1 latency (4x A715) ===", flush=True)
    for model in fc_models:
        wait_cool(2367, max_wait=90)
        ref = f"refs/{model}.xnn.bin"
        for backend, extra in [("xnn_f75", f"--dump-out {ref}"), ("ynn", f"--ref-out {ref}")]:
            r = run_remote(f"./ynnpack_bench fc lib {backend} models/{model} --threads 4 --cores 4567 --warmup 30 --iters 400 {extra}")
            r["group"] = "fc_delegation"
            results.append(r)
            dels = ", ".join(f"{d['delegate']}:{d['replaced']}/{d['total']}" for d in r["delegations"])
            print(f"  {model:28s} {backend:7s} p50={r['p50_ms']:.4f}ms mean={r['mean_ms']:.4f}ms max_diff={r['max_diff']} [{dels}] err={r['errors']}", flush=True)

    # 2. Thread & core scaling on 100%-delegated INT4 (w4c) vs INT8 (w8c), M=1 and M=128
    print("\n=== FC Suite 2: Thread & core scaling on 100%-delegated w4c vs w8c ===", flush=True)
    scale_cases = [
        ("fc_w4c_m1_n4864.tflite", 1, "4567", 400),
        ("fc_w4c_m1_n4864.tflite", 2, "4567", 400),
        ("fc_w4c_m1_n4864.tflite", 4, "4567", 400),
        ("fc_w4c_m1_n4864.tflite", 1, "8", 400),
        ("fc_w8c_m1_n4864.tflite", 1, "4567", 400),
        ("fc_w8c_m1_n4864.tflite", 2, "4567", 400),
        ("fc_w8c_m1_n4864.tflite", 4, "4567", 400),
        ("fc_w8c_m1_n4864.tflite", 1, "8", 400),
        ("fc_w4c_m128_n4864.tflite", 1, "4567", 80),
        ("fc_w4c_m128_n4864.tflite", 4, "4567", 120),
        ("fc_w8c_m128_n4864.tflite", 1, "4567", 80),
        ("fc_w8c_m128_n4864.tflite", 4, "4567", 120),
    ]
    for model, threads, cores, iters in scale_cases:
        wait_cool(2367, max_wait=90)
        ref = f"refs/{model}_t{threads}_c{cores}.xnn.bin"
        for backend, extra in [("xnn_f75", f"--dump-out {ref}"), ("ynn", f"--ref-out {ref}")]:
            r = run_remote(f"./ynnpack_bench fc lib {backend} models/{model} --threads {threads} --cores {cores} --warmup 20 --iters {iters} {extra}")
            r["group"] = "fc_scaling"
            results.append(r)
            print(f"  {model:28s} T={threads} c={cores:4s} {backend:7s} p50={r['p50_ms']:.4f}ms mean={r['mean_ms']:.4f}ms first={r['first_ms']:.2f}ms load={r['load_ms']:.1f}ms", flush=True)
    return results


def run_llm_suite() -> list[dict]:
    results = []
    # 1. Decode-only models: w4b32 v6761 (1T vs 4T, xnn_f75 / ynn / ynn_f75), w4c v6762 (4T), w8c v6762 (4T)
    print("\n=== LLM Suite 1: Single-signature decode-only Qwen2-0.5B (4x A715) ===", flush=True)
    dec_cases = [
        ("qwen2_dec_w4b32_v6761.tflite", 1, "4567", ["xnn_f75", "ynn"]),
        ("qwen2_dec_w4b32_v6761.tflite", 4, "4567", ["xnn_f75", "ynn", "ynn_f75"]),
        ("qwen2_dec_w4c_v6762.tflite", 1, "4567", ["xnn_f75", "ynn"]),
        ("qwen2_dec_w4c_v6762.tflite", 4, "4567", ["xnn_f75", "ynn"]),
        ("qwen2_dec_w8c_v6762.tflite", 4, "4567", ["xnn_f75", "ynn"]),
    ]
    for model, threads, cores, backends in dec_cases:
        ref = f"refs/{model}_t{threads}.xnn.bin"
        for backend in backends:
            wait_cool(2300, max_wait=60)
            extra = f"--dump-out {ref}" if backend == "xnn_f75" else f"--ref-out {ref}"
            r = run_remote(
                f"./ynnpack_bench llm lib {backend} models/{model} "
                f"--threads {threads} --cores {cores} --prefill 32 --decode 64 --runs 3 --decode-only {extra}"
            )
            r["group"] = "llm_decode"
            results.append(r)
            parts = " + ".join(f"{d['delegate']}:{d['replaced']}/{d['total']}({d['partitions']}p)" for d in r["delegations"])
            print(
                f"  {model:32s} T={threads} {backend:7s} dec={r['ss_decode_tps']:5.2f} tok/s "
                f"load={r['load_ms']:6.0f}ms rss={r['rss_mb']:5.1f}MB diff={r['max_diff']} [{parts}]",
                flush=True,
            )

    # 2. Prefill_128 + decode models (4x A715)
    print("\n=== LLM Suite 2: Multi-signature prefill_128 + decode Qwen2-0.5B (4x A715) ===", flush=True)
    pf_cases = [
        ("qwen2_pf128_w4b32_v6761.tflite", 4, "4567", ["xnn_f75", "ynn"]),
        ("qwen2_pf128_w4c_v6762.tflite", 4, "4567", ["xnn_f75", "ynn"]),
        ("qwen2_pf128_w8c_v6762.tflite", 4, "4567", ["xnn_f75", "ynn"]),
    ]
    for model, threads, cores, backends in pf_cases:
        ref = f"refs/{model}_t{threads}.xnn.bin"
        for backend in backends:
            wait_cool(2300, max_wait=60)
            extra = f"--dump-out {ref}" if backend == "xnn_f75" else f"--ref-out {ref}"
            r = run_remote(
                f"./ynnpack_bench llm lib {backend} models/{model} "
                f"--threads {threads} --cores {cores} --prefill 128 --decode 64 --runs 3 {extra}"
            )
            r["group"] = "llm_pf128"
            results.append(r)
            dec_dels = [d for d in r["delegations"] if d["name"] == "decode"]
            parts = " + ".join(f"{d['delegate']}:{d['replaced']}/{d['total']}({d['partitions']}p)" for d in dec_dels)
            print(
                f"  {model:32s} T={threads} {backend:7s} pf128={r['ss_prefill_ms']:6.1f}ms dec={r['ss_decode_tps']:5.2f} tok/s "
                f"load={r['load_ms']:6.0f}ms rss={r['rss_mb']:5.1f}MB diff={r['max_diff']} [{parts}]",
                flush=True,
            )
    return results


def run_power_suite() -> list[dict]:
    """Longer (~25-35s) sustained decode-only runs capturing Pixel 5-rail SoC power."""
    print("\n=== Power Suite: Pixel 5-rail SoC energy/token (4x A715) ===", flush=True)
    results = []
    cases = [
        ("qwen2_dec_w4b32_v6761.tflite", "xnn_f75", 16),
        ("qwen2_dec_w4b32_v6761.tflite", "ynn", 8),
        ("qwen2_dec_w4c_v6762.tflite", "xnn_f75", 16),
        ("qwen2_dec_w4c_v6762.tflite", "ynn", 12),
        ("qwen2_dec_w8c_v6762.tflite", "xnn_f75", 12),
        ("qwen2_dec_w8c_v6762.tflite", "ynn", 12),
    ]
    for model, backend, runs in cases:
        skin, a715 = wait_cool(2367, max_wait=90)
        print(f"  Starting {model} ({backend}, runs={runs}) cool: skin={skin:.1f}C A715={a715}MHz", flush=True)
        r = run_remote(
            f"./ynnpack_bench llm lib {backend} models/{model} "
            f"--threads 4 --cores 4567 --prefill 32 --decode 128 --runs {runs} --decode-only",
            measure_power=True,
        )
        r["group"] = "llm_power"
        pw = r.get("power")
        if pw and r["ss_decode_tps"] > 0:
            pw["mj_per_tok"] = pw["total_w"] / r["ss_decode_tps"] * 1000.0
        results.append(r)
        pstr = f"P={pw['total_w']:.2f}W {pw['mj_per_tok']:.1f}mJ/tok (n={pw['samples']})" if pw else "no-power"
        print(
            f"  DONE {model:30s} {backend:7s} dec={r['ss_decode_tps']:5.2f} tok/s {pstr} "
            f"skin={r['skin_c'][0]:.1f}->{r['skin_c'][1]:.1f}C A715={r['a715_max_mhz'][0]}->{r['a715_max_mhz'][1]}MHz",
            flush=True,
        )
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="work/models")
    ap.add_argument("--out", default="results/bench.json")
    ap.add_argument("--suite", choices=["all", "fc", "llm", "power"], default="all")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    stage_device(args.models)
    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "device": device_info(),
        "results": [],
    }
    if os.path.exists(args.out) and args.suite != "all":
        try:
            old = json.load(open(args.out))
            payload["results"] = [r for r in old.get("results", []) if r.get("group") != f"llm_{args.suite}"]
        except Exception:
            pass

    if args.suite in ("all", "fc"):
        payload["results"].extend(run_fc_suite())
    if args.suite in ("all", "llm"):
        payload["results"].extend(run_llm_suite())
    if args.suite in ("all", "power"):
        payload["results"].extend(run_power_suite())

    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved {len(payload['results'])} results to {args.out}")


if __name__ == "__main__":
    main()
