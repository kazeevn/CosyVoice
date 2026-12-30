"""Three-request Pixel 8a provider benchmark. Requires both APKs built with -Pcosyvoice.bench."""
import argparse
import re
import subprocess
from pathlib import Path

PACKAGE = 'io.github.kazeevn.cosyvoice.bench'
TEST = 'io.github.kazeevn.cosyvoice.DeviceTest#sustained'


def report(path):
    # logcat -v epoch timestamps and per-request elapsedRealtime offsets.
    data = path.read_text(errors='replace')
    start = re.search(r'([\d.]+) .*CosyBench.*request=0 elapsed=(\d+)', data)
    result = re.search(r'seconds=(\d+) rtf=([\d.]+) tailSeconds=(\d+) tailAudio=([\d.]+) tailRTF=([\d.]+)', data)
    if not start or not result:
        raise SystemExit(f'Incomplete run. See {path}')
    print(result[0])
    print('First complete sentence (s)', int(start[2]) / 1000)
    end = float(start[1]) - int(start[2]) / 1000 + int(result[1])
    duration = int(result[3])
    tail_rtf = float(result[5])
    frequencies = [int(cap) for t, cap in re.findall(r'^freq (\d+) \d+ (\d+)', data, re.M)
                   if end - duration <= int(t) <= end]
    if frequencies:
        print('Mean A715 cap (MHz)', round(sum(frequencies) / len(frequencies) / 1000))
    gpu_freqs = [int(f) for t, f in re.findall(r'^gpu (\d+) (\d+)', data, re.M)
                 if end - duration <= int(t) <= end]
    if gpu_freqs:
        print('Mean GPU freq (MHz)', round(sum(gpu_freqs) / len(gpu_freqs) / 1000))
    skins = [(int(t), float(v)) for t, v in re.findall(r'^skin (\d+) ([\d.]+)', data, re.M)]
    if skins:
        tail_skins = [v for t, v in skins if end - duration <= t <= end]
        print('VIRTUAL-SKIN (C)', f'start={skins[0][1]:.1f} tail_mean={sum(tail_skins)/len(tail_skins):.1f} max={max(v for _, v in skins):.1f}'
              if tail_skins else f'start={skins[0][1]:.1f}')
    batts = [(int(t), float(v) / 10.0) for t, v in re.findall(r'^batt (\d+) ([\d.]+)', data, re.M)]
    if batts:
        tail_batts = [v for t, v in batts if end - duration <= t <= end]
        print('Battery temp (C)', f'start={batts[0][1]:.1f} tail_mean={sum(tail_batts)/len(tail_batts):.1f} max={max(v for _, v in batts):.1f}'
              if tail_batts else f'start={batts[0][1]:.1f}')
    therms = [int(th) for t, th in re.findall(r'([\d.]+) .*CosyBench.*thermal=(\d+)', data)
              if end - duration <= float(t) <= end]
    if therms:
        print('Tail thermal status', f'mean={sum(therms)/len(therms):.2f} max={max(therms)}')
    samples = re.findall(r'([\d.]+) .*CosyBench.*prefill=([\d.]+) decode=([\d.]+) tokens=(\d+)', data)
    tail = [(float(p), float(d), int(n)) for t, p, d, n in samples if end - duration <= float(t) <= end]
    if tail:
        print('Mean prefill to first token (ms)', round(sum(p for p, _, _ in tail) / len(tail)))
        print('Decode (tokens/s)', round(1000 * sum(n - 1 for _, _, n in tail) / sum(d for _, d, _ in tail), 2))
    rails = {}
    psp = []
    for line in data.splitlines():
        ts = line.split()[0] if line.split() else ''
        try:
            tval = float(ts)
        except ValueError:
            continue
        if not end - duration <= tval <= end:
            continue
        if 'SOC binded power rails' in line:
            for rail, mw in re.findall(r'\((\w+): ([\d.]+) mW\)', line):
                rails.setdefault(rail, []).append(float(mw))
        elif 'PARTIAL_SYSTEM_POWER' in line:
            m = re.search(r'PARTIAL_SYSTEM_POWER[^0-9]*([\d.]+)', line)
            if m:
                psp.append(float(m[1]))
    if rails:
        watts = {k: round(sum(v) / len(v) / 1000, 4) for k, v in rails.items()}
        print('Mean sampled rail power (W)', watts)
        print('Estimated monitored rails J/audio s', round(sum(watts.values()) * tail_rtf, 3))
    else:
        print('No rail samples available')
    if psp:
        psp_w = sum(psp) / len(psp) / 1000
        print('Mean PARTIAL_SYSTEM_POWER (W)', round(psp_w, 3))
        print('Estimated PARTIAL_SYSTEM_POWER J/audio s', round(psp_w * tail_rtf, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--seconds', type=int, default=900)
    parser.add_argument('--threads', type=int, choices=(2, 3, 4), default=4)
    parser.add_argument('--report', action='store_true')
    args = parser.parse_args()
    if args.report:
        return report(args.log)
    cmd = ['adb', 'shell', 'am', 'instrument', '-w', '-e', 'class', TEST,
           '-e', 'seconds', str(args.seconds), '-e', 'threads', str(args.threads),
           PACKAGE + '.test/androidx.test.runner.AndroidJUnitRunner']
    with args.log.open('w') as stream:
        print('Arguments', vars(args), file=stream, flush=True)
        log = subprocess.Popen(['adb', 'logcat', '-T', '1', '-v', 'epoch', '-s',
                                'CosyVoice:I', 'CosyBench:I', 'pixel-thermal:I'], stdout=stream)
        cpu = subprocess.Popen(['adb', 'shell',
                                'i=0; while true; do t=$(date +%s); '
                                'echo freq $t $(cat /sys/devices/system/cpu/cpu4/cpufreq/scaling_{cur,max}_freq); '
                                'g=$(cat /sys/devices/platform/1f000000.mali/cur_freq 2>/dev/null); [ -n "$g" ] && echo gpu $t $g; '
                                'if [ $((i % 3)) -eq 0 ]; then '
                                's=$(dumpsys thermalservice | grep "Temperature{mValue=.*mName=VIRTUAL-SKIN," | tail -1 | cut -d= -f2 | cut -d, -f1); '
                                '[ -n "$s" ] && echo skin $t $s; '
                                'b=$(dumpsys battery | grep "temperature:" | cut -d: -f2); '
                                '[ -n "$b" ] && echo batt $t $b; '
                                'fi; i=$((i+1)); sleep 5; done'],
                               stdout=stream)
        try:
            result = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=True)
            print(result.stdout)
            if 'OK (1 test)' not in result.stdout:
                raise SystemExit(1)
        finally:
            for p in (cpu, log):
                p.terminate()
                p.wait()
    report(args.log)


if __name__ == '__main__':
    main()
