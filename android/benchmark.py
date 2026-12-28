"""Two-request Pixel 8a provider benchmark. Requires both APKs built with -Pcosyvoice.bench."""
import argparse
import re
import subprocess
from pathlib import Path

PACKAGE = 'io.github.kazeevn.cosyvoice.bench'
TEST = 'io.github.kazeevn.cosyvoice.DeviceTest#sustained'


def report(path):
    # logcat -v epoch timestamps and per-request elapsedRealtime offsets.
    data = path.read_text()
    start = re.search(r'([\d.]+) .*CosyBench.*request=0 elapsed=(\d+)', data)
    result = re.search(r'seconds=(\d+) rtf=([\d.]+) tailSeconds=(\d+) tailAudio=([\d.]+) tailRTF=([\d.]+)', data)
    if not start or not result:
        raise SystemExit(f'Incomplete run. See {path}')
    print(result[0])
    print('First complete sentence (s)', int(start[2]) / 1000)
    end = float(start[1]) - int(start[2]) / 1000 + int(result[1])
    duration = int(result[3])
    frequencies = [int(cap) for t, cap in re.findall(r'^freq (\d+) \d+ (\d+)', data, re.M)
                   if end - duration <= int(t) <= end]
    if frequencies:
        print('Mean A715 cap (MHz)', round(sum(frequencies) / len(frequencies) / 1000))
    samples = re.findall(r'([\d.]+) .*CosyBench.*prefill=([\d.]+) decode=([\d.]+) tokens=(\d+)', data)
    tail = [(float(p), float(d), int(n)) for t, p, d, n in samples if end - duration <= float(t) <= end]
    if tail:
        print('Mean prefill to first token (ms)', round(sum(p for p, _, _ in tail) / len(tail)))
        print('Decode (tokens/s)', round(1000 * sum(n - 1 for _, _, n in tail) / sum(d for _, d, _ in tail), 2))
    rails = {}
    for line in data.splitlines():
        if 'SOC binded power rails' not in line or not end - duration <= float(line.split()[0]) <= end:
            continue
        for rail, mw in re.findall(r'\((\w+): ([\d.]+) mW\)', line):
            rails.setdefault(rail, []).append(float(mw))
    if rails:
        watts = {k: round(sum(v) / len(v) / 1000, 4) for k, v in rails.items()}
        print('Mean sampled rail power (W)', watts)
        print('Estimated monitored rails J/audio s', round(sum(watts.values()) * float(result[5]), 3))
    else:
        print('No rail samples available')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--seconds', type=int, default=900)
    parser.add_argument('--threads', type=int, choices=(2, 3, 4), default=4)
    parser.add_argument('--poll', type=int, choices=(0, 1, 5, 50), default=50)
    parser.add_argument('--prefix', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--report', action='store_true')
    args = parser.parse_args()
    if args.report:
        return report(args.log)
    cmd = ['adb', 'shell', 'am', 'instrument', '-w', '-e', 'class', TEST,
           '-e', 'seconds', str(args.seconds)]
    for option in ('threads', 'poll', 'prefix'):
        cmd.extend(['-e', option, str(getattr(args, option)).lower()])
    cmd.append(PACKAGE + '.test/androidx.test.runner.AndroidJUnitRunner')
    with args.log.open('w') as stream:
        print('Arguments', vars(args), file=stream, flush=True)
        log = subprocess.Popen(['adb', 'logcat', '-T', '1', '-v', 'epoch', '-s',
                                'CosyVoice:I', 'CosyBench:I', 'pixel-thermal:I'], stdout=stream)
        cpu = subprocess.Popen(['adb', 'shell', 'while true; do echo freq $(date +%s) '
                                '$(cat /sys/devices/system/cpu/cpu4/cpufreq/scaling_{cur,max}_freq); sleep 5; done'],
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
