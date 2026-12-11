"""Compare Abyss with tuned size-interval per request (WORKPLAN S1).

Runs ./abyss sim with --records on toolagent-70b and mixed-hetero at 0.75x and 1x,
3 seeds, and prints markdown tables for docs/size-interval-diagnosis.md.

    go build -o abyss ./cmd/abyss && python scripts/size-interval-diagnosis.py
"""
import json
import os
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict

PRESETS = ["toolagent-70b", "mixed-hetero"]
SCALES = ["0.75", "1"]
SEEDS = 3
EDGES = [4096, 16384, 32768, 65536]
LABELS = ["<4k", "4k-16k", "16k-32k", "32k-64k", ">64k"]


BIN = os.path.join(".", "abyss.exe" if os.name == "nt" else "abyss")

def tuned_sita(preset):
    with open(f"results/tuned/{preset}.json") as f:
        return next(c["best"] for c in json.load(f)["choices"] if c["family"] == "sita")


def bucket(n):
    return next((i for i, e in enumerate(EDGES) if n < e), len(EDGES))


def ttft_ok(r):
    return r["first_at"] >= 0 and r["first_at"] - r["arrival"] <= r["ttft_slo"]


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "-"


def run(preset, scale, sita, tmp):
    rec, out = f"{tmp}/{preset}-{scale}.jsonl", f"{tmp}/{preset}-{scale}.json"
    subprocess.run([BIN, "sim", "--preset", preset, "--policies", f"abyss,{sita}", "--scale", scale,
                    "--seeds", str(SEEDS), "--records", rec, "--out", out], check=True, stdout=subprocess.DEVNULL)
    with open(rec) as f:
        records = [json.loads(line) for line in f]
    with open(out) as f:
        sw = json.load(f)
    return records, sw


def by_length(records, pols):
    print("| Prompt tokens | Share | " + " | ".join(f"{p} met | {p} TTFT miss | {p} TPOT miss | {p} misses per run" for p in pols) + " |")
    print("|---|---|" + "---|---|---|---|" * len(pols))
    n_all = sum(1 for r in records if r["policy"] == pols[0])
    for b, label in enumerate(LABELS):
        row = [label]
        for i, p in enumerate(pols):
            rs = [r for r in records if r["policy"] == p and bucket(r["input"]) == b]
            if i == 0:
                row.append(pct(len(rs), n_all))
            good = sum(r["good"] for r in rs)
            row += [pct(good, len(rs)), pct(sum(not ttft_ok(r) for r in rs), len(rs)),
                    pct(sum(ttft_ok(r) and not r["good"] for r in rs), len(rs)), f"{(len(rs) - good) / SEEDS:.0f}"]
        print("| " + " | ".join(row) + " |")
    print()


def by_replica(records, sw, pol, cutoff):
    reps = defaultdict(list)
    for r in records:
        if r["policy"] == pol and r["replica"] >= 0:
            reps[r["replica"]].append(r)
    stats = defaultdict(lambda: defaultdict(list))
    for run in sw["runs"]:
        if run["policy"] == pol and run.get("result"):
            for i, s in enumerate(run["result"]["summary"]["replicas"]):
                stats[i]["busy"].append(s["busy"])
                stats[i]["pre"].append(s["preemptions"])
    n = sum(len(v) for v in reps.values())
    n_long = sum(r["input"] >= cutoff for v in reps.values() for r in v)
    print(f"| Replica | Requests | Long prompts (>= {cutoff // 1024}k) | Median prompt | Cache hit | Short met | Short TPOT miss | Long met | Busy | Preemptions per run |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for i in sorted(reps):
        rs = reps[i]
        short = [r for r in rs if r["input"] < cutoff]
        long_ = [r for r in rs if r["input"] >= cutoff]
        print(f"| {i} {sw['fleet'][i]} | {pct(len(rs), n)} | {pct(len(long_), n_long)} | {statistics.median(r['input'] for r in rs):.0f} "
              f"| {pct(sum(r['hit'] for r in rs), sum(r['input'] for r in rs))} | {pct(sum(r['good'] for r in short), len(short))} "
              f"| {pct(sum(ttft_ok(r) and not r['good'] for r in short), len(short))} | {pct(sum(r['good'] for r in long_), len(long_))} "
              f"| {100 * statistics.mean(stats[i]['busy']):.0f}% | {statistics.mean(stats[i]['pre']):.0f} |")
    print()


def separation(records, pols, cutoff):
    print(f"| Policy | Long prompts on the replica taking most of them | Short prompts on that replica | Long-prompt share of that replica's requests |")
    print("|---|---|---|---|")
    for p in pols:
        rows = []
        for seed in range(SEEDS):
            rs = [r for r in records if r["policy"] == p and r["seed"] == seed and r["replica"] >= 0]
            longs = defaultdict(int)
            for r in rs:
                if r["input"] >= cutoff:
                    longs[r["replica"]] += 1
            top = max(longs, key=lambda k: longs[k])
            on_top = [r for r in rs if r["replica"] == top]
            n_short = sum(r["input"] < cutoff for r in rs)
            rows.append((longs[top] / sum(longs.values()), sum(r["input"] < cutoff for r in on_top) / n_short,
                         longs[top] / len(on_top)))
        print(f"| {p} | " + " | ".join(f"{100 * statistics.mean(x):.0f}%" for x in zip(*rows)) + " |")
    print()


def main():
    if not os.path.exists(BIN):
        sys.exit("build ./abyss first: go build -o abyss ./cmd/abyss")
    with tempfile.TemporaryDirectory() as tmp:
        for preset in PRESETS:
            sita = tuned_sita(preset)
            cutoff = int(sita.split(":")[1].split(",")[0])
            pols = ["abyss", sita]
            for scale in SCALES:
                records, sw = run(preset, scale, sita, tmp)
                print(f"### {preset}, {scale}x, `abyss` and tuned `{sita}`, {SEEDS} seeds\n")
                print("Attainment and misses by prompt length:\n")
                by_length(records, pols)
                print(f"Separation of long prompts (at or above the {cutoff // 1024}k cutoff), mean over seeds:\n")
                separation(records, pols, cutoff)
                for p in pols:
                    print(f"Per replica, `{p}`:\n")
                    by_replica(records, sw, p, cutoff)


if __name__ == "__main__":
    main()
