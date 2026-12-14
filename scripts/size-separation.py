"""Check when Abyss separates long prompts (docs/theory.md section 7.1, WORKPLAN S2).

Runs abyss sim --policies abyss --records on the two homogeneous 70B presets, 3 seeds
per setting, and prints the markdown tables of section 7.1. With --out it also writes
them as JSON for the report.

    go build -o abyss ./cmd/abyss && python scripts/size-separation.py [--out results/separation.json]
"""
import bisect
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter

BIN = os.environ.get("BIN") or os.path.join(".", "abyss.exe" if os.name == "nt" else "abyss")
PRESETS = ["toolagent-70b", "conversation-70b"]
SCALES = [0.25, 0.5, 0.75, 1, 1.25]
SEEDS = 3
TPOT = 0.08
LONG = 32768
EDGES = [16384, 32768, 65536]
LABELS = ["<16k", "16k-32k", "32k-64k", ">=64k"]
KNOBS = [("0.75x", 0.75, []), ("0.75x, TPOT objective 0.05 s", 0.75, ["--slo-tpot", "0.05"]),
         ("0.75x, TPOT objective 0.2 s", 0.75, ["--slo-tpot", "0.2"]),
         ("0.75x, TTFT objective x0.5", 0.75, ["--slo-ttft-scale", "0.5"]),
         ("1x", 1, []), ("1x, TTFT objective x2", 1, ["--slo-ttft-scale", "2"]),
         ("1x, 2048 tokens per step", 1, ["--max-batched-tokens", "2048"]),
         ("1x, 16384 tokens per step", 1, ["--max-batched-tokens", "16384"])]
# Prefill time in seconds of an uncached 32k prompt on an idle H100 TP4 replica of
# Llama 3.1 70B (perf.Replica.PrefillTime).
PREFILL_32K = 2.99


def run(tmp, preset, scale, extra):
    rec = os.path.join(tmp, "r.jsonl")
    subprocess.run([BIN, "sim", "--preset", preset, "--policies", "abyss", "--scale", str(scale),
                    "--seeds", str(SEEDS), "--records", rec] + extra, check=True, stdout=subprocess.DEVNULL)
    with open(rec) as f:
        return [json.loads(line) for line in f]


def lost(j, t):
    # Known at time t to have missed its TTFT objective.
    deadline = j["arrival"] + j["ttft_slo"]
    if 0 <= j["first_at"] <= t:
        return j["first_at"] > deadline
    return deadline < t


def separation(records, tpot):
    met = sum(r["good"] for r in records) / len(records)
    conc, purity, flips = [], [], []
    buckets = [[0, 0, 0] for _ in LABELS]
    for seed in sorted({r["seed"] for r in records}):
        rs = sorted((r for r in records if r["seed"] == seed and r["replica"] >= 0 and r["dispatch"] >= 0),
                    key=lambda r: r["dispatch"])
        reps = sorted({r["replica"] for r in rs})
        long = [r for r in rs if r["input"] >= LONG]
        top = Counter(r["replica"] for r in long).most_common(1)[0][0]
        conc.append(sum(r["replica"] == top for r in long) / len(long))
        on_top = [r for r in rs if r["replica"] == top]
        purity.append(sum(r["input"] >= LONG for r in on_top) / len(on_top))
        # Replica whose in-flight requests have most already missed TTFT, at each dispatch.
        active = {k: [] for k in reps}
        for q in rs:
            t = q["dispatch"]
            score = {}
            for k in reps:
                active[k] = [j for j in active[k] if j["finish_at"] < 0 or j["finish_at"] > t]
                score[k] = sum(lost(j, t) for j in active[k])
            b = buckets[bisect.bisect_right(EDGES, q["input"])]
            b[0] += 1
            b[1] += q["good"]
            ties = [k for k in reps if score[k] == max(score.values())]
            b[2] += (q["replica"] in ties) / len(ties)
            active[q["replica"]].append(q)
        # Short decoding streams a 32k prefill would push past the TPOT objective, per replica.
        short = [r for r in rs if r["input"] < EDGES[0] and r["first_at"] >= 0 and r["finish_at"] >= 0
                 and r["output"] >= max(r.get("tpot_min_tokens", 0), 2)]
        slack = [(r["output"] - 1) * tpot - (r["finish_at"] - r["first_at"]) for r in short]
        span = max(r["finish_at"] for r in rs if r["finish_at"] >= 0) - min(r["arrival"] for r in rs)
        n = sum(r["finish_at"] - r["first_at"] for r in short) / (span * len(reps))
        flips.append(n * sum(0 < s < PREFILL_32K for s in slack) / len(slack))
    mean = lambda xs: sum(xs) / len(xs)
    return {"met": met, "conc": mean(conc), "purity": mean(purity), "flips": mean(flips),
            "buckets": [{"bucket": l, "requests": n, "met": m / n, "on_most_lost": a / n}
                        for l, (n, m, a) in zip(LABELS, buckets) if n]}


def pct(x):
    return f"{100 * x:.0f}%"


def main():
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    if not os.path.exists(BIN):
        sys.exit("build ./abyss first: go build -o abyss ./cmd/abyss")
    res = {"load": {}, "knobs": {}}
    with tempfile.TemporaryDirectory() as tmp:
        for p in PRESETS:
            res["load"][p] = [dict(scale=s, **separation(run(tmp, p, s, []), TPOT)) for s in SCALES]
            res["knobs"][p] = [dict(setting=l, **separation(run(tmp, p, s, x), float(x[1]) if x[:1] == ["--slo-tpot"] else TPOT))
                               for l, s, x in KNOBS]
    print("### Separation and load\n")
    print("| Workload | Load | Abyss met | Prompts >= 32k on the top replica | Their share of its requests | Short streams a 32k prefill pushes past TPOT |")
    print("|---|---|---|---|---|---|")
    for p in PRESETS:
        for r in res["load"][p]:
            print(f"| {p} | {r['scale']:g}x | {100 * r['met']:.1f}% | {pct(r['conc'])} | {pct(r['purity'])} | {r['flips']:.1f} |")
    print("\n### Placement on the replica whose requests already missed\n")
    print("| Workload | Load | Prompt tokens | Abyss met | On the most-lost replica |")
    print("|---|---|---|---|---|")
    for p in PRESETS:
        for r in res["load"][p]:
            if r["scale"] in (0.75, 1):
                for b in r["buckets"]:
                    print(f"| {p} | {r['scale']:g}x | {b['bucket']} | {pct(b['met'])} | {pct(b['on_most_lost'])} |")
    print("\n### Objectives and chunk budget\n")
    print("| Setting | " + " | ".join(f"{p} met | {p} prompts >= 32k on the top replica" for p in PRESETS) + " |")
    print("|---|" + "---|---|" * len(PRESETS))
    for i, (l, _, _) in enumerate(KNOBS):
        print(f"| {l} | " + " | ".join(f"{100 * res['knobs'][p][i]['met']:.1f}% | {pct(res['knobs'][p][i]['conc'])}" for p in PRESETS) + " |")
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
