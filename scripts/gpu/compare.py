import glob
import json
import os
import statistics

out = os.environ.get("OUT", "results/gpu")


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a, b):
    if len(a) < 3:
        return None
    ra, rb = ranks(a), ranks(b)
    ma, mb = statistics.mean(ra), statistics.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else None


def prediction_error(path):
    ttft, tpot = [], []
    if not os.path.exists(path):
        return None, None
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if not r["ok"]:
                continue
            if r["pred_ttft"] > 0 and r["ttft"] > 0:
                ttft.append(abs(r["pred_ttft"] - r["ttft"]) / r["ttft"])
            if r["pred_tpot"] > 0 and r["tpot"] > 0:
                tpot.append(abs(r["pred_tpot"] - r["tpot"]) / r["tpot"])
    med = lambda xs: statistics.median(xs) if xs else None
    return med(ttft), med(tpot)


sim = {}
if os.path.exists(f"{out}/sim.json"):
    with open(f"{out}/sim.json") as f:
        for p in json.load(f)["points"]:
            name = p["policy"].replace(":", "_").replace(",", "_")
            sim[(name, round(p["scale"], 4))] = p["attainment"]

runs = {}
for path in sorted(glob.glob(f"{out}/runs/*.json")):
    name = os.path.basename(path)[:-5]
    policy, scale = name.rsplit("_x", 1)
    with open(path) as f:
        s = json.load(f)["summary"]
    ttft_err, tpot_err = prediction_error(f"{out}/runs/{name}.requests.jsonl")
    runs.setdefault(float(scale), []).append({
        "policy": policy, "attainment": s["attainment"], "sim": sim.get((policy, round(float(scale), 4))),
        "ttft_p50": s["ttft"]["p50"], "ttft_p99": s["ttft"]["p99"], "tpot_p50": s["tpot"]["p50"], "tpot_p99": s["tpot"]["p99"],
        "requests": s["requests"], "abandoned": s.get("timed_out", 0), "failed": s["failed"], "rejected": s["rejected"],
        "ttft_pred_error": ttft_err, "tpot_pred_error": tpot_err,
    })

if not runs:
    raise SystemExit(f"no runs in {out}/runs; run scripts/gpu/run-policies.sh first")

pct = lambda x: "    -" if x is None else f"{100 * x:5.1f}"
summary = {}
for scale in sorted(runs):
    rows = sorted(runs[scale], key=lambda r: -r["attainment"])
    print(f"\nload {scale}x")
    print(f"{'policy':<18}{'real':>7}{'sim':>7}{'diff':>7}{'ttft p50':>10}{'ttft p99':>10}{'tpot p50':>10}{'tpot p99':>10}"
          f"{'abandon':>9}{'failed':>8}{'ttft err':>10}{'tpot err':>10}")
    for r in rows:
        diff = None if r["sim"] is None else r["attainment"] - r["sim"]
        print(f"{r['policy']:<18}{pct(r['attainment']):>6}%{pct(r['sim']):>6}%{pct(diff):>6} "
              f"{1000 * r['ttft_p50']:8.0f}ms{1000 * r['ttft_p99']:8.0f}ms{1000 * r['tpot_p50']:8.1f}ms{1000 * r['tpot_p99']:8.1f}ms"
              f"{r['abandoned']:9d}{r['failed'] + r['rejected']:8d}{pct(r['ttft_pred_error']):>9}%{pct(r['tpot_pred_error']):>9}%")
    paired = [r for r in rows if r["sim"] is not None]
    rho = spearman([r["attainment"] for r in paired], [r["sim"] for r in paired])
    mae = statistics.mean(abs(r["attainment"] - r["sim"]) for r in paired) if paired else None
    if paired:
        print(f"simulator vs real: mean absolute difference {100 * mae:.1f} points, rank correlation "
              + ("n/a" if rho is None else f"{rho:.2f}"))
    bad = [r["policy"] for r in rows if r["failed"] + r["rejected"] > 0.01 * r["requests"]]
    if bad:
        print("warning: more than 1% of requests failed for " + ", ".join(bad) + "; check the gateway and server logs")
    summary[str(scale)] = {"runs": rows, "sim_mean_abs_diff": mae, "sim_rank_correlation": rho}

with open(f"{out}/summary.json", "w") as f:
    json.dump(summary, f, indent=1)
print(f"\nwrote {out}/summary.json")
