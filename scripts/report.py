import json
import os
import re
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

PRESETS = ["conversation-70b", "toolagent-70b", "agent-8b", "mixed-hetero"]
TRACES = {"conversation-70b", "toolagent-70b"}
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
TITLES = {
    "conversation-70b": "Mooncake conversation trace, Llama 3.1 70B",
    "toolagent-70b": "Mooncake tool and agent trace, Llama 3.1 70B",
    "agent-8b": "Coding agent sessions, Llama 3.1 8B",
    "mixed-hetero": "Chat, agent and RAG mix, Qwen3 32B",
}
SHORT = {
    "conversation-70b": "Conversation trace",
    "toolagent-70b": "Tool and agent trace",
    "agent-8b": "Coding agent sessions",
    "mixed-hetero": "Mixed traffic, mixed GPUs",
}
INLINE = {
    "conversation-70b": "the conversation trace",
    "toolagent-70b": "the tool and agent trace",
    "agent-8b": "the coding agent sessions",
    "mixed-hetero": "the mixed-GPU fleet",
}
LABELS = {
    "abyss": "Abyss",
    "abyss-selfish": "Selfish twin",
    "llm-d-predicted": "llm-d predicted latency",
    "llm-d": "llm-d weighted blend (pre-August 2026 default)",
    "llm-d-sticky": "llm-d sticky until saturated",
    "dynamo": "Dynamo KV router",
    "sglang": "SGLang cache-aware",
    "preble": "Preble-style",
    "sita": "Size-interval",
    "least-work": "Least work",
    "round-robin": "Round robin",
    "least-request": "Least request",
    "chwbl": "Bounded-load hashing",
    "abyss-no-interference": "Without interference term",
    "abyss-no-cache": "Without cache term",
    "abyss-oracle": "Known output lengths",
    "abyss-late-binding": "With late binding",
    "abyss-shed": "With admission control",
    "abyss-pool": "Abyss in size pools",
}
ORDER = ["abyss", "abyss-selfish", "llm-d-predicted", "llm-d-sticky", "llm-d", "dynamo", "sglang", "preble", "sita", "least-work", "round-robin", "least-request", "chwbl"]
EXISTING = ["llm-d-predicted", "llm-d-sticky", "llm-d", "dynamo", "sglang", "preble", "round-robin", "least-request", "chwbl"]
HEURISTIC = ["sita", "least-work"]
BASELINES = EXISTING + HEURISTIC
FAMILIES = ["llm-d", "llm-d-sticky", "dynamo", "sglang", "chwbl", "sita"]
PHRASE = {
    "abyss-selfish": "the selfish twin",
    "llm-d-predicted": "llm-d predicted-latency routing",
    "llm-d": "the llm-d weighted blend",
    "llm-d-sticky": "llm-d sticky-until-saturated routing",
    "dynamo": "the Dynamo KV router",
    "sglang": "the SGLang router",
    "preble": "Preble-style routing",
    "sita": "the size-interval heuristic",
    "least-work": "least-work routing",
    "round-robin": "round robin",
    "least-request": "least-request routing",
    "chwbl": "bounded-load hashing",
}
ROBUST_GROUPS = [
    ("Engine settings", [
        ("long-prefill-2048", "vLLM long-prefill cap of 2048 tokens"),
        ("chunk-2048", "Step budget of 2048 tokens instead of 8192"),
    ]),
    ("Uniform speed error", [
        ("replicas-40pct-slower", "Every replica 40% slower than modeled"),
        ("replicas-25pct-faster", "Every replica 25% faster than modeled"),
        ("bias-spread-30pct", "Hidden per-replica speed spread of ±30% instead of ±12%"),
    ]),
    ("Model error that one speed factor cannot absorb", [
        ("prefill-gemm-slower", "Matrix-multiply efficiency 27% below the model"),
        ("attention-slower", "Attention efficiency 40% below the model"),
        ("decode-bandwidth-lower", "Memory-bandwidth efficiency 25% below the model"),
        ("prefill-and-attention-slower", "Matrix-multiply and attention efficiency both below the model"),
        ("prefill-faster-decode-slower", "Matrix multiplies 30% faster, memory bandwidth 25% slower"),
    ]),
]
ROBUST_LABELS = {k: v for _, rows in ROBUST_GROUPS for k, v in rows}
STRUCT_GROUP = "Structural difference that the model does not represent"
STRUCTURAL = [
    ("config-mismatch", "Replicas run 2048 tokens and 128 sequences per step; Abyss assumes 8192 and 256", "the hidden step budget"),
    ("no-mix", "Steps are prefill-only while a prompt waits, decode-only otherwise", "steps without mixing"),
    ("additive-kernels", "Step time is compute time plus memory time, with no overlap", "additive step time"),
    ("graph-pad", "Decode-only batches padded to a CUDA graph size", "graph padding"),
    ("no-mix-additive", "Steps without mixing and additive step time", "both scheduler and step-time changes"),
]
MISMATCH = [k for k, _ in ROBUST_GROUPS[2][1]]
SENSITIVITY = [
    ("reference", "Reference: TTFT 1 s + 0.15 s per 1k tokens, TPOT 80 ms"),
    ("tpot-120ms", "TPOT 120 ms"),
    ("tpot-200ms", "TPOT 200 ms"),
    ("ttft-2x", "TTFT 2 s + 0.3 s per 1k tokens"),
    ("ttft-2x-tpot-150ms", "TTFT 2 s + 0.3 s per 1k tokens, TPOT 150 ms"),
    ("tpot-min-16", "TPOT objective only for responses of 16 tokens or more"),
]
SENS_PRESETS = ["conversation-70b", "toolagent-70b"]
TTFT_SCALES = [1, 2, 4, 8]
TRANSFER = [("12.5", "100 Gb/s network"), ("50", "400 Gb/s per GPU, the default"), ("450", "NVLink inside one node")]
STAGES = [("prefill", "Arrival to end of prefill"), ("kv_transfer", "KV transfer"), ("decode_wait", "Wait for a decode slot")]
TARGETS = [0.8, 0.7]
GPU_SKIP = {"gpu-dry-run", "gpu-heldout"}
MODEL_NAMES = {"llama-3.1-8b": "Llama 3.1 8B", "meta-llama/Llama-3.1-8B-Instruct": "Llama 3.1 8B Instruct"}
TRACE_NAMES = {"conversation-70b": "the Mooncake conversation trace", "toolagent-70b": "the Mooncake tool and agent trace"}


def load(path):
    with open(os.path.join(RES, path), encoding="utf-8") as f:
        return json.load(f)


def exists(path):
    return os.path.exists(os.path.join(RES, path))


def family(policy):
    return policy.split(":")[0]


def phrase(policy):
    return PHRASE.get(family(policy), label(policy))


def label(spec):
    name, _, args = spec.partition(":")
    base = LABELS.get(name, name)
    if not args:
        return base
    if name in ("sita", "abyss-pool"):
        cut, n = args.split(",")
        k = int(float(cut)) // 1024
        n = int(float(n))
        return f"{base} ({k}k cutoff, {n} long {'replica' if n == 1 else 'replicas'})"
    return f"{base} ({args.replace(',', ', ')})"


def pct(v, d=1):
    return f"{100 * v:.{d}f}%"


def pts_(v):
    return f"{abs(100 * v):.0f}"


def sec(v):
    if v >= 10:
        return f"{v:.1f} s"
    if v >= 1:
        return f"{v:.2f} s"
    return f"{1000 * v:.0f} ms"


def at(points, policy, scale):
    for p in points:
        if p["policy"] == policy and abs(p["scale"] - scale) < 1e-9:
            return p
    return None


def best(points, scale, policies, key="attainment"):
    out = None
    for p in points:
        if abs(p["scale"] - scale) > 1e-9:
            continue
        if family(p["policy"]) not in policies and p["policy"] not in policies:
            continue
        if out is None or p[key] > out[key]:
            out = p
    return out


def scales(points):
    return sorted({p["scale"] for p in points})


def native(points):
    return min(scales(points), key=lambda s: abs(s - 1))


def capacity(points, policy, target):
    xs = sorted([p for p in points if p["policy"] == policy], key=lambda p: p["scale"])
    if not xs:
        return None
    if xs[0]["attainment"] < target:
        return ("below", xs[0]["scale"], xs[0]["rate"])
    for a, b in zip(xs, xs[1:]):
        if b["attainment"] < target:
            f = (a["attainment"] - target) / (a["attainment"] - b["attainment"])
            return ("at", a["scale"] + f * (b["scale"] - a["scale"]), a["rate"] + f * (b["rate"] - a["rate"]))
    return ("above", xs[-1]["scale"], xs[-1]["rate"])


def cap_text(c):
    if c is None:
        return "n/a"
    kind, s, r = c
    if kind == "below":
        return f"below {s:g}×"
    if kind == "above":
        return f"{s:g}× or more"
    return f"{s:.2f}× ({r:.2f} req/s)"


def cap_value(c):
    if c is None:
        return -1
    kind, s, _ = c
    return {"below": s - 1, "above": s + 1}.get(kind, s)


def gap_phrase(diff, where):
    if abs(diff) < 0.01:
        return f"level on {where}"
    return f"{'ahead' if diff > 0 else 'behind'} by {pts_(diff)} {'point' if round(abs(100 * diff)) == 1 else 'points'} on {where}"


def num(n):
    return {1: "one", 2: "two", 3: "three", 9: "nine", 10: "ten"}.get(n, str(n))


# Run counts as words: (trace windows, generator seeds).
def run_counts(D, held=False):
    def n(ps):
        v = {len(D.tuned[p]["evaluation_seeds"]) if held else D.main[p]["seeds"] for p in ps if p in D.main and (not held or p in D.tuned)}
        return num(max(v)) if v else "no"
    return n([p for p in PRESETS if p in TRACES]), n([p for p in PRESETS if p not in TRACES])


# Paired 95% t interval of a minus b over the held-out seeds.
def paired_ci(D, preset, a, b, s):
    by = {}
    for r in D.tuned[preset]["evaluation"]["runs"]:
        if abs(r["scale"] - s) < 1e-9 and r["policy"] in (a, b):
            by.setdefault(r["seed"], {})[r["policy"]] = r["result"]["summary"]["slo_attainment"]
    x = [v[a] - v[b] for v in by.values() if a in v and b in v]
    if len(x) < 2:
        return None
    m = statistics.mean(x)
    h = T95[len(x) - 1] * statistics.stdev(x) / len(x) ** 0.5
    return m, m - h, m + h


def heur_ci(D, p):
    h = D.headline(p)
    return paired_ci(D, p, "abyss", h["heuristic"]["policy"], h["scale"])


# ahead, level or behind the heuristic; level when the interval includes zero.
def heur_verdict(D, p):
    h = D.headline(p)
    g = h["abyss"]["attainment"] - h["heuristic"]["attainment"]
    c = heur_ci(D, p)
    if abs(g) <= 0.005 or (c and c[1] <= 0 <= c[2]):
        return "level"
    return "ahead" if g > 0 else "behind"


def ci_text(c):
    return f"{100 * c[0]:+.1f} ({100 * c[1]:+.1f} to {100 * c[2]:+.1f})" if c else ""


def join(parts):
    if len(parts) <= 1:
        return "".join(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1]


class Data:
    def __init__(self):
        self.main = {p: load(p + ".json") for p in PRESETS if exists(p + ".json")}
        self.tuned = {p: load(os.path.join("tuned", p + ".json")) for p in PRESETS if exists(os.path.join("tuned", p + ".json"))}
        self.abl = {p: load(os.path.join("ablations", p + ".json")) for p in ["conversation-70b", "agent-8b"] if exists(os.path.join("ablations", p + ".json"))}
        self.robust = {}
        for k in ROBUST_LABELS:
            if exists(os.path.join("robustness", k + ".json")):
                self.robust[k] = load(os.path.join("robustness", k + ".json"))
        self.struct = {k: load(os.path.join("structural", k + ".json")) for k, _, _ in STRUCTURAL if exists(os.path.join("structural", k + ".json"))}
        self.sens = {}
        for p in SENS_PRESETS:
            for k, _ in SENSITIVITY:
                path = os.path.join("sensitivity", f"{p}-{k}.json")
                if exists(path):
                    self.sens.setdefault(p, {})[k] = load(path)
        self.ttft = {}
        for p in PRESETS:
            for m in TTFT_SCALES:
                path = os.path.join("sensitivity", f"{p}-ttft-scale-{m}.json")
                if exists(path):
                    self.ttft.setdefault(p, {})[m] = load(path)
        self.scaling = {}
        for n in [8, 16, 32, 64]:
            if exists(os.path.join("scaling", f"replicas-{n}.json")):
                self.scaling[n] = load(os.path.join("scaling", f"replicas-{n}.json"))
        self.hybrid = {p: load(os.path.join("hybrid", p + ".json")) for p in PRESETS if exists(os.path.join("hybrid", p + ".json"))}
        self.disagg = {p: load(os.path.join("disagg", p + ".json")) for p in PRESETS if exists(os.path.join("disagg", p + ".json"))}
        self.transfer = {g: load(os.path.join("disagg", f"transfer-{g}.json")) for g, _ in TRANSFER if exists(os.path.join("disagg", f"transfer-{g}.json"))}
        self.micro = load("microbench.json") if exists("microbench.json") else None
        self.sep = load("separation.json") if exists("separation.json") else None
        cal = sorted(os.listdir(os.path.join(RES, "calibration"))) if os.path.isdir(os.path.join(RES, "calibration")) else []
        self.calib = load(os.path.join("calibration", cal[0])) if cal else None
        self.gpu = {}
        for d in sorted(os.listdir(RES)):
            if not d.startswith("gpu") or d in GPU_SKIP or not exists(os.path.join(d, "summary.json")):
                continue
            files = sorted(os.listdir(os.path.join(RES, d)))
            self.gpu[d] = {
                "summary": load(os.path.join(d, "summary.json")),
                "gateway": load(os.path.join(d, "gateway.json")),
                "meta": load(os.path.join(d, "meta.json")) if "meta.json" in files else {},
                "calib": [load(os.path.join(d, f)) for f in files if f.startswith("calibration-")],
            }

    def run(self, preset, policy, scale, seed=0):
        for r in self.main[preset]["runs"]:
            if r["policy"] == policy and abs(r["scale"] - scale) < 1e-9 and r["seed"] == seed and r.get("result"):
                return r["result"]
        return None

    def choice(self, preset, fam):
        t = self.tuned.get(preset)
        if not t:
            return None
        c = next((c for c in t["choices"] if c["family"] == fam), None)
        return c["best"] if c else None

    def tuned_best(self, preset, s, families, extra=()):
        pts = self.tuned[preset]["evaluation"]["points"]
        out = None
        cands = []
        for fam in families:
            cands.append(at(pts, fam, s))
            ch = self.choice(preset, fam)
            if ch:
                cands.append(at(pts, ch, s))
        cands += [at(pts, x, s) for x in extra]
        for c in cands:
            if c and (out is None or c["attainment"] > out["attainment"]):
                out = c
        return out

    def tuned_rows(self, preset):
        pts = self.tuned[preset]["evaluation"]["points"]
        out = []
        for s in scales(pts):
            prod = self.tuned_best(preset, s, ["llm-d", "llm-d-sticky", "dynamo", "sglang", "chwbl"])
            research = best(pts, s, ["preble", "llm-d-predicted"])
            existing = max([x for x in [prod, research] if x], key=lambda x: x["attainment"])
            heur = self.tuned_best(preset, s, ["sita"], ["least-work"])
            out.append({"scale": s, "abyss": at(pts, "abyss", s), "selfish": at(pts, "abyss-selfish", s), "prod": prod, "research": research, "existing": existing, "heuristic": heur})
        return out

    def headline(self, preset):
        rows = self.tuned_rows(preset)
        return min(rows, key=lambda r: abs(r["scale"] - 1))

    def robust_heuristic(self, pts, s):
        cands = [at(pts, "sita", s), at(pts, "least-work", s)]
        ch = self.choice("conversation-70b", "sita")
        if ch:
            cands.append(at(pts, ch, s))
        cands = [c for c in cands if c]
        return max(cands, key=lambda c: c["attainment"]) if cands else None

    def sens_row(self, preset, key, s):
        d = self.sens[preset][key]["points"]
        pig = at(d, "abyss", s)
        existing = best(d, s, EXISTING)
        heur = best(d, s, HEURISTIC)
        return pig, at(d, "abyss-selfish", s), existing, heur

    def ttft_row(self, preset, m, s):
        d = self.ttft[preset][m]["points"]
        return at(d, "abyss", s), at(d, "abyss-selfish", s), best(d, s, EXISTING), best(d, s, HEURISTIC)


def loc():
    total = {"go": 0, "test": 0, "ts": 0}
    for base, _, files in os.walk(ROOT):
        if "node_modules" in base or ".git" in base or os.sep + "dist" in base:
            continue
        for f in files:
            p = os.path.join(base, f)
            if f.endswith("_test.go"):
                total["test"] += sum(1 for _ in open(p, encoding="utf-8"))
            elif f.endswith(".go"):
                total["go"] += sum(1 for _ in open(p, encoding="utf-8"))
            elif f.endswith((".ts", ".tsx")) and os.sep + "web" + os.sep in p:
                total["ts"] += sum(1 for _ in open(p, encoding="utf-8"))
    return total


def fleet_text(fleet):
    counts = {}
    for f in fleet:
        counts[f] = counts.get(f, 0) + 1
    parts = []
    for k, n in counts.items():
        name, _, tp = k.rpartition(" x")
        name = name.replace(" SXM", "").replace(" 80GB", "")
        parts.append(f"{n} × {name}" + (f" TP{tp}" if tp and tp != "1" else ""))
    return ", ".join(parts)


def headline_table(D):
    rows = ["| Workload | Fleet | Abyss | Best existing router | Size-interval heuristic | Abyss minus heuristic (95% CI) | Abyss, by prompt tokens | Heuristic, by prompt tokens |", "|---|---|---|---|---|---|---|---|"]
    for p in PRESETS:
        if p not in D.tuned or p not in D.main:
            continue
        h = D.headline(p)
        e, x, g = h["existing"], h["heuristic"], h["abyss"]
        top = max(g["attainment"], e["attainment"], x["attainment"])
        ttop = max(g["token_weighted_attainment"], x["token_weighted_attainment"])
        b = lambda v, m: f"**{pct(v)}**" if abs(v - m) < 1e-12 else pct(v)
        rows.append(f"| {TITLES[p]} | {fleet_text(D.main[p]['fleet'])} | {b(g['attainment'], top)} | {b(e['attainment'], top)} ({label(e['policy'])}) | {b(x['attainment'], top)} ({heur_label(x['policy'])}) | {ci_text(heur_ci(D, p))} | {b(g['token_weighted_attainment'], ttop)} | {b(x['token_weighted_attainment'], ttop)} |")
    return "\n".join(rows)


def heur_label(spec):
    if spec == "sita":
        return "default settings"
    if spec == "least-work":
        return "least work"
    return label(spec).replace("Size-interval (", "").rstrip(")")


def headline_sentence(D):
    ex, hx, tw, n = [], [], [], 0
    for p in PRESETS:
        if p not in D.tuned:
            continue
        h = D.headline(p)
        n += 1
        ex.append(h["abyss"]["attainment"] - h["existing"]["attainment"])
        g = h["abyss"]["attainment"] - h["heuristic"]["attainment"]
        hx.append(f"level on {INLINE[p]} ({100 * g:+.1f} points)" if heur_verdict(D, p) == "level" and abs(g) > 0.005 else gap_phrase(g, INLINE[p]))
        if h["abyss"]["token_weighted_attainment"] - h["heuristic"]["token_weighted_attainment"] > 0.005:
            tw.append(INLINE[p])
    words = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four"}
    lead = (f"Abyss is ahead by {pts_(min(ex))} to {pts_(max(ex))} points" if min(ex) > 0 else f"the difference ranges from {100 * min(ex):+.0f} to {100 * max(ex):+.0f} points")
    return (f"Against the best existing router on each workload, {lead} at the reference rate. "
            f"The strongest alternative is the size-interval heuristic, which sends every prompt above a length cutoff to dedicated replicas: Abyss is {join(hx)}. "
            f"Level means the paired 95% interval over the {run_counts(D, True)[0]} held-out windows of each trace or {run_counts(D, True)[1]} held-out seeds of each synthetic workload includes zero. "
            f"The heuristic gives up on nearly every prompt above its cutoff; weighted by prompt tokens, Abyss is ahead of it on {words.get(len(tw), len(tw))} of {words.get(n, n)} workloads"
            + (f" ({join(tw)})." if 0 < len(tw) < n else "."))


def low_load_sentence(D):
    pig, heur, ex = [], [], []
    for p in PRESETS:
        if p not in D.main:
            continue
        pts = D.main[p]["points"]
        s = scales(pts)[0]
        pig.append(at(pts, "abyss", s)["attainment"])
        heur.append(at(pts, "sita", s)["attainment"])
        ex.append(best(pts, s, EXISTING + ["least-work"])["attainment"])
    s = scales(D.main[PRESETS[0]]["points"])[0]
    return (f"With spare capacity the fixed cutoff is a handicap. At {s:g}× the reference rate Abyss meets both objectives for {pct(min(pig), 0)} to {pct(max(pig), 0)} of requests, "
            f"the size-interval heuristic with default parameters for {pct(min(heur), 0)} to {pct(max(heur), 0)}, and the best other policy for {pct(min(ex), 0)} to {pct(max(ex), 0)}.")


def hybrid_rows(D, s):
    out = []
    for p in PRESETS:
        if p not in D.hybrid:
            continue
        pts = D.hybrid[p]["points"]
        tuned = D.choice(p, "sita") or "sita"
        pooled = tuned.replace("sita", "abyss-pool", 1)
        own = D.choice(p, "abyss-pool")
        out.append({"preset": p, "abyss": at(pts, "abyss", s), "pool": at(pts, "abyss-pool", s), "pool_tuned": at(pts, pooled, s),
                    "sita": at(pts, "sita", s), "sita_tuned": at(pts, tuned, s), "tuned": tuned,
                    "own": own, "pool_own": at(pts, own, s) if own else None})
    return out


# Abyss in pools with its own tuned cutoff against the tuned heuristic, held out.
def own_pool_rows(D):
    out = []
    for p in PRESETS:
        own, sita = D.choice(p, "abyss-pool"), D.choice(p, "sita")
        if p not in D.tuned or not own or not sita:
            continue
        for s in D.tuned[p]["scales"]:
            c = paired_ci(D, p, own, sita, s)
            if c:
                out.append({"preset": p, "scale": s, "own": own, "ci": c, "verdict": "ahead" if c[1] > 0 else "behind" if c[2] < 0 else "level"})
    return out


def own_pool_sentence(D):
    rows = own_pool_rows(D)
    if not rows:
        return ""
    n = {v: [r for r in rows if r["verdict"] == v] for v in ["ahead", "level", "behind"]}
    cut = join(sorted({f"{label(r['own']).split('(')[1].split(' cutoff')[0]} on {INLINE[r['preset']]}" for r in rows}))
    out = (f"Tuned on the same window as the baselines, Abyss in size pools picks its own cutoff ({cut}). On the held-out data it beats the tuned size-interval heuristic in "
           f"{len(n['ahead'])} of {len(rows)} combinations of workload and load, with a paired 95% interval above zero, ties in {len(n['level'])}")
    if n["behind"]:
        out += " and trails in " + str(len(n["behind"])) + " (" + join([f"{INLINE[r['preset']]} at {r['scale']:g}×, {100 * r['ci'][0]:+.1f} points" for r in n["behind"]]) + ")"
    return out + "."


def hybrid_summary(D):
    diffs, wins = [], []
    for s in scales(next(iter(D.hybrid.values()))["points"]):
        for r in hybrid_rows(D, s):
            pairs = [(r["pool"], r["sita"])]
            if (r["pool_tuned"]["attainment"], r["sita_tuned"]["attainment"]) != (r["pool"]["attainment"], r["sita"]["attainment"]):
                pairs.append((r["pool_tuned"], r["sita_tuned"]))
            diffs += [a["attainment"] - b["attainment"] for a, b in pairs]
    for r in hybrid_rows(D, 1):
        top = max([r["abyss"], r["sita"], r["sita_tuned"]], key=lambda x: x["attainment"])
        wins.append((r["preset"], r["pool_tuned"]["attainment"] - top["attainment"], top["policy"]))
    drop = None
    for p in D.hybrid:
        t = D.tuned.get(p)
        ch = next((c for c in t["choices"] if c["family"] == "sita"), None) if t else None
        if not ch:
            continue
        held = [x["attainment"] for x in t["evaluation"]["points"] if x["policy"] == ch["best"]]
        d = (p, ch["tuning_attainment"], sum(held) / len(held))
        if drop is None or d[1] - d[2] > drop[1] - drop[2]:
            drop = d
    return {"diffs": diffs, "wins": wins, "drop": drop}


def hybrid_sentence(D):
    if not D.hybrid:
        return ""
    h = hybrid_summary(D)
    d = h["diffs"]
    ahead = [p for p, g, _ in h["wins"] if g > 0.005]
    lead = {}
    for p, g, t in h["wins"]:
        if g < -0.005:
            lead.setdefault(t, []).append(INLINE[p])
    behind = [f"{phrase(t) if t != 'abyss' else 'plain Abyss'} on {join(ps)}" for t, ps in lead.items()]
    if min(d) > -0.005:
        out = f"With the same cutoff and pools, pricing inside the pools matches or beats least work inside the pools in all {len(d)} distinct held-out comparisons, by up to {100 * max(d):.1f} points. "
    else:
        out = f"With the same cutoff and pools, pricing inside the pools differs from least work inside the pools by {100 * min(d):+.1f} to {100 * max(d):+.1f} points across {len(d)} distinct held-out comparisons. "
    out += f"With the cutoff tuned for the size-interval heuristic, the combination leads every other policy at the reference rate on {join([INLINE[x] for x in ahead]) or 'no workload'}"
    if behind:
        out += f" and trails {join(behind)}"
    p, tune, held = h["drop"]
    return (out + f". The cutoff remains the weak point: the size-interval setting tuned on one window of {INLINE[p]} meets both objectives for {pct(tune, 0)} of requests there "
            f"and for {pct(held, 0)} on the held-out windows. " + own_pool_sentence(D)).rstrip()


def md_hybrid(D):
    out = ["| Workload | Load | Abyss | Abyss in pools, default | Abyss in pools, heuristic's tuned cutoff | Abyss in pools, own tuned cutoff | Size-interval, default | Size-interval, tuned |", "|---|---|---|---|---|---|---|---|"]
    for s in scales(next(iter(D.hybrid.values()))["points"]):
        for r in hybrid_rows(D, s):
            vals = [r["abyss"], r["pool"], r["pool_tuned"], r["pool_own"], r["sita"], r["sita_tuned"]]
            top = max(v["attainment"] for v in vals if v)
            cells = ["" if not v else f"**{pct(v['attainment'])}**" if abs(v["attainment"] - top) < 1e-12 else pct(v["attainment"]) for v in vals]
            out.append(f"| {SHORT[r['preset']]} | {s:g}× | " + " | ".join(cells) + " |")
    return "\n".join(out)


def disagg_rows(D, s):
    out = []
    for p in PRESETS:
        if p not in D.disagg:
            continue
        d = D.disagg[p]
        pts = d["points"]
        sita = D.choice(p, "sita") or "sita"
        tuned = D.choice(p, "disagg") or "disagg"
        kv = D.choice(p, "disagg-kv") or "disagg-kv"
        n = len(d["fleet"])
        out.append({"preset": p, "abyss": at(pts, "abyss", s), "pool_tuned": at(pts, sita.replace("sita", "abyss-pool", 1), s), "sita_tuned": at(pts, sita, s),
                    "disagg": at(pts, "disagg", s), "disagg_tuned": at(pts, tuned, s), "tuned": tuned, "n": n,
                    "p": int(tuned.split(":")[1]) if ":" in tuned else max(1, round(n / 2)), "p_default": max(1, round(n / 2)),
                    "kv": at(pts, kv, s), "kv_spec": kv_text(kv, n)})
    return out


def kv_text(spec, n):
    p, w = spec.split(":")[1].split(",") if ":" in spec else (max(1, round(n / 2)), 1)
    return f"{int(float(p))} of {n}, w = {float(w):g}"


def has_kv(D):
    return any(r["kv"] for s in scales(next(iter(D.disagg.values()))["points"]) for r in disagg_rows(D, s)) if D.disagg else False


def kv_sentence(D):
    if not has_kv(D):
        return ""
    rows = [r for r in disagg_rows(D, 1) if r["kv"]]
    gains = [r["kv"]["attainment"] - max(r["disagg"]["attainment"], r["disagg_tuned"]["attainment"]) for r in rows]
    gaps = [r["abyss"]["attainment"] - r["kv"]["attainment"] for r in rows]
    return (f"At the reference rate, routing prefills by cache match and load changes attainment by {100 * min(gains):+.0f} to {100 * max(gains):+.0f} points against the better plain split, "
            f"and Abyss's difference from the cache-aware split ranges from {100 * min(gaps):+.0f} to {100 * max(gaps):+.0f} points.")


def disagg_split(d, policy, s, stage, q):
    xs = [r["result"]["summary"]["ttft_split"][stage][q] for r in d["runs"]
          if r["policy"] == policy and abs(r["scale"] - s) < 1e-9 and r.get("result") and r["result"]["summary"].get("ttft_split")]
    return sum(xs) / len(xs) if xs else None


def disagg_sentence(D):
    if not D.disagg:
        return ""
    ss = scales(next(iter(D.disagg.values()))["points"])
    ref = min(ss, key=lambda s: abs(s - 1))
    low = min(ss)
    wins = []
    for s in ss:
        for r in disagg_rows(D, s):
            dis = max(r["disagg"]["attainment"], r["disagg_tuned"]["attainment"])
            other = max(r["abyss"], r["pool_tuned"], r["sita_tuned"], key=lambda x: x["attainment"])
            if dis > other["attainment"] + 0.005:
                wins.append(f"{INLINE[r['preset']]} at {s:g}× load")
    rows = disagg_rows(D, ref)
    dis = [max(r["disagg"]["attainment"], r["disagg_tuned"]["attainment"]) for r in rows]
    ab = [r["abyss"]["attainment"] for r in rows]
    lows = [(max(r["disagg"]["attainment"], r["disagg_tuned"]["attainment"]), r["preset"]) for r in disagg_rows(D, low)]
    top, top_p = max(lows)
    out = (f"At the reference rate, the better of the default and tuned split meets both objectives for {pct(min(dis))} to {pct(max(dis))} of requests, "
           f"against {pct(min(ab))} to {pct(max(ab))} for Abyss. At {low:g}× load it reaches at most {pct(top)}, on {INLINE[top_p]}. ")
    out += f"Disaggregation leads on {join(wins)}. " if wins else "Disaggregation leads on no workload at either load. "
    pre = [disagg_split(D.disagg[r["preset"]], r["tuned"], ref, "prefill", "p50") for r in rows]
    tr = [disagg_split(D.disagg[r["preset"]], r["tuned"], ref, "kv_transfer", "p50") for r in rows]
    tos = [r["disagg_tuned"]["timed_out"] for r in rows]
    if all(x is not None for x in pre + tr):
        out += (f"With the tuned split at the reference rate, {pct(min(tos), 0)} to {pct(max(tos), 0)} of requests are abandoned before their first token. "
                f"Among completed requests, most of the time to first token passes before prefill completes: the median time from arrival to the end of prefill is {sec(min(pre))} to {sec(max(pre))} across workloads, "
                f"while the median KV transfer takes {sec(min(tr))} to {sec(max(tr))}.")
    if D.transfer:
        vals = [at(D.transfer[g]["points"], next(iter(D.transfer.values()))["points"][0]["policy"], 1)["attainment"] for g, _ in TRANSFER if g in D.transfer]
        out += (f" On {INLINE['conversation-70b']}, the tuned split meets both objectives for {join([pct(v) for v in vals])} of requests at "
                f"{join([g for g, _ in TRANSFER if g in D.transfer])} GB/s per GPU, so transfer bandwidth changes attainment by {'less than one point' if max(vals) - min(vals) < 0.01 else pts_(max(vals) - min(vals)) + ' points or less'}.")
    return out


def md_disagg(D):
    kv = has_kv(D)
    out = ["| Workload | Load | Abyss | Abyss in pools, tuned cutoff | Size-interval, tuned | Disaggregated, half prefill | Disaggregated, tuned | Prefill replicas, tuned |"
           + (" Disaggregated, cache-aware, tuned | Cache-aware setting |" if kv else ""), "|---|---|---|---|---|---|---|---|" + ("---|---|" if kv else "")]
    for s in scales(next(iter(D.disagg.values()))["points"]):
        for r in disagg_rows(D, s):
            vals = [r["abyss"], r["pool_tuned"], r["sita_tuned"], r["disagg"], r["disagg_tuned"]] + ([r["kv"]] if kv and r["kv"] else [])
            top = max(v["attainment"] for v in vals)
            cells = [f"**{pct(v['attainment'])}**" if abs(v["attainment"] - top) < 1e-12 else pct(v["attainment"]) for v in vals]
            row = f"| {SHORT[r['preset']]} | {s:g}× | " + " | ".join(cells[:5]) + f" | {r['p']} of {r['n']} |"
            if kv:
                row += f" {cells[5]} | {r['kv_spec']} |" if r["kv"] else " n/a | n/a |"
            out.append(row)
    return "\n".join(out)


KV_INTRO = ("The cache-aware variant keeps the same prefill pool, KV transfer and decode routing, but places each prefill with the Dynamo KV router's cost restricted to the prefill pool: "
            "w times the blocks the replica would have to prefill plus the blocks active on it. The pool size and w were tuned together on the tuning window, over every split from 1 to n - 1 and w in 1, 2, 4, 8, 16, 32 and 64.")


def md_transfer(D):
    out = ["| KV transfer bandwidth per GPU | Represents | Attainment | Median TTFT | Median KV transfer |", "|---|---|---|---|---|"]
    for g, what in TRANSFER:
        if g not in D.transfer:
            continue
        d = D.transfer[g]
        pt = d["points"][0]
        out.append(f"| {g} GB/s | {what} | {pct(pt['attainment'])} | {sec(pt['ttft_p50'])} | {sec(disagg_split(d, pt['policy'], pt['scale'], 'kv_transfer', 'p50'))} |")
    return "\n".join(out)


def md_stages(D):
    ss = scales(next(iter(D.disagg.values()))["points"])
    ref = min(ss, key=lambda s: abs(s - 1))
    out = ["| Workload | Prefill replicas | Abandoned | " + " | ".join(f"{name}, median | {name}, p90" for _, name in STAGES) + " |", "|---|---|---|" + "---|" * (2 * len(STAGES))]
    for r in disagg_rows(D, ref):
        d = D.disagg[r["preset"]]
        cells = []
        for k, _ in STAGES:
            for q in ["p50", "p90"]:
                v = disagg_split(d, r["tuned"], ref, k, q)
                cells.append(sec(v) if v is not None else "")
        out.append(f"| {SHORT[r['preset']]} | {r['p']} of {r['n']} | {pct(r['disagg_tuned']['timed_out'])} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def capacity_rows(D, target):
    out = []
    for p in PRESETS:
        if p not in D.main:
            continue
        pts = D.main[p]["points"]
        pig = capacity(pts, "abyss", target)
        others = [(capacity(pts, pol, target), pol) for pol in BASELINES + ["abyss-selfish"] if at(pts, pol, scales(pts)[0])]
        top = max(others, key=lambda x: cap_value(x[0]))
        out.append((p, pig, top))
    return out


def capacity_sentence(D):
    parts = []
    for p, pig, (c, pol) in capacity_rows(D, TARGETS[0]):
        parts.append(f"{cap_text(pig)} against {cap_text(c)} for {phrase(pol)} on {INLINE[p]}")
    return (f"Measured as the highest load at which at least {pct(TARGETS[0], 0)} of requests meet both objectives, Abyss sustains {'; '.join(parts)}. "
            "Loads are multiples of the reference rate, interpolated between the tested levels.")


def sensitivity_sentence(D):
    if not D.sens:
        return ""
    ex, hx = [], []
    for p in SENS_PRESETS:
        if p not in D.sens:
            continue
        for k, _ in SENSITIVITY:
            if k not in D.sens[p]:
                continue
            pig, _, e, h = D.sens_row(p, k, 1)
            ex.append(pig["attainment"] - e["attainment"])
            hx.append(pig["attainment"] - h["attainment"])
    return (f"The comparison depends on the latency objectives. Across {['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven'][len(SENSITIVITY)]} variants of the objectives on the two production traces at the reference rate, "
            f"Abyss's difference from the best existing router ranges from {100 * min(ex):+.0f} to {100 * max(ex):+.0f} points, and from the best size-interval setting "
            f"from {100 * min(hx):+.0f} to {100 * max(hx):+.0f} points.")


def ttft_scale_sentence(D):
    if not D.ttft:
        return ""
    diffs, change = [], []
    for p in PRESETS:
        for m in D.ttft.get(p, {}):
            pig, _, _, h = D.ttft_row(p, m, 1)
            diffs.append(pig["attainment"] - h["attainment"])
        ms = sorted(D.ttft.get(p, {}))
        if len(ms) > 1:
            a, b = D.ttft_row(p, ms[0], 1)[0], D.ttft_row(p, ms[-1], 1)[0]
            change.append((abs(b["attainment"] - a["attainment"]), p, ms[0], ms[-1], a, b))
    if not diffs:
        return ""
    out = (f"With the TTFT objective multiplied by up to {max(m for v in D.ttft.values() for m in v)} on {'all four workloads' if len(D.ttft) == 4 else f'{len(D.ttft)} workloads'}, "
           f"Abyss's difference from the best size-interval or least-work setting at the reference rate ranges from {100 * min(diffs):+.0f} to {100 * max(diffs):+.0f} points.")
    if change:
        _, p, m0, m1, a, b = max(change, key=lambda x: x[0])
        out += f" Its attainment changes most on {INLINE[p]}, from {pct(a['attainment'])} at {m0}× the TTFT objective to {pct(b['attainment'])} at {m1}×."
    return out


def objective_gap_sentence(D):
    parts = []
    for p in PRESETS:
        ds = [a["attainment"] - h["attainment"] for a, _, _, h in (D.ttft_row(p, m, 1) for m in D.ttft.get(p, {}))]
        if ds:
            parts.append(f"{round(100 * min(ds), 1) + 0.0:+.1f} to {round(100 * max(ds), 1) + 0.0:+.1f} on {INLINE[p]}")
    return f"Across these factors the difference is {join(parts)}." if parts else ""


CAP_TEXT = ("Abyss's cache cost is divided by the mean TTFT objective, capped at 1.75 s. Without the cap, a looser TTFT objective made evictions look cheap, and the recomputed prefills stalled decoding. "
            "The cap is a constant chosen on the coding agent sessions, so the results there with looser objectives are not held out.")
PLATFORM = ("The committed simulator results come from one machine (AMD Ryzen 3 3250U, Windows 11, Go 1.27.0 windows/amd64). On arm64 Macs, floating-point differences change attainment by up to about 1 point, "
            "so we read margins of about 1 point as ties.")


def predictor_sentence(D):
    rows = [[at(D.tuned[p]["evaluation"]["points"], q, 1) for q in ("abyss", "abyss-selfish")] for p in PRESETS if p in D.tuned]
    rows = [r for r in rows if all(r)]
    if not rows:
        return ""
    span = lambda i, k: f"{pct(min(r[i][k] for r in rows), 0)} to {pct(max(r[i][k] for r in rows), 0)}"
    return ("The llm-d predicted-latency baseline uses Abyss's replica twin in place of llm-d's XGBoost model, which trains on live traffic, so it tests llm-d's decision rule with our predictor. "
            f"The selfish twin shows that a good predictor alone does not close the gap: it uses the same twin as Abyss, with a median TTFT prediction error of {span(1, 'pred_error_p50')} (Abyss: {span(0, 'pred_error_p50')}), "
            f"yet on the held-out data at the reference rate it meets both objectives for {span(1, 'attainment')} of requests against {span(0, 'attainment')} for Abyss. "
            "Abyss and the selfish twin differ only in the decision rule. We have not measured llm-d's own predictor.")


def mismatch_sentence(D):
    rows = [(k, D.robust[k]["points"]) for k in MISMATCH if k in D.robust]
    if not rows:
        return ""
    pv = [at(pts, "abyss", 1)["attainment"] for _, pts in rows]
    err = [at(pts, "abyss", 1)["pred_error_p50"] for _, pts in rows]
    hx = [at(pts, "abyss", 1)["attainment"] - D.robust_heuristic(pts, 1)["attainment"] for _, pts in rows]
    base = at(D.main["conversation-70b"]["points"], "abyss", 1)
    return (f"Abyss's replica model is the same code as the simulated servers. When the servers' real prefill or decode speed departs from the model in ways a single speed factor cannot absorb, "
            f"Abyss's attainment on the conversation trace at the reference rate ranges from {pct(min(pv))} to {pct(max(pv))} ({pct(base['attainment'])} with an exact model), "
            f"its median TTFT prediction error stays between {pct(min(err), 0)} and {pct(max(err), 0)}, and its difference from the size-interval heuristic ranges from "
            f"{signed(min(hx))} to {signed(max(hx))} points.")


def signed(v, d=0):
    v = round(100 * v, d)
    return f"{v:+.{d}f}" if v else f"{0:.{d}f}"


def struct_rows(D):
    return [(k, name, short, D.struct[k]["points"]) for k, name, short in STRUCTURAL if k in D.struct]


def struct_other(D, pts, s):
    return max(best(pts, s, EXISTING), D.robust_heuristic(pts, s), key=lambda x: x["attainment"])


def structural_sentence(D):
    rows = struct_rows(D)
    if not rows:
        return ""
    base = D.main["conversation-70b"]["points"]
    ss = [0.75, 1]
    dv = [at(pts, "abyss", s)["attainment"] - at(base, "abyss", s)["attainment"] for *_, pts in rows for s in ss]
    lost = [(short, s) for _, _, short, pts in rows for s in ss if at(pts, "abyss", s)["attainment"] < struct_other(D, pts, s)["attainment"]]
    ttft = [(at(pts, "abyss", 1)["pred_error_p50"], short) for _, _, short, pts in rows]
    tpot = [(at(pts, "abyss", 1)["tpot_pred_error_p50"], short) for _, _, short, pts in rows]
    b = at(base, "abyss", 1)
    out = (f"Against the exact model ({pct(at(base, 'abyss', 0.75)['attainment'])} at 0.75× and {pct(b['attainment'])} at 1×), the five structural differences change Abyss's attainment by "
           f"{signed(min(dv), 1)} to {signed(max(dv), 1)} points. Abyss stays ahead of the best existing router and the best heuristic in {len(rows) * len(ss) - len(lost)} of {len(rows) * len(ss)} cases")
    out += f"; it falls behind with {join([f'{short} at {s:g}×' for short, s in lost])}. " if lost else ". "
    hi, hi_name = max(ttft)
    lo_p, lo_p_name = min(tpot)
    out += (f"At the reference rate, Abyss's median TTFT prediction error is {pct(b['pred_error_p50'], 0)} with the exact model and {pct(min(ttft)[0], 0)} to {pct(hi, 0)} here, highest with {hi_name}. "
            f"Its median TPOT prediction error is {pct(b['tpot_pred_error_p50'], 0)} with the exact model and lowest with {lo_p_name}, at {pct(lo_p, 0)}.")
    return out


STRUCT_TEXT = ("The structural rows keep Abyss's model unchanged and change only the replicas. The hidden step budget runs them with 2048 tokens and 128 sequences per step while Abyss assumes 8192 and 256. "
               "Without mixing, a step is prefill-only while any prompt waits or is prefilling and decode-only otherwise, as vLLM scheduled before chunked prefill. "
               "Additive step time adds compute and memory time where the model takes the larger of the two. Graph padding rounds a decode-only batch up to 1, 2, 4 or a multiple of 8 tokens up to 512, "
               "a simplified version of vLLM's default CUDA graph capture sizes. The robustness figure omits these rows.")


def calibration_sentence(D):
    c = D.calib
    if not c:
        return ""
    return f"Against an emulated server configured 30% slower than its model, calibration reduced the median timing error from {pct(c['default_median_abs_rel_error'], 0)} to {pct(c['median_abs_rel_error'])}."


def gpu_name(g):
    return g["meta"].get("gpu", "unknown").replace("NVIDIA ", "").split()[0]


def gpu_rows(D):
    rows = []
    for d, g in D.gpu.items():
        for s, v in sorted(g["summary"].items(), key=lambda kv: float(kv[0])):
            rows += sorted(({"run": d, "gpu": gpu_name(g), "scale": float(s), **r, "file": r["policy"], "policy": gpu_spec(r["policy"])} for r in v["runs"]), key=lambda r: r["policy"] != "abyss")
    return rows


# Run files name tuned policies like sita_24576_1.
def gpu_spec(name):
    return re.sub(r"^([a-z-]+)_(\d+)_(\d+)$", r"\1:\2,\3", name)


def gpu_phrase(p):
    return phrase(p) if ":" not in p else "the tuned " + PHRASE.get(family(p), family(p)).removeprefix("the ") + f" ({int(p.split(':')[1].split(',')[0]) // 1024}k cutoff)"


def gpu_error(rows):
    ab = [abs(r["attainment"] - r["sim"]) for r in rows if r["policy"] == "abyss"]
    w = max(rows, key=lambda r: abs(r["attainment"] - r["sim"]))
    groups = {(r["run"], r["scale"]) for r in rows}
    order = all(sorted((r for r in rows if (r["run"], r["scale"]) == k), key=lambda r: -r["attainment"]) == sorted((r for r in rows if (r["run"], r["scale"]) == k), key=lambda r: -r["sim"]) for k in groups)
    return max(ab) if ab else 0, w, order


def gpu_setup(D):
    g = next(iter(D.gpu.values()))
    gw, m = g["gateway"], g["meta"]
    slo = gw["slo"]
    model = MODEL_NAMES.get(m.get("model", gw["backends"][0]["model"]), gw["backends"][0]["model"])
    trace = TRACE_NAMES.get(m.get("preset", ""), "a production trace")
    gpus = join(sorted({f"{len(x['gateway']['backends'])} {gpu_name(x)} GPUs" for x in D.gpu.values()}))
    return (f"{model} on vLLM on {gpus}, one server per GPU, replaying one window of {trace} through the Abyss gateway. "
            f"Objectives: TTFT within {slo['ttft_base_s']:g} s plus {slo['ttft_per_ktok_s']:g} s per 1k prompt tokens and TPOT within {1000 * slo['tpot_s']:.0f} ms. "
            "The servers restart before every policy so each starts with an empty prefix cache. The simulated attainment comes from `abyss bench` on the same requests, servers and objectives, with each server's model calibrated on that server.")


def gpu_sentence(D):
    rows = gpu_rows(D)
    if not rows:
        return ""
    clauses = []
    for d in D.gpu:
        here = [r for r in rows if r["run"] == d]
        mine = [r for r in here if r["policy"] == "abyss"]
        others = list(dict.fromkeys(r["policy"] for r in here if r["policy"] != "abyss"))
        if mine and others:
            vs = [join([pct(r["attainment"]) for r in here if r["policy"] == p]) + " for " + gpu_phrase(p) for p in others]
            own = [f"{pct(r['attainment'])}{' of requests' if i == 0 else ''} at {r['scale']:g}×" for i, r in enumerate(mine)]
            clauses.append(join(own) + ", against " + join(vs))
    diffs = [abs(r["attainment"] - r["sim"]) for r in rows]
    ab = [r["attainment"] - r["sim"] for r in rows if r["policy"] == "abyss"]
    ot = [r["attainment"] - r["sim"] for r in rows if r["policy"] != "abyss"]
    errs = [r["ttft_pred_error"] for r in rows if r["policy"] == "abyss"]
    fits = [c["median_abs_rel_error"] for g in D.gpu.values() for c in g["calib"]]
    nth = ["", "; in a second launch, for ", "; in a third launch, for ", "; in a fourth launch, for "]
    out = ("On real GPUs, Abyss met both objectives for " + "".join(nth[i] + c for i, c in enumerate(clauses)) + ". "
           f"The simulator's attainment differed from the measurement by {100 * sum(diffs) / len(diffs):.1f} points on average and by at most {100 * gpu_error(rows)[0]:.1f} for Abyss. "
           f"The largest difference was {100 * abs(gpu_error(rows)[1]['attainment'] - gpu_error(rows)[1]['sim']):.1f} points, for {gpu_phrase(gpu_error(rows)[1]['policy'])} at {gpu_error(rows)[1]['scale']:g}×"
           + (", and the simulator ranked the policies in the measured order at every load." if gpu_error(rows)[2] else "."))
    if ab and ot and min(ab) >= 0 and max(ot) <= 0:
        out += " It underestimated Abyss and overestimated every other policy, so it did not inflate Abyss's lead."
    if fits:
        out += f" Calibration fitted each server's step times with a median error of {pct(min(fits))} to {pct(max(fits))}"
        out += f", and Abyss's median TTFT prediction error was {pct(min(errs), 0)} to {pct(max(errs), 0)}." if errs else "."
    return out


def gpu_requests(D, d, policy, scale):
    path = os.path.join(RES, d, "runs", f"{policy}_x{scale:g}.requests.jsonl")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def gpu_servers(R, slo):
    out = {}
    for b in sorted({r["backend"] for r in R}):
        S = [r for r in R if r["backend"] == b]
        done = [r for r in S if r["ok"] and r["tpot"]]
        out[b] = {"n": len(S), "prompt": statistics.median(r["input"] for r in S), "good": sum(r["good"] for r in S) / len(S),
                  "tpot": statistics.median(r["tpot"] for r in done) if done else 0, "long": sum(r["input"] > 16384 for r in S)}
    return out


def gpu_servers_sentence(D):
    rows = gpu_rows(D)
    if not rows:
        return ""
    d, top = rows[0]["run"], max(r["scale"] for r in rows if r["run"] == rows[0]["run"])
    slo = D.gpu[d]["gateway"]["slo"]
    parts = []
    for pol in dict.fromkeys(r["policy"] for r in rows if r["run"] == d and r["scale"] == top):
        R = gpu_requests(D, d, next(r["file"] for r in rows if r["policy"] == pol), top)
        if not R:
            continue
        sv = gpu_servers(R, slo)
        big = max(sv, key=lambda b: sv[b]["prompt"])
        rest = [v for b, v in sv.items() if b != big]
        nlong = sum(v["long"] for v in sv.values())
        tmiss = sum(1 for r in R if r["ok"] and r["output"] > 1 and r["tpot"] > slo["tpot_s"])
        if pol == "abyss" and sv[big]["prompt"] > 2 * max(v["prompt"] for v in rest):
            parts.append(f"Abyss sent the longest prompts to one server (median prompt {sv[big]['prompt']:,.0f} tokens against {min(v['prompt'] for v in rest):,.0f} to {max(v['prompt'] for v in rest):,.0f} on the others). "
                         f"That server met both objectives for {pct(sv[big]['good'], 0)} of its {sv[big]['n']} requests, while the other three met them for {pct(min(v['good'] for v in rest), 0)} to {pct(max(v['good'] for v in rest), 0)} with a median TPOT of {1000 * min(v['tpot'] for v in rest):.0f} to {1000 * max(v['tpot'] for v in rest):.0f} ms.")
        elif pol != "abyss":
            sh = [v["long"] / nlong for v in sv.values()]
            parts.append(f"With {gpu_phrase(pol)}, each of the {len(sv)} servers received {pct(min(sh), 0)} to {pct(max(sh), 0)} of the prompts over 16k tokens; "
                         f"every server's median TPOT rose to {1000 * min(v['tpot'] for v in sv.values()):.0f} to {1000 * max(v['tpot'] for v in sv.values()):.0f} ms against the {1000 * slo['tpot_s']:.0f} ms objective, and {tmiss:,} of {len(R):,} requests missed it.")
    return (f"The per-request logs at {top:g}× show where the difference comes from. " + " ".join(parts)) if parts else ""


def gpu_hardware_note(D):
    notes = []
    for g in D.gpu.values():
        hw = {b["hardware"] for b in g["gateway"]["backends"]}
        capped = any(c["efficiency"]["bandwidth"] > 0.999 for c in g["calib"])
        name = gpu_name(g)
        if capped and name.lower() not in hw:
            same = [x for x in D.gpu.values() if gpu_name(x) == name]
            nth = ["first", "second", "third"][same.index(g)] + " " if len(same) > 1 else ""
            notes.append(f"The {nth}{name} run started from the {join(sorted(h.upper() for h in hw))} performance model, so calibration had to absorb the faster GPU and the fitted memory-bandwidth efficiency reached its upper bound of 1.")
    return " ".join(notes)


def gpu_names(D):
    return join(sorted({gpu_name(g) for g in D.gpu.values()}))


def gpu_limit(D):
    if not D.gpu:
        return "Simulation: the main results come from a simulator. The engine model follows vLLM V1 scheduling and the step-time model uses published accelerator specifications with assumed efficiencies, but it has not been validated against real GPUs. `scripts/gpu/` contains the procedure to do so."
    rows = gpu_rows(D)
    n = len({r["policy"] for r in rows})
    ab, w, _ = gpu_error(rows)
    return (f"Simulation: the main results come from a simulator. Four-GPU {gpu_names(D)} runs of one model check it with {n} {'policy' if n == 1 else 'policies'} at {len({r['scale'] for r in rows})} loads on one trace window, "
            f"where Abyss's simulated attainment was within {100 * ab:.1f} points of the measurement and the largest difference was {100 * abs(w['attainment'] - w['sim']):.1f} points, for {gpu_phrase(w['policy'])} at {w['scale']:g}×. Larger models, larger fleets and the other workloads have not been run on GPUs.")


def md_gpu(D):
    rows = ["| GPU | Load | Policy | Measured | Simulated | Difference | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | Abandoned | Failed |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in gpu_rows(D):
        rows.append(f"| {r['gpu']} | {r['scale']:g}× | {label(r['policy'])} | {pct(r['attainment'])} | {pct(r['sim'])} | {100 * (r['attainment'] - r['sim']):+.1f} | {sec(r['ttft_p50'])} | {sec(r['ttft_p99'])} | "
                    f"{1000 * r['tpot_p50']:.1f} ms | {1000 * r['tpot_p99']:.0f} ms | {r['abandoned']} of {r['requests']:,} | {r['failed']} |")
    return "\n".join(rows)


def structural_limit(D):
    rows = struct_rows(D)
    if not rows:
        return "Abyss's twin and the simulated replicas share code, so structural differences between the twin and a real engine are not represented."
    base = D.main["conversation-70b"]["points"]
    dv = [at(pts, "abyss", s)["attainment"] - at(base, "abyss", s)["attainment"] for *_, pts in rows for s in [0.75, 1]]
    return ("Abyss's twin and the simulated replicas share code. On the conversation trace we tested five structural differences on the replicas only: "
            "a step budget and sequence limit the router does not know, steps that never mix prefill and decode, compute and memory time that add instead of overlapping, "
            f"decode batches padded to CUDA graph sizes, and no mixing combined with additive time. They change Abyss's attainment by {signed(min(dv), 1)} to {signed(max(dv), 1)} points. "
            "Other differences from a real engine, such as speculative decoding or asynchronous scheduling, remain untested.")


def update_readme(D):
    path = os.path.join(ROOT, "README.md")
    s = open(path, encoding="utf-8").read()
    blocks = {
        "results-table": "\n" + headline_table(D) + "\n",
        "headline": headline_sentence(D),
        "low-load": low_load_sentence(D),
        "capacity": capacity_sentence(D),
        "sensitivity": " ".join(x for x in [sensitivity_sentence(D), ttft_scale_sentence(D)] if x),
        "mismatch": mismatch_sentence(D),
        "structural": structural_limit(D),
        "calibration": calibration_sentence(D),
        "source": "The main results come from that simulator, and a run on real GPUs checks it against measurements." if D.gpu else "All reported results come from that simulator.",
        "gpu": gpu_sentence(D),
        "gpu-limit": gpu_limit(D).removeprefix("Simulation: ").replace("the main results come", "The main results come"),
        "ablation": ablation_sentence(D),
        "roles": roles_sentence(D),
        "fairness": fairness_sentence(D),
        "hybrid": hybrid_sentence(D),
    }
    for key, text in blocks.items():
        pat = r"<!-- " + key + r" -->.*?<!-- /" + key + r" -->"
        if not re.search(pat, s, flags=re.S):
            raise SystemExit(f"README is missing the {key} marker")
        s = re.sub(pat, lambda _: "<!-- " + key + " -->" + text + "<!-- /" + key + " -->", s, flags=re.S)
    open(path, "w", encoding="utf-8", newline="\n").write(s)


def ablation_sentence(D):
    a = D.abl.get("conversation-70b")
    if not a:
        return ""
    pts = a["points"]
    full, noint = at(pts, "abyss", 1), at(pts, "abyss-no-interference", 1)
    return f"The second cost does most of the work: removing it drops Abyss from {pct(full['attainment'])} to {pct(noint['attainment'])} on the conversation trace."


def role_shares(D, policy="abyss"):
    r = D.run("conversation-70b", policy, native(D.main["conversation-70b"]["points"]))
    reps = r["summary"]["replicas"]
    pf = sum(x["prefill_tokens"] for x in reps)
    dc = sum(x["decode_tokens"] for x in reps)
    shares = [(x["prefill_tokens"] / pf, x["decode_tokens"] / dc) for x in reps]
    return max(shares, key=lambda t: t[0] - t[1])


def roles_sentence(D):
    p, d = role_shares(D)
    return (f"Abyss ends up giving replicas different jobs without being told to. In the first conversation window at the reference rate, one replica "
            f"handles {pct(p, 0)} of the prompt processing but only {pct(d, 0)} of the token generation, so the others can stream responses with fewer interruptions. "
            "The size-interval heuristic imposes a similar split by rule.")


def fairness_sentence(D):
    s = native(D.main["conversation-70b"]["points"])
    r = D.run("conversation-70b", "abyss", s)
    buckets = r["summary"]["length_attainment"]
    total = sum(b["requests"] for b in buckets)
    longest = buckets[-1]
    others = []
    for pol in BASELINES + ["abyss-selfish"]:
        x = D.run("conversation-70b", pol, s)
        if x:
            others.append((x["summary"]["length_attainment"][-1]["attainment"], pol))
    top = max(others)
    return (f"The trade-off is that the longest prompts (over 64k tokens, {pct(longest['requests'] / total, 0)} of the conversation trace) meet their targets "
            f"{pct(longest['attainment'], 0)} of the time under Abyss at the reference rate, against {pct(top[0], 0)} for {phrase(top[1])}.")


def md_main_tables(D):
    out = []
    for p in PRESETS:
        if p not in D.main:
            continue
        d = D.main[p]
        pts = d["points"]
        sc = scales(pts)
        out.append(f"### {TITLES[p]}\n")
        out.append(f"Share of requests meeting both latency targets, mean ± standard deviation over {num(d['seeds'])} runs, default parameters for every baseline.\n")
        out.append("| Policy | " + " | ".join(f"{s:g}× ({at(pts, 'abyss', s)['rate']:.2f} req/s)" for s in sc) + " |")
        out.append("|---|" + "---|" * len(sc))
        for pol in ORDER:
            if not at(pts, pol, sc[0]):
                continue
            cells = []
            for s in sc:
                x = at(pts, pol, s)
                v = f"{pct(x['attainment'])} ± {100 * x['attainment_sd']:.1f}" if x else ""
                cells.append(f"**{v}**" if pol == "abyss" else v)
            out.append(f"| {LABELS[pol]} | " + " | ".join(cells) + " |")
        s = native(pts)
        out.append(f"\nAt {s:g}× the reference rate:\n")
        out.append("| Policy | Goodput (req/s) | Token-weighted attainment | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | Cache hit rate | Abandoned | $ per M good tokens |")
        out.append("|---|---|---|---|---|---|---|---|---|---|")
        for pol in ORDER:
            x = at(pts, pol, s)
            if not x:
                continue
            cost = f"{x['usd_per_m_good_tokens']:.2f}" if 0 < x["usd_per_m_good_tokens"] < 1e5 else "n/a"
            out.append(f"| {LABELS[pol]} | {x['goodput']:.2f} | {pct(x.get('token_weighted_attainment', 0))} | {sec(x['ttft_p50'])} | {sec(x['ttft_p99'])} | {sec(x['tpot_p50'])} | {sec(x['tpot_p99'])} | {pct(x['hit_rate'])} | {pct(x['timed_out'])} | {cost} |")
        out.append("")
    return "\n".join(out)


def md_capacity(D):
    out = ["| Workload | Policy | " + " | ".join(f"Load at {pct(t, 0)} attainment" for t in TARGETS) + " |", "|---|---|" + "---|" * len(TARGETS)]
    for p in PRESETS:
        if p not in D.main:
            continue
        pts = D.main[p]["points"]
        for pol in ["abyss", "abyss-selfish", "llm-d-predicted", "llm-d", "dynamo", "preble", "sita", "least-work", "round-robin"]:
            if not at(pts, pol, scales(pts)[0]):
                continue
            cells = [cap_text(capacity(pts, pol, t)) for t in TARGETS]
            name = f"**{LABELS[pol]}**" if pol == "abyss" else LABELS[pol]
            out.append(f"| {SHORT[p]} | {name} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def md_tuned(D):
    out = []
    for p in PRESETS:
        if p not in D.tuned:
            continue
        t = D.tuned[p]
        out.append(f"#### {TITLES[p]}\n")
        out.append("Parameters chosen on the tuning window: " + ", ".join(f"{c['family']} `{c['best']}`" for c in t["choices"]) + ".\n")
        out.append("| Load | Abyss | Selfish twin | Best production router | Best research baseline | Size-interval or least work | Abyss, token-weighted | Heuristic, token-weighted |")
        out.append("|---|---|---|---|---|---|---|---|")
        for r in D.tuned_rows(p):
            g = r["abyss"]
            top = max(x["attainment"] for x in [g, r["selfish"], r["prod"], r["research"], r["heuristic"]] if x)

            def cell(x, sd=True, name=True):
                if not x:
                    return "n/a"
                v = pct(x["attainment"]) + (f" ± {100 * x['attainment_sd']:.1f}" if sd else "")
                if abs(x["attainment"] - top) < 1e-12:
                    v = f"**{v}**"
                return v + (f" ({label(x['policy'])})" if name else "")

            out.append(f"| {r['scale']:g}× | {cell(g, name=False)} | {cell(r['selfish'], sd=False, name=False)} | {cell(r['prod'])} | {cell(r['research'])} | {cell(r['heuristic'])} | {pct(g['token_weighted_attainment'])} | {pct(r['heuristic']['token_weighted_attainment'])} |")
        out.append("")
    return "\n".join(out)


def tuned_counts(D):
    p = next(iter(D.tuned.values()))
    return {c["family"]: c["candidates"] for c in p["choices"]}


def md_sensitivity(D):
    out = []
    for p in SENS_PRESETS:
        if p not in D.sens:
            continue
        out.append(f"#### {TITLES[p]}\n")
        out.append("| Objectives | Load | Abyss | Selfish twin | Best existing router | Best size-interval or least-work setting |")
        out.append("|---|---|---|---|---|---|")
        for k, name in SENSITIVITY:
            if k not in D.sens[p]:
                continue
            for s in [0.5, 1]:
                pig, sel, e, h = D.sens_row(p, k, s)
                top = max(x["attainment"] for x in [pig, sel, e, h])
                bold = lambda x: f"**{pct(x['attainment'])}**" if abs(x["attainment"] - top) < 1e-12 else pct(x["attainment"])
                out.append(f"| {name if s == 0.5 else ''} | {s:g}× | {bold(pig)} | {bold(sel)} | {bold(e)} ({label(e['policy'])}) | {bold(h)} ({label(h['policy'])}) |")
        out.append("")
    return "\n".join(out)


def md_ttft_scale(D):
    if not D.ttft:
        return ""
    out = ["The TTFT objective of every workload multiplied by " + ", ".join(str(m) for m in TTFT_SCALES[:-1]) + f" and {TTFT_SCALES[-1]}, with the TPOT objective unchanged, at 0.75× and 1× the reference rate; the rows above use 0.5× and 1×. "
           "The client abandons a request after four times its TTFT objective, with a 30 s floor, so a looser objective also gives each request longer before it is abandoned. "
           "The size-interval column is the best of five settings in hindsight, as above.",
           "",
           "| Workload | TTFT objective | Load | Abyss | Selfish twin | Best existing router | Best size-interval or least-work setting |",
           "|---|---|---|---|---|---|---|"]
    for p in PRESETS:
        for m in TTFT_SCALES:
            if m not in D.ttft.get(p, {}):
                continue
            for s in [0.75, 1]:
                pig, sel, e, h = D.ttft_row(p, m, s)
                top = max(x["attainment"] for x in [pig, sel, e, h])
                bold = lambda x: f"**{pct(x['attainment'])}**" if abs(x["attainment"] - top) < 1e-12 else pct(x["attainment"])
                first = s == 0.75
                out.append(f"| {SHORT[p] if first and m == TTFT_SCALES[0] else ''} | {f'{m}×' if first else ''} | {s:g}× | {bold(pig)} | {bold(sel)} | {bold(e)} ({label(e['policy'])}) | {bold(h)} ({label(h['policy'])}) |")
    out.append("")
    return "\n".join(out)


def md_ablation(D):
    out = []
    for p, d in D.abl.items():
        pts = d["points"]
        sc = scales(pts)
        out.append(f"#### {TITLES[p]}\n")
        out.append("| Variant | " + " | ".join(f"{s:g}×" for s in sc) + " |")
        out.append("|---|" + "---|" * len(sc))
        for pol in ["abyss", "abyss-no-interference", "abyss-no-cache", "abyss-selfish", "abyss-oracle", "abyss-late-binding", "abyss-shed"]:
            if not at(pts, pol, sc[0]):
                continue
            out.append(f"| {LABELS[pol]} | " + " | ".join(f"{pct(at(pts, pol, s)['attainment'])} ± {100 * at(pts, pol, s)['attainment_sd']:.1f}" for s in sc) + " |")
        out.append("")
    return "\n".join(out)


def md_robust(D):
    out = ["| Condition | Abyss, 0.75× | Existing, 0.75× | Heuristic, 0.75× | Abyss, 1× | Existing, 1× | Heuristic, 1× | Abyss TTFT error, 1× |", "|---|---|---|---|---|---|---|---|"]
    groups = [(g, [(k, n, D.robust[k]) for k, n in rows if k in D.robust]) for g, rows in ROBUST_GROUPS]
    groups.append((STRUCT_GROUP, [(k, n, D.struct[k]) for k, n, _ in STRUCTURAL if k in D.struct]))
    for group, present in groups:
        if not present:
            continue
        out.append(f"| *{group}* | | | | | | | |")
        for k, name, d in present:
            pts = d["points"]
            cells = []
            for s in [0.75, 1]:
                e = best(pts, s, EXISTING)
                h = D.robust_heuristic(pts, s)
                cells += [pct(at(pts, "abyss", s)["attainment"]), f"{pct(e['attainment'])} ({label(e['policy'])})", f"{pct(h['attainment'])} ({label(h['policy'])})"]
            cells.append(pct(at(pts, "abyss", 1)["pred_error_p50"], 0))
            out.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def scaling_sentence(D):
    if not D.scaling:
        return ""
    ns = sorted(D.scaling)
    full = [at(D.scaling[n]["points"], "abyss", 1)["attainment"] for n in ns]
    other = [best(D.scaling[n]["points"], 1, ["llm-d", "dynamo", "preble", "sita"]) for n in ns]
    k8 = [at(D.scaling[n]["points"], "abyss-k8", 1) for n in ns]
    k8txt = ", ".join(f"{pct(x['attainment'])} at {n}" for n, x in zip(ns, k8) if x)
    return (f"Pricing every replica keeps attainment between {pct(min(full))} and {pct(max(full))} from {ns[0]} to {ns[-1]} replicas, while the best of "
            f"llm-d, Dynamo, Preble-style and the size-interval heuristic goes from {pct(other[0]['attainment'])} to {pct(other[-1]['attainment'])}. The shortlist of 8 reaches {k8txt} replicas: "
            "it matches full pricing on small fleets but loses quality on large ones, so at scale parallel pricing is the better way to bound decision time.")


def md_scaling(D):
    out = []
    if D.scaling:
        out.append(scaling_sentence(D) + "\n")
        pols = ["abyss", "abyss-k8", "llm-d", "dynamo", "preble", "sita"]
        names = {"abyss-k8": "Abyss, shortlist of 8"}
        out.append("| Replicas | Offered load | " + " | ".join(names.get(p, LABELS.get(p, p)) for p in pols) + " |")
        out.append("|---|---|" + "---|" * len(pols))
        for n, d in sorted(D.scaling.items()):
            pts = d["points"]
            rate = pts[0]["rate"]
            out.append(f"| {n} | {rate:.1f} req/s | " + " | ".join(pct(at(pts, p, 1)["attainment"]) if at(pts, p, 1) else "" for p in pols) + " |")
        out.append("")
    if D.micro:
        out.append(f"Decision time per request, measured with Go's benchmark harness on {D.micro['cpu']}:\n")
        modes = [("all", "Every replica"), ("all-parallel", "Every replica, parallel"), ("k8", "Shortlist of 8")]
        out.append("| Replicas | " + " | ".join(m[1] for m in modes) + " |")
        out.append("|---|" + "---|" * len(modes))
        for n in sorted({r["replicas"] for r in D.micro["rows"]}):
            cells = []
            for m, _ in modes:
                r = next((x for x in D.micro["rows"] if x["replicas"] == n and x["mode"] == m), None)
                cells.append(f"{r['micros'] / 1000:.2f} ms" if r else "")
            out.append(f"| {n} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def md_lengths(D, preset):
    s = native(D.main[preset]["points"])
    rows = []
    first = D.run(preset, "abyss", s)
    if not first:
        return ""
    buckets = first["summary"]["length_attainment"]
    rows.append("| Policy | " + " | ".join(f"{b['label']} tokens ({b['requests']:,})" for b in buckets if b["requests"]) + " |")
    rows.append("|---|" + "---|" * sum(1 for b in buckets if b["requests"]))
    for pol in ["abyss", "abyss-selfish", "llm-d-predicted", "llm-d", "dynamo", "preble", "sita", "least-work", "round-robin"]:
        r = D.run(preset, pol, s)
        if not r:
            continue
        rows.append(f"| {LABELS[pol]} | " + " | ".join(pct(b["attainment"], 0) for b in r["summary"]["length_attainment"] if b["requests"]) + " |")
    return "\n".join(rows)


def md_prediction(D):
    rows = ["| Workload | Median relative TTFT prediction error | Mean decision time (simulation) |", "|---|---|---|"]
    for p in PRESETS:
        if p not in D.main:
            continue
        pts = [x for x in D.main[p]["points"] if x["policy"] == "abyss"]
        errs = [x["pred_error_p50"] for x in pts]
        dec = [x["decision_us"] for x in pts]
        rows.append(f"| {TITLES[p]} | {pct(min(errs), 0)} to {pct(max(errs), 0)} | {min(dec) / 1000:.2f} to {max(dec) / 1000:.2f} ms |")
    return "\n".join(rows)


def md_calibration(D):
    c = D.calib
    if not c:
        return "", None
    rows = ["| Measurement | Measured | Fitted model | Default model |", "|---|---|---|---|"]
    for r in c["rows"]:
        smp = r["sample"]
        name = f"Prefill, {smp['prompt_tokens']:,} tokens" if smp["kind"] == "prefill" else f"Decode step, batch {smp['batch']}"
        rows.append(f"| {name} | {1000 * smp['seconds']:.1f} ms | {1000 * r['predicted_s']:.1f} ms | {1000 * r['default_predicted_s']:.1f} ms |")
    return "\n".join(rows), c


def roles_eval(D):
    p, d = role_shares(D)
    sp, sd = role_shares(D, "sita")
    r = D.run("conversation-70b", "round-robin", native(D.main["conversation-70b"]["points"]))
    reps = r["summary"]["replicas"]
    pf = sum(x["prefill_tokens"] for x in reps)
    dc = sum(x["decode_tokens"] for x in reps)
    spread = max(abs(x["prefill_tokens"] / pf - x["decode_tokens"] / dc) for x in reps)
    return (f"In the first window of the conversation trace at the reference rate, round robin gives every replica a share of decode tokens within {pct(spread, 0)} "
            f"of its share of prefill tokens. Under Abyss one replica processes {pct(p, 0)} of all prefill tokens but only {pct(d, 0)} of decode tokens. "
            f"No rule asks for this; it follows from pricing the stall a long prefill imposes on running decodes. The size-interval heuristic produces the split by rule: "
            f"its long-prompt replica processes {pct(sp, 0)} of prefill tokens and {pct(sd, 0)} of decode tokens. The difference is that Abyss still places long prompts "
            "on the other replicas when they have room, while the heuristic never does, which costs the heuristic attainment at low load and on long prompts.")


def write_evaluation(D):
    w = {p: D.main[p]["workload"] for p in D.main}
    cal_table, cal = md_calibration(D)
    abl_conv = D.abl.get("conversation-70b")
    abl_text = ""
    if abl_conv:
        pts = abl_conv["points"]
        full = at(pts, "abyss", 1)["attainment"]
        noint = at(pts, "abyss-no-interference", 1)["attainment"]
        abl_text = f"Removing the interference term on the conversation trace at the reference rate lowers attainment from {pct(full)} to {pct(noint)}."
    counts = tuned_counts(D) if D.tuned else {}
    lines = [
        "# Evaluation",
        "",
        "Every table in this document is generated by `scripts/report.py` from the JSON files in `results/`, which `scripts/reproduce.sh` regenerates. Figures come from `scripts/plot.py`.",
        "",
        PLATFORM,
        "",
        "## Method",
        "",
        "All policies run in the same discrete-event fleet simulator (`internal/cluster`). Replicas are instances of the engine model described in [design.md](design.md). Their real step times differ from Abyss's model in two ways the router never sees: a per-replica speed bias drawn uniformly from ±12% and per-step lognormal jitter with σ = 0.06. Policies observe the fleet only through the signals in section 6 of the design document. No policy knows output lengths.",
        "",
        "Abyss's replica twin is the same engine code as the simulated replicas, so in the main experiments its model of each server is exact apart from the hidden bias and jitter. The robustness section adds model errors that change prefill and decode speed by different amounts, which a single speed factor cannot absorb, and structural differences in the replicas' configuration, scheduler and step-time shape.",
        "",
        "Arrivals are open loop. A client abandons a request with no first token after `max(30 s, 4 × TTFT objective)`; abandoned requests free their memory and count as misses.",
        "",
        "A request meets its objectives if its time to first token is within `base + per_k × prompt_tokens / 1000` and its mean time per output token is within a fixed bound:",
        "",
        "| Preset | TTFT objective | TPOT objective |",
        "|---|---|---|",
        "| conversation-70b, toolagent-70b | 1.0 s + 0.15 s per 1k prompt tokens | 80 ms |",
        "| agent-8b | 0.4 s + 0.03 s per 1k prompt tokens | 30 ms |",
        "| mixed-hetero | 0.8 s + 0.08 s per 1k prompt tokens | 60 ms |",
        "",
        "Loads are multiples of a reference rate. For the Mooncake traces it is the trace's own arrival rate replayed on the fleet in the table below; the fleet size is a choice of this evaluation, not the size of the fleet that served the trace. For the synthetic workloads it is the generator rate set in the preset. At the reference rate the existing routers already miss most objectives on every workload, so the evaluation also reports the load each policy sustains at a fixed attainment.",
        "",
        f"Each configuration runs on independent inputs: {run_counts(D)[0]} disjoint 20-minute windows of each Mooncake trace, or {run_counts(D)[1]} generator seeds for synthetic workloads, each with its own noise seed. Attainment is the fraction of all arriving requests that complete within both objectives. Token-weighted attainment weights each request by its prompt length. Goodput counts requests meeting both objectives per second.",
        "",
        "## Workloads",
        "",
        "| Preset | Source | Requests per window | Reference rate | Mean prompt | p99 prompt | Mean output | Reusable prompt tokens | Fleet |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    src = {"conversation-70b": "Mooncake FAST 2025 conversation trace", "toolagent-70b": "Mooncake FAST 2025 tool and agent trace", "agent-8b": "Synthetic coding agent sessions", "mixed-hetero": "Synthetic chat, agent and RAG mix"}
    extra = {"conversation-70b": ", 96 GB host KV per GPU", "toolagent-70b": ", 96 GB host KV per GPU", "agent-8b": "", "mixed-hetero": ""}
    for p in PRESETS:
        if p in w:
            x = w[p]
            lines.append(f"| {p} | {src[p]} | {x['requests']:,} | {x['rate_rps']:.2f} req/s | {x['mean_input']:,.0f} | {x['p99_input']:,} | {x['mean_output']:.0f} | {pct(x['reuse_ratio'], 0)} | {fleet_text(D.main[p]['fleet'])}{extra[p]} |")
    lines += [
        "",
        "## Baselines",
        "",
        "| Policy | Implementation |",
        "|---|---|",
        "| llm-d sticky until saturated | llm-d's default router since August 2026: keep replicas with at least 80% of the prompt cached (all replicas if none), add back the least loaded other replica when the best cached one has more than 286,720 uncached prompt tokens in flight beyond it, then pick the lowest uncached tokens in flight plus the request's own uncached tokens. Exact engine cache contents. |",
        "| llm-d weighted blend (pre-August 2026 default) | Weighted prefix-match fraction (3), normalized queue length (2) and free KV fraction (2), the tuned weights reported by the llm-d project. Exact engine cache contents and gauges refreshed every engine step. |",
        "| llm-d predicted latency | The decision rule of llm-d's predicted-latency scheduler: affinity gate at 80% prefix match, 1% exploration, affinity broken when the sticky replica's predicted TTFT is more than 5 s worse, 80/20 TTFT and TPOT headroom, best fit. Abyss's replica twin stands in for the trained latency model. |",
        "| Dynamo KV router | Minimizes `overlap_weight × prefill_blocks + active_blocks` with weight 1 and temperature 0, with exact engine cache contents. |",
        "| SGLang cache-aware | Per-worker approximate prefix tree; shortest queue when `max - min > 64` and `max > 1.5 × min`; otherwise best match above a 0.3 match ratio, else the smallest tree. |",
        "| Preble-style | Preble's exploit or explore rule: send to the longest cached match when it covers more than half the prompt, otherwise to the replica with the lowest recent load plus prefill cost over a 60 s window. Preble's eviction term and local scheduler are not modeled. |",
        "| Size-interval | Size-interval task assignment (Harchol-Balter et al., 1999). Prompts longer than a cutoff go to a dedicated pool made of the replicas with the slowest prefill, all other prompts to the remaining replicas. Inside each pool the request goes to the replica with the least outstanding work: prompt tokens of requests without a first token, a fixed 64 tokens per decoding request and the request's own uncached tokens, converted to seconds with each replica's prefill speed. Default cutoff 16,384 tokens with a quarter of the fleet in the long pool; exact engine cache contents. |",
        "| Least work | The same work estimate without pools. |",
        "| Bounded-load hashing | Consistent hashing on the first prompt block, 128 virtual nodes per replica, load bound 1.25 × mean. |",
        "| Least request, round robin | Classic balancers on in-flight request counts. |",
        "| Selfish twin | Abyss's replica twins and rollouts, scoring only the request's own cost. |",
        "",
        "| Policy | Source | Version or date | Difference from the source |",
        "|---|---|---|---|",
        "| llm-d sticky until saturated | [llm-d blog, Sticky Until Saturated](https://llm-d.ai/blog/sticky-until-saturated-token-aware-routing) | 2026-08-17 | Default token limit is the 286,720 of the post's experiments; the tuned variant searches 32,768 to 1,048,576 |",
        "| llm-d weighted blend | Weights in the [llm-d blog, Predicted-Latency Based Scheduling](https://llm-d.ai/blog/predicted-latency-based-scheduling-for-llms) | 2026-03-13 | The August post lists a fourth scorer (LRU, weight 2) that we leave out |",
        "| llm-d predicted latency | [llm-d blog, Predicted-Latency Based Scheduling](https://llm-d.ai/blog/predicted-latency-based-scheduling-for-llms) | 2026-03-13 | Abyss's replica twin replaces the XGBoost model |",
        "| Dynamo KV router | [KV Router documentation](https://docs.nvidia.com/dynamo/archive/0.5.0/components/router/README.html) | Dynamo 0.5.0 | Later releases changed the cost; the 1.5.0 documentation deprecates the overlap weight |",
        "| SGLang cache-aware | Defaults of `sglang_router` in the [SGLang repository](https://github.com/sgl-project/sglang) | SGLang 0.5.20 | Prefix tree over prompt blocks with our own size limit |",
        "| Preble-style | [arXiv:2407.00023](https://arxiv.org/abs/2407.00023) | 2024 | No eviction term or local scheduler |",
        "| Size-interval, least work | Harchol-Balter et al., JPDC 59(2) | 1999 | Adapted to prompt length and prefill speed |",
        "| Bounded-load hashing | Mirrokni et al., SODA 2018 | 2018 | Hashes the first prompt block |",
        "",
        *([predictor_sentence(D), ""] if D.tuned else []),
        "All baselines are reimplementations from public documentation, not the original software. In the tables, the existing routers are llm-d sticky until saturated, the llm-d weighted blend, llm-d predicted latency, Dynamo, SGLang, Preble-style, bounded-load hashing, least request and round robin; the heuristic is the better of size-interval and least work.",
        "",
        "## Main results",
        "",
        "![Attainment against offered load](figures/attainment.svg)",
        "",
        low_load_sentence(D),
        "",
        md_main_tables(D),
        "## Load sustained at a fixed attainment",
        "",
        f"The highest load at which a policy still meets both objectives for at least {pct(TARGETS[0], 0)} and {pct(TARGETS[1], 0)} of requests, interpolated linearly between the tested loads, with default baseline parameters. \"Below\" means the policy misses the target at the lowest tested load; \"or more\" means it never fell below the target. Attainment is not always monotonic in load, so the value is the first crossing.",
        "",
        capacity_sentence(D),
        "",
        md_capacity(D),
        "",
        "## Baselines tuned on held-out data",
        "",
        f"Default parameters can be unfair to a baseline. For each workload, every family's parameters were grid searched on one trace window or seed ({counts.get('llm-d', 0)} settings for the llm-d weighted blend, {counts.get('llm-d-sticky', 0)} for llm-d sticky until saturated, {counts.get('sglang', 0)} for SGLang, {counts.get('dynamo', 0)} for Dynamo, {counts.get('chwbl', 0)} for bounded-load hashing, {counts.get('sita', 0)} for the size-interval heuristic and {counts.get('abyss-pool', 0)} for Abyss in size pools), choosing the setting with the highest mean attainment across the two load levels. All policies were then evaluated on the other {run_counts(D, True)[0]} windows or {run_counts(D, True)[1]} seeds, and differences from the heuristic carry paired 95% intervals over them. The tables report, per family, whichever of default and tuned did better on the held-out data, which favors the baselines.",
        "",
        headline_sentence(D),
        "",
        "![Tuned baselines](figures/tuned.svg)",
        "",
        md_tuned(D),
        "## Pricing inside size pools",
        "",
        "Abyss in size pools splits the fleet into the size-interval heuristic's pools and runs Abyss's pricing inside the request's pool. It uses the heuristic's default cutoff, or the cutoff tuned for the heuristic on the tuning window, and is evaluated on the same held-out windows.",
        "",
        hybrid_sentence(D),
        "",
        md_hybrid(D) if D.hybrid else "",
        "",
        "## Comparison with disaggregated serving",
        "",
        "In a disaggregated deployment, some replicas run only prefill and the rest run only decode, so a decode never shares a step with a long prefill. The baseline puts the replicas with the fastest prefill in the prefill pool. "
        "A request is prefilled on the prefill replica with the least outstanding prefill work, with credit for prefix-cache hits. Its KV cache then moves to the decode replica with the fewest KV tokens in use among those with room for it; "
        "requests that fit nowhere wait in a queue. The transfer starts when prefill completes and takes the prompt's KV bytes per GPU divided by the bandwidth per GPU, plus a fixed latency. "
        "The bandwidth is 50 GB/s per GPU, one 400 Gb/s network adapter per GPU as in a DGX H100 node; the 1 ms latency is an assumption. The full prompt moves, with no prefix reuse on the decode side. "
        "TTFT is recorded when the decode replica receives the KV cache, since the client streams from the decode replica. The number of prefill replicas was tuned on the tuning window over every split from 1 to n - 1, "
        "and all policies were evaluated on the same two held-out windows as above. The Abyss in pools and size-interval columns use the cutoff tuned for the size-interval heuristic.",
        "",
        disagg_sentence(D),
        "",
        *([KV_INTRO, "", kv_sentence(D), ""] if has_kv(D) else []),
        md_disagg(D) if D.disagg else "",
        "",
        "Bandwidth sweep with the tuned split on the conversation trace at the reference rate:",
        "",
        md_transfer(D) if D.transfer else "",
        "",
        "Time to first token of the tuned split at the reference rate, by stage. Stage times cover completed requests only; the abandoned column counts requests the client gave up on before their first token. Each value is the mean over the two held-out windows:",
        "",
        md_stages(D) if D.disagg else "",
        "",
        "## Sensitivity to the latency objectives",
        "",
        "The production traces rerun with looser objectives, and with the TPOT objective applied only to responses of at least 16 tokens. A single long prefill step can push the mean TPOT of a very short response past its objective, so the last variant measures how much of the result depends on such responses. The size-interval column is the best of five settings in hindsight (default, tuned on the reference objectives, two fixed cutoffs, and least work), which favors the heuristic.",
        "",
        sensitivity_sentence(D),
        "",
        "![Sensitivity](figures/sensitivity.svg)",
        "",
        md_sensitivity(D),
        *([ttft_scale_sentence(D) + " " + objective_gap_sentence(D), "", CAP_TEXT, "", md_ttft_scale(D)] if D.ttft else []),
        "## Ablations",
        "",
        "![Ablations](figures/ablation.svg)",
        "",
        md_ablation(D),
        abl_text,
        "",
        "## Robustness",
        "",
        "The conversation trace rerun with different engine settings, with replicas whose real speed differs uniformly from Abyss's model, with model errors that change prefill and decode speed by different amounts, and with structural differences that Abyss's model does not represent, three windows each. Existing is the strongest of llm-d predicted latency, the llm-d scorer, Dynamo and Preble-style; the heuristic is the best of size-interval (default and tuned on the reference conditions) and least work.",
        "",
        mismatch_sentence(D),
        "",
        STRUCT_TEXT + " " + structural_sentence(D) if D.struct else "",
        "",
        "![Robustness](figures/robustness.svg)",
        "",
        md_robust(D),
        "",
        "## Fleet size and decision time",
        "",
        "Mixed traffic on 8 to 64 Llama 3.1 8B replicas with offered load proportional to fleet size, one 300 s run per size. The shortlist variant prices only the 8 replicas with the lowest estimated backlog, plus the replica with the longest cached prefix.",
        "",
        "![Decision time](figures/decision-time.svg)",
        "",
        md_scaling(D),
        "",
        "## Where the gain comes from",
        "",
        "![Prefill and decode share per replica](figures/replica-roles.svg)",
        "",
        roles_eval(D),
        "",
        "## Who pays",
        "",
        "Attainment by prompt length in the first window at the reference rate. Conversation trace:",
        "",
        md_lengths(D, "conversation-70b"),
        "",
        "Coding agent sessions:",
        "",
        md_lengths(D, "agent-8b"),
        "",
        "Abyss maximizes the number of requests that meet their objectives, and the longest prompts are the most expensive to serve, so they gain the least. The size-interval heuristic goes further and gives up on almost every prompt above its cutoff. Operators can raise the weight of a request class with the `X-Abyss-Weight` header.",
        "",
        "## Prediction quality",
        "",
        md_prediction(D),
        "",
        "Prediction error is measured against the real first token of each dispatched request, under hidden speed bias and jitter, unknown output lengths and future arrivals. The robustness table gives the error under model mismatch.",
        "",
        "## Calibration",
        "",
        "![Calibration](figures/calibration.svg)",
        "",
    ]
    if cal:
        lines += [
            f"`abyss calibrate` against an emulated H100 configured to run 30% slower than its model. The default model's median error is {pct(cal['default_median_abs_rel_error'])}; after fitting it is {pct(cal['median_abs_rel_error'])} (maximum {pct(cal['max_abs_rel_error'])}). The emulator uses the same model family, so this verifies the measurement and fitting procedure, not the model's fidelity to real GPUs.",
            "",
            cal_table,
            "",
        ]
    if D.gpu:
        lines += [
            "## Real GPUs",
            "",
            gpu_setup(D) + (" " + gpu_hardware_note(D) if gpu_hardware_note(D) else ""),
            "",
            gpu_sentence(D),
            "",
            md_gpu(D),
            "",
            "Abandoned requests count as misses. TTFT and TPOT percentiles cover completed requests. `scripts/gpu/` contains the procedure and `results/gpu*/` the measurements, including every request.",
            "",
        ] + ([gpu_servers_sentence(D), ""] if gpu_servers_sentence(D) else [])
    lines += [
        "## Limitations",
        "",
        "- " + gpu_limit(D),
        "- Replica model: " + structural_limit(D),
        "- Reimplemented baselines: they follow the public sources listed under Baselines, with default or held-out tuned parameters, and do not run the original code. llm-d predicted latency uses Abyss's replica twin instead of llm-d's trained model.",
        "- Operating point and objectives: at the reference rate the existing routers miss most objectives, and the size of Abyss's lead depends on the objectives, as the sensitivity section shows. The 1.75 s cap in the cache cost was chosen on the coding agent sessions.",
        "- Request-count objective: optimizing the number of requests that meet their objectives favors short requests, as the length tables show.",
        "- Prompt identity in the gateway: hashing rendered prompt bytes instead of tokens is approximate and affects every cache-aware policy.",
        "- Cutoff dependence: Abyss in size pools needs a cutoff tuned per workload, and no single policy here leads on every workload.",
        "- Tail latency under overload: Abyss concentrates the cost of overload on few requests, which reach the client abandonment limit.",
        "",
    ]
    open(os.path.join(ROOT, "docs", "evaluation.md"), "w", encoding="utf-8", newline="\n").write("\n".join(lines))


if __name__ == "__main__":
    D = Data()
    write_evaluation(D)
    update_readme(D)
    print("loc", loc())
    print("wrote docs/evaluation.md and updated README.md")
