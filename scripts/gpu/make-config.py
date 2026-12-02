import glob
import json
import os

env = os.environ
out = env.get("OUT", "results/gpu")
token_scale = float(env.get("TOKEN_SCALE", "1"))

backends = []
cpts = []
kvs = []
for path in sorted(glob.glob(f"{out}/calibration-*.json")):
    port = path.rsplit("-", 1)[1].split(".")[0]
    with open(path) as f:
        cal = json.load(f)
    cpts.append(cal.get("chars_per_token", 4))
    if cal.get("kv_tokens", 0) > 0:
        kvs.append(cal["kv_tokens"])
    backends.append({
        "name": f"gpu-{port}",
        "url": f"http://localhost:{port}",
        "model": env.get("MODEL_KEY", "llama-3.1-8b"),
        "hardware": env.get("HARDWARE", "h100"),
        "tp": int(env.get("TP", "1")),
        "scrape_metrics": True,
        "efficiency": cal["efficiency"],
    })
if not backends:
    raise SystemExit(f"no calibration files in {out}; run scripts/gpu/calibrate.sh first")

engine = {
    "max_num_seqs": int(env.get("MAX_SEQS", "256")),
    "max_batched_tokens": int(env.get("CHUNK", "8192")),
    "page_tokens": 16,
    "block_tokens": 512,
    "prefix_caching": True,
    "max_model_len": int(env.get("MAX_LEN", "131072")),
    "host_gb_per_gpu": 0,
}
if kvs:
    engine["kv_tokens"] = min(kvs)

config = {
    "listen": ":8080",
    "policy": "abyss",
    "chars_per_token": sum(cpts) / len(cpts),
    "slo": {
        "ttft_base_s": float(env.get("SLO_TTFT", "0.4")),
        "ttft_per_ktok_s": float(env.get("SLO_TTFT_PER_K", "0.06")) / token_scale,
        "tpot_s": float(env.get("SLO_TPOT", "0.07")),
    },
    "engine": engine,
    "backends": backends,
}
with open(f"{out}/gateway.json", "w") as f:
    json.dump(config, f, indent=2)
kv = f"{engine['kv_tokens']} KV tokens" if kvs else "KV capacity from the model"
print(f"wrote {out}/gateway.json with {len(backends)} backends, {config['chars_per_token']:.2f} characters per token, {kv}")
