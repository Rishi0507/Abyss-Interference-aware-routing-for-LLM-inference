import os
import subprocess
import threading

import modal

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPO = "/root/abyss"
OUT = f"{REPO}/results/gpu"

results = modal.Volume.from_name("abyss-results", create_if_missing=True)
hf_cache = modal.Volume.from_name("abyss-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "procps", "make")
    .run_commands("curl -fsSL https://go.dev/dl/go1.22.12.linux-amd64.tar.gz | tar -C /usr/local -xz")
    # deps as of the vllm release; newer transformers breaks it
    .run_commands("pip install uv && uv pip install --system --exclude-newer 2025-09-01T00:00:00Z vllm==0.10.1.1")
    .env({"PATH": "/usr/local/go/bin:/usr/local/bin:/usr/bin:/bin", "HF_HOME": "/root/.cache/huggingface"})
    .add_local_dir(ROOT, REPO, copy=True, ignore=[".git", "web/node_modules", "**/*.exe", "results", "**/__pycache__"])
    .run_commands(f"cd {REPO} && make build && sh scripts/fetch-traces.sh")
)

app = modal.App("abyss-gpu", image=image)


def commit_every(seconds, stop):
    while not stop.wait(seconds):
        results.commit()


@app.function(gpu="H100:4", timeout=2 * 3600, retries=0, volumes={OUT: results, "/root/.cache/huggingface": hf_cache},
              secrets=[modal.Secret.from_name("huggingface")])
def run(env: dict, gpus: int):
    stop = threading.Event()
    threading.Thread(target=commit_every, args=(300, stop), daemon=True).start()
    try:
        subprocess.run(["sh", "scripts/gpu/run-all.sh"], cwd=REPO, env={**os.environ, "GPUS": str(gpus), **env}, check=True)
    finally:
        stop.set()
        results.commit()
        hf_cache.commit()


@app.local_entrypoint()
def main(policies: str = "", scales: str = "", duration: str = "", smoke: bool = False, hours: float = 2.0, gpu: str = "H100", out: str = ""):
    gpus = 4
    env = {k: v for k, v in {"POLICIES": policies, "SCALES": scales, "DURATION": duration, "OUT": out}.items() if v}
    if smoke:
        gpus = 1
        env = {"POLICIES": "abyss", "SCALES": "1", "DURATION": "60", "OUT": "results/gpu/smoke"}
        hours = min(hours, 0.75)
    if gpu.upper().startswith("A100"):
        env["HARDWARE"] = "a100"
    print(f"{gpus}x {gpu}, stopping after {hours:g} h at most")
    run.with_options(gpu=f"{gpu}:{gpus}", timeout=int(hours * 3600)).remote(env, gpus)
