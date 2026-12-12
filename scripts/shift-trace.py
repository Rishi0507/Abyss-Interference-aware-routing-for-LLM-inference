import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRACES = os.path.join(ROOT, "traces")
WINDOW, HALF = 1_200_000, 600_000  # ms; the 70B presets replay 1200 s windows


def read(name):
    with open(os.path.join(TRACES, name), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


conv, tool = read("conversation_trace.jsonl"), read("toolagent_trace.jsonl")
# Offset the toolagent block ids so the two halves never share a cached prefix.
offset = 1 + max(h for r in conv for h in r["hash_ids"])
first = [r for r in conv if r["timestamp"] % WINDOW < HALF]
second = [dict(r, hash_ids=[h + offset for h in r["hash_ids"]]) for r in tool if r["timestamp"] % WINDOW >= HALF]
out = sorted(first + second, key=lambda r: r["timestamp"])

assert first and second
assert not {h for r in first for h in r["hash_ids"]} & {h for r in second for h in r["hash_ids"]}

path = os.path.join(TRACES, "shift_trace.jsonl")
with open(path, "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
print(f"wrote {path}: {len(first)} conversation then {len(second)} toolagent requests")
