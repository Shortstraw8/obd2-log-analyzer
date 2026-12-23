#!/usr/bin/env python3
"""CPU vs GPU benchmark through the local Ollama API. Prints a Markdown table."""
import json, statistics as st, urllib.error, urllib.request

BASE, MODEL, RUNS = "http://127.0.0.1:11434", "gemma4:e4b-it-qat", 3
PROMPT = "Explain in about 200 words what a thermostat does in a car engine."


def call(path, body=None):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode() if body else None,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def generate(layers, tokens):
    return call("/api/generate", {"model": MODEL, "prompt": PROMPT, "stream": False, "think": False,
                "options": {"num_gpu": layers, "num_ctx": 4096, "num_predict": tokens,
                            "temperature": 0, "seed": 1}})


print("Ollama", call("/api/version")["version"])
print("| Mode | Memory on GPU | Tokens/s (each run) | Median |\n|---|---|---|---|")
for mode, layers in (("CPU", 0), ("GPU", 99)):
    call("/api/generate", {"model": MODEL, "keep_alive": 0})  # unload first
    speeds, where = [], "?"
    try:
        generate(layers, 8)  # warm-up, not counted
        for _ in range(RUNS):
            r = generate(layers, 250)
            speeds.append(r["eval_count"] / r["eval_duration"] * 1e9)
        for m in call("/api/ps")["models"]:
            if m["name"] == MODEL:
                where = f"{100 * m.get('size_vram', 0) / m['size']:.0f}%"
    except urllib.error.HTTPError as e:
        print(f"{mode} FAILED after {len(speeds)} full runs: {e.code} {e.read().decode()[:200]}")
        continue
    print(f"| {mode} | {where} | {', '.join(f'{s:.1f}' for s in speeds)} | {st.median(speeds):.1f} |")
