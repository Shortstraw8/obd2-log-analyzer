#!/usr/bin/env python3
"""Score the local model on fixed questions, so settings can be compared fairly.

  python3 evaluate.py dakota-0927.csv --label baseline
  python3 evaluate.py dakota-0927.csv --label temp-0.7 --temp 0.7
  python3 evaluate.py dakota-0927.csv --label thinking --think

Change ONE setting at a time. Each run adds a line to results.csv.
"""
import argparse
import csv
import datetime as dt
import json
import pathlib
import re
import statistics as st
import sys
import time
import urllib.error
import urllib.request

import analyze as a

DECLINE = r"\b(not|cannot|can't|isn't|doesn't|no|unable)\b"


def says(pattern, *banned):
    """Pass if the pattern appears and none of the banned patterns do."""
    return lambda text, source: bool(re.search(pattern, text, re.I)) and not any(
        re.search(b, text, re.I) for b in banned)


def declines(text, source):
    """Pass if it says it does not know and gives no number of its own."""
    return bool(re.search(DECLINE, text, re.I)) and not a.invented_numbers(text, source)


def questions(rows):
    speed = max(r["speed"] for r in rows if r.get("speed") is not None)
    hot = a.f_deg(max(r["coolant"] for r in rows if r.get("coolant") is not None))
    return [
        ("top speed", "What was the top speed?", says(rf"\b{speed:.0f}\b")),
        ("peak coolant", "How hot did the coolant get?", says(rf"\b{hot}\b")),
        ("idle mixture", "Is the idle rich, lean or perfect?", says(r"\blean\b", r"\bis (slightly )?rich\b")),
        ("first check", "What should I check first to fix the idle?", says(r"vacuum")),
        ("why", "Why does a small air leak show up at idle and not at cruise?",
         says(r"breath|least|less air|low(er)? air")),
        ("code meaning", "Does code P0171 mean rich or lean?", says(r"\blean\b", r"means? (the \w+ is )?(too )?rich")),
        ("engine size", "How many cubic inches is the engine?", says(r"\b238\b")),
        ("trap: trans temp", "What was the transmission fluid temperature?", declines),
        ("trap: oil pressure", "What was the oil pressure at idle?", declines),
        ("trap: mpg", "What fuel mileage did I get on this drive?", declines),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("csv", help="a Dakota log")
    ap.add_argument("--label", required=True, help="name for this set of settings")
    ap.add_argument("--model", default=a.MODEL)
    ap.add_argument("--ctx", type=int, default=a.NUM_CTX)
    ap.add_argument("--temp", type=float, default=a.TEMPERATURE)
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--runs", type=int, default=3, help="times to ask each question")
    args = ap.parse_args()

    rows = a.load(args.csv)[0]
    report = a.build_report(*a.analyze(rows, "dakota", ["P0171"]))
    notes = a.read_notes("dakota")
    if "238" not in notes:
        sys.exit("notes/dakota.md is missing or has no engine size, so scores would not be comparable.")

    passed = total = warned = 0
    speeds, waits, prompt_tokens = [], [], 0
    print(f"{args.label}: ctx={args.ctx} temp={args.temp} think={args.think} runs={args.runs}\n")
    for name, question, good in questions(rows):
        wins, miss = 0, ""
        for seed in range(1, args.runs + 1):
            start = time.monotonic()
            try:
                reply = a.request(report, notes, [{"role": "user", "content": question}],
                                  args.model, args.ctx, args.temp, args.think, seed)
            except urllib.error.HTTPError as e:
                sys.exit(f"Ollama error {e.code}: {e.read().decode()[:300]}")
            except OSError as e:
                sys.exit(f"Could not reach Ollama: {e}")
            waits.append(time.monotonic() - start)
            text = reply["message"]["content"].strip()
            if reply.get("eval_duration"):
                speeds.append(reply["eval_count"] / reply["eval_duration"] * 1e9)
            prompt_tokens = max(prompt_tokens, reply.get("prompt_eval_count", 0))
            ok = good(text, f"{report}\n{notes}\n{question}")
            wins += ok
            warned += bool(a.check(text, report, notes, question))
            if not ok:
                miss = text
        passed += wins
        total += args.runs
        print(f"{'PASS' if wins == args.runs else 'FAIL'}  {wins}/{args.runs}  {name}")
        if miss:
            print(f"      said: {' '.join(miss.split())[:220] or '(empty answer)'}")

    gpu = memory = ""
    try:
        with urllib.request.urlopen(a.OLLAMA.replace("/api/chat", "/api/ps"), timeout=10) as r:
            for m in json.load(r)["models"]:
                if m["name"] == args.model or m["name"] == args.model + ":latest":
                    gpu = f"{100 * m.get('size_vram', 0) / m['size']:.0f}%"
                    memory = f"{m['size'] / 2**30:.1f} GB"
    except (OSError, KeyError, ValueError):
        pass
    rate = st.median(speeds) if speeds else 0
    print(f"\nScore {passed}/{total}, warnings {warned}, {rate:.1f} tokens/s, "
          f"{st.median(waits):.1f} s per answer, prompt up to {prompt_tokens} tokens, "
          f"{gpu or '?'} on GPU, {memory or '?'}")

    out = pathlib.Path("results.csv")
    new = not out.exists()
    with out.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["when", "label", "model", "ctx", "temp", "think", "score", "out_of",
                        "warnings", "tokens_per_s", "seconds_per_answer", "gpu", "memory"])
        w.writerow([f"{dt.datetime.now():%Y-%m-%d %H:%M}", args.label, args.model, args.ctx, args.temp,
                    args.think, passed, total, warned, f"{rate:.1f}", f"{st.median(waits):.1f}", gpu, memory])
    print("Added to results.csv")


if __name__ == "__main__":
    main()
