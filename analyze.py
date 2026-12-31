#!/usr/bin/env python3
"""Analyze an OBD-II live-data CSV. Python does the math; the model only explains.

  python3 analyze.py drive.csv --vehicle dakota --codes P0171,P0174
  python3 analyze.py drive.csv --vehicle dakota --explain
  python3 analyze.py drive.csv --vehicle dakota --chat

Notes in notes/<vehicle>.md, if present, are given to the model as background.

Standard library only. Reads a file; never talks to a vehicle.
"""
import argparse
import csv
import json
import pathlib
import re
import statistics as st
import sys
import urllib.request

OLLAMA = "http://127.0.0.1:11434/api/chat"  # local only, on purpose
MODEL = "gemma4:e4b-it-qat"
NUM_CTX = 4096           # context length in tokens: prompt plus answer
TEMPERATURE = 0          # 0 = most repeatable, higher = more varied
THINK = False

# ---- Rules of thumb. These are the numbers to defend or change. ----
TRIM_LIMIT = 10.0        # % total trim (short + long) worth investigating
TRIM_WATCH = 5.0         # % total trim to mention, but not flag
WARM_C = 71.0            # 160 F: treat fuel trims as meaningful above this
THERMOSTAT_C = 77.0      # 170 F: should be exceeded after a long drive
THERMOSTAT_MIN_S = 900   # need at least 15 minutes to judge that
OVERHEAT_C = 112.0       # about 234 F
IDLE_RPM = (400, 1000)
CRUISE_RPM = (1500, 3000)
MIN_SAMPLES = 10         # fewer than this: say so instead of guessing
O2_MIN_HZ = 2.0          # slower logs cannot measure O2 switching
O2_LOW, O2_HIGH = 0.35, 0.55
TRIM_FLOOR = -24.9       # long trim this low is treated as pinned at its limit
AIRFLOW_STEP = 8.0       # % trim change, low to high airflow, that counts as a pattern

# "map" engines estimate air from manifold pressure; "maf" engines measure it.
VEHICLES = {
    "dakota": ("1998 Dodge Dakota 3.9L V6", "map"),
    "jeep": ("2002 Jeep Grand Cherokee 4.0L I6", "map"),
    "escape": ("2005 Ford Escape 3.0L V6", "maf"),
}

# Vehicle-specific things to look at when the idle is lean.
LEAN_IDLE_EXTRA = {
    "dakota": "look down the throttle body with a flashlight for pooled oil "
              "(leaking plenum gasket, a known weak point on this engine)",
}

CODES = {
    "P0128": "Coolant below thermostat regulating temperature",
    "P0171": "System too LEAN, bank 1", "P0172": "System too RICH, bank 1",
    "P0174": "System too LEAN, bank 2", "P0175": "System too RICH, bank 2",
    "P0300": "Random or multiple cylinder misfire",
    **{f"P030{n}": f"Cylinder {n} misfire" for n in range(1, 9)},
    "P0420": "Catalyst efficiency below threshold, bank 1",
    "P0430": "Catalyst efficiency below threshold, bank 2",
    "P0505": "Idle control system malfunction",
}

COLUMNS = [  # first match wins, so specific patterns come first
    ("time", r"^\W*(time|timestamp|seconds|elapsed)"),
    ("stft1", r"(short.*trim|stft).*(bank ?1|b1|_1|1$)"),
    ("stft2", r"(short.*trim|stft).*(bank ?2|b2|_2|2$)"),
    ("ltft1", r"(long.*trim|ltft).*(bank ?1|b1|_1|1$)"),
    ("ltft2", r"(long.*trim|ltft).*(bank ?2|b2|_2|2$)"),
    ("o2_b1s1", r"(o2|oxygen).*(b(ank)? ?1).*(s(ensor)? ?1)"),
    ("o2_b2s1", r"(o2|oxygen).*(b(ank)? ?2).*(s(ensor)? ?1)"),
    ("fuel_status", r"fuel.*(status|system)"),
    ("coolant", r"coolant|\bect\b"),
    ("maf", r"mass air ?flow|mass air flow|^maf"),
    ("purge", r"evap\w* purge"),
    ("fuel_psi", r"fuel rail pressure.*psi"),
    ("rpm", r"rpm|engine speed"),
    ("speed", r"speed|\bvss\b"),
]


def classify(header):
    h = header.strip().lower()
    for name, pattern in COLUMNS:
        if re.search(pattern, h):
            # Some tools report an O2 sensor's trim beside its voltage.
            if "o2" in h or "oxygen" in h:
                if "trim" in h or "%" in h:
                    return None
            return name
    return None


def number(text):
    m = re.search(r"-?\d+(\.\d+)?", text or "")
    return float(m.group()) if m else None


def seconds(text):
    """Accept 12.5, 01:23.4, 10:22:35 or 2026-12-22 10:22:35 [AM/PM]."""
    t = (text or "").strip()
    clock = re.search(r"(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)\s*([ap]m)?", t, re.I)
    if clock:
        h = int(clock[1] or 0)
        if clock[4]:
            h = h % 12 + (12 if clock[4].lower() == "pm" else 0)
        return h * 3600 + int(clock[2]) * 60 + float(clock[3])
    return float(t) if re.fullmatch(r"-?\d+(\.\d+)?", t) else None


def load(path):
    with open(path, "rb") as f:
        start =f.read(2)
    encoding = "utf-16" if start in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    with open(path, newline="", encoding=encoding, errors="replace") as f:
        table = list(csv.reader(f))
    for i, cells in enumerate(table[:15]):
        cols = {}
        for j, cell in enumerate(cells):
            name = classify(cell)
            if name and name not in cols:
                cols[name] = j
        if len(cols) >= 2:
            break
    else:
        raise ValueError("No header row with known sensor names in the first 15 "
                         "lines. Add your export's names to COLUMNS.")
    header = table[i]
    unit = header[cols["coolant"]].lower() if "coolant" in cols else ""
    fahrenheit = bool(re.search(r"°\s*f|\(f\)|deg\s*f|fahrenheit|\[f\]", unit))
    celsius = bool(re.search(r"°\s*c|\(c\)|deg\s*c|celsius|\[c\]", unit))
    rows = []
    for cells in table[i + 1:]:
        if len(cells) < len(header):
            continue  # cut-short rows can have values shifted into the wrong column
        r = {}
        for name, j in cols.items():
            raw = cells[j]
            r[name] = (seconds(raw) if name == "time" else
                       raw.strip().lower() if name == "fuel_status" else number(raw))
        if any(v not in (None, "") for v in r.values()):
            rows.append(r)
    temps = [r["coolant"] for r in rows if r.get("coolant") is not None]
    guessed = bool(temps) and not (fahrenheit or celsius)
    if guessed:
        fahrenheit = max(temps) > 130  # 130 C would be a destroyed engine
    if fahrenheit:
        for r in rows:
            if r.get("coolant") is not None:
                r["coolant"] = (r["coolant"] - 32) * 5 / 9
    if "speed" in cols:
        label = header[cols["speed"]].strip()
        if re.search(r"km", label, re.I) or label == "SPEED":  # python-OBD logs km/h
            for r in rows:
                if r.get("speed") is not None:
                    r["speed"] *= 0.621371
    times = [r["time"] for r in rows if r.get("time") is not None]
    if times:
        offset, last = 0, times[0]
        for r in rows:  # start at zero; survive midnight
            if r.get("time") is not None:
                if r["time"] < last - 43200:
                    offset += 86400
                last = r["time"]
                r["time"] = r["time"] + offset - times[0]
    return rows, cols, header, guessed


def f_deg(c):
    return round(c * 9 / 5 + 32)


def closed_loop(r):
    s = r.get("fuel_status")
    if s:
        return "closed" in s or s.startswith("cl")
    return True  # no status column: rely on the warm-engine check


def analyze(rows, vehicle, codes=()):
    name, air = VEHICLES[vehicle]
    facts, flags = [], []

    def col(key):
        return [r[key] for r in rows if r.get(key) is not None]

    # --- log quality ---
    t = col("time")
    span = t[-1] - t[0] if len(t) > 1 else 0
    hz = (len(t) - 1) / span if span > 0 else None
    facts.append(f"Log: {len(rows)} rows" +
                 (f", {span / 60:.1f} minutes, {hz:.1f} samples per second" if hz else
                  ", no usable time column"))

    # --- the drive ---
    speeds = col("speed")
    if speeds:
        line = f"Top speed: {max(speeds):.0f} mph"
        moving = [(r["time"], r["speed"]) for r in rows if None not in (r.get("time"), r.get("speed"))]
        if span > 0:
            miles = sum((b[0] - a[0]) * a[1] / 3600 for a, b in zip(moving, moving[1:]))
            line += f", about {miles:.0f} miles driven"
        facts.append(line)
    if col("rpm"):
        facts.append(f"Highest engine speed: {max(col('rpm')):.0f} RPM")

    # --- warm-up ---
    temps = col("coolant")
    if temps:
        facts.append(f"Coolant: started {f_deg(temps[0])} F, peaked {f_deg(max(temps))} F")
        if max(temps) >= OVERHEAT_C:
            flags.append(f"Coolant reached {f_deg(max(temps))} F, which is overheating. "
                         "Stop driving it until the cooling system is checked.")
        elif span >= THERMOSTAT_MIN_S and max(temps) < THERMOSTAT_C:
            flags.append(f"Coolant never passed {f_deg(THERMOSTAT_C)} F in {span / 60:.0f} "
                         "minutes. Test first: thermostat stuck open, then the sensor.")
    else:
        facts.append("Coolant: not logged, so trims cannot be limited to a warm engine")

    # --- fuel trims, warm and closed loop only ---
    def warm(r):
        return (r.get("coolant") is None and not temps) or (r.get("coolant") or -99) >= WARM_C

    totals = {}
    for bank in "12":
        for state, (lo, hi) in (("idle", IDLE_RPM), ("cruise", CRUISE_RPM)):
            vals = []
            for r in rows:
                s, l, rpm = r.get("stft" + bank), r.get("ltft" + bank), r.get("rpm")
                if None in (s, l, rpm) or not (lo <= rpm <= hi):
                    continue
                if not (warm(r) and closed_loop(r)):
                    continue
                v = r.get("speed")
                if v is not None and (v > 1 if state == "idle" else v <= 1):
                    continue
                vals.append(s + l)
            if len(vals) >= MIN_SAMPLES:
                m = totals[bank, state] = st.median(vals)
                word = ("LEAN: computer adding fuel" if m >= TRIM_LIMIT else
                        "RICH: computer removing fuel" if m <= -TRIM_LIMIT else
                        "slightly lean, watch it" if m >= TRIM_WATCH else
                        "slightly rich, watch it" if m <= -TRIM_WATCH else "normal")
                facts.append(f"Bank {bank} {state}: total trim {m:+.1f}% ({word}, {len(vals)} samples)")
            elif col("stft" + bank):
                facts.append(f"Bank {bank} {state}: only {len(vals)} usable samples, not judged")
    if not totals:
        facts.append("Fuel trims: not enough warm data to judge")

    # --- evidence that narrows down a rich reading ---
    usable = [r for r in rows if warm(r) and closed_loop(r)]
    psi = [r["fuel_psi"] for r in usable if r.get("fuel_psi") is not None]
    if len(psi) >= MIN_SAMPLES:
        facts.append(f"Fuel rail pressure: {min(psi):.1f} to {max(psi):.1f} psi, median {st.median(psi):.1f}")
    fades = {}
    for bank in "12":
        both = [(r["maf"], r["stft" + bank] + r["ltft" + bank]) for r in usable
                if None not in (r.get("maf"), r.get("stft" + bank), r.get("ltft" + bank))]
        if len(both) >= 4 * MIN_SAMPLES:
            both.sort()
            q = len(both) // 4
            low, high = (st.median(v for _, v in part) for part in (both[:q], both[-q:]))
            facts.append(f"Bank {bank} trim by airflow: {low:+.1f}% in the lowest quarter, "
                         f"{high:+.1f}% in the highest")
            fades[bank] = low <= -TRIM_LIMIT and high - low >= AIRFLOW_STEP
        off = [r["stft" + bank] + r["ltft" + bank] for r in usable
               if r.get("purge") is not None and r["purge"] < 1 and r.get("speed") is not None
               and r["speed"] <= 1 and None not in (r.get("stft" + bank), r.get("ltft" + bank))]
        if len(off) >= MIN_SAMPLES:
            facts.append(f"Bank {bank} stopped with purge commanded off: {st.median(off):+.1f}%")
        ltft = [r["ltft" + bank] for r in usable if r.get("ltft" + bank) is not None]
        pinned = sum(v <= TRIM_FLOOR for v in ltft)
        if pinned:
            facts.append(f"Bank {bank} long trim sat at its -25% limit in {pinned} of {len(ltft)} rows")
    rich_everywhere = len(fades) == 2 and all(fades.values())
    if rich_everywhere:
        flags.append("Both banks are rich, mostly at low airflow, which points to something the whole "
                     "engine shares. Test first: purge valve leaking while closed, then fuel in the oil "
                     "or PCV vapor, then the mass airflow sensor.")

    for bank in "12":
        i, c = totals.get((bank, "idle")), totals.get((bank, "cruise"))
        lean_i, lean_c = (x is not None and x >= TRIM_LIMIT for x in (i, c))
        rich_i, rich_c = (x is not None and x <= -TRIM_LIMIT for x in (i, c))
        if (lean_i and rich_c) or (rich_i and lean_c):
            flags.append(f"Bank {bank} is lean in one state and rich in the other. "
                         "Test first: repeat the log, then check the upstream O2 sensor.")
        elif lean_i and c is not None and not lean_c:
            flags.append(f"Bank {bank} is lean at idle but normal at cruise. "
                         "Test first: vacuum leak (smoke test, hoses, PCV, intake gasket).")
        elif lean_i or lean_c:
            extra = ("mass airflow sensor contamination" if air == "maf"
                     else "manifold pressure sensor reading")
            flags.append(f"Bank {bank} is lean" + (" at cruise" if lean_c else " at idle") +
                         f". Test first: fuel pressure, then {extra}, vacuum and exhaust leaks.")
        elif (rich_i or rich_c) and not rich_everywhere:
            flags.append(f"Bank {bank} is rich" + (" at idle" if rich_i and not rich_c else "") +
                         ". Test first: fuel pressure, leaking injector, coolant sensor, "
                         "oil vapor through the PCV system.")

    # --- upstream O2 activity ---
    for bank in "12":
        key = f"o2_b{bank}s1"
        volts = [r[key] for r in rows if r.get(key) is not None and warm(r) and closed_loop(r)]
        if len(volts) < MIN_SAMPLES:
            continue
        if max(volts) > 1.3:
            facts.append(f"O2 bank {bank} sensor 1: not a 0-1 V sensor signal, not judged")
            continue
        facts.append(f"O2 bank {bank} sensor 1: {min(volts):.2f} to {max(volts):.2f} V")
        if max(volts) < O2_LOW or min(volts) > O2_HIGH or max(volts) - min(volts) < 0.1:
            flags.append(f"O2 bank {bank} sensor 1 is not switching. Test first: "
                         "the mixture itself, then the sensor and its wiring.")
        elif hz and hz >= O2_MIN_HZ:
            side, n = None, 0
            for v in volts:
                new = "rich" if v > O2_HIGH else "lean" if v < O2_LOW else side
                n += side is not None and new != side
                side = new
            facts.append(f"O2 bank {bank} sensor 1: {n / (len(volts) / hz) * 60:.0f} switches per minute")
        else:
            facts.append(f"O2 bank {bank} sensor 1: log too slow to measure switching")

    for code in codes:
        meaning = CODES.get(code, "manufacturer-specific, look it up for this vehicle"
                            if code[1] in "13" else "not in the table, look it up")
        facts.append(f"Code {code}: {meaning}")
    if not flags:
        flags.append("Nothing crossed a limit in the data that could be judged.")
    for bank in "12":
        i, c = totals.get((bank, "idle")), totals.get((bank, "cruise"))
        if i is not None and c is not None and TRIM_WATCH <= i < TRIM_LIMIT and abs(c) < TRIM_WATCH:
            steps = ["vacuum hoses and their fittings, for cracks or hissing at idle",
                     "PCV valve and hose, for splits or a loose fit",
                     "exhaust leak ahead of the upstream O2 sensor, for ticking when cold",
                     "a smoke test of the intake, if none of those shows it"]
            if vehicle in LEAN_IDLE_EXTRA:
                steps.insert(1, LEAN_IDLE_EXTRA[vehicle])
            flags.append(f"WATCH, not a fault: bank {bank} is slightly lean at idle and normal at cruise. "
                         "Why it matters: a small air leak shows most at idle, when the engine "
                         "breathes the least. Check in this order: " +
                         "; ".join(f"({n}) {x}" for n, x in enumerate(steps, 1)) + ".")
    return name, facts, flags


RULES = """You help the owner of one vehicle understand a finished report.
- Use only the REPORT and the NOTES.
- If asked what to check, what to do first, or why, give the checks listed under
  FLAGS in their order, with the reason given there. Unknown repair history does
  not prevent this.
- If a reading is not in the report, say it was not in this report and stop there.
- The report is about this drive. The notes are background. If they disagree, trust the report.
- Do not calculate, and do not add numbers, causes or parts that are not listed.
- The vehicle has one engine. A bank is one side of that engine's cylinders.
- Lean means too little fuel. Rich means too much fuel.
- Plain English, under 200 words."""


def build_report(name, facts, flags):
    """Computed text only: no raw CSV cells or column names reach the model."""
    return f"Vehicle: {name}\nFACTS\n- " + "\n- ".join(facts) + "\nFLAGS\n- " + "\n- ".join(flags)


def read_notes(vehicle):
    path = pathlib.Path(__file__).parent / "notes" / f"{vehicle}.md"
    return path.read_text(encoding="utf-8")[:4000] if path.exists() else ""


def request(report, notes, history, model=MODEL, ctx=NUM_CTX, temp=TEMPERATURE,
            think=THINK, seed=1):
    """Send one chat request and return Ollama's full reply, timings included."""
    system = f"{RULES}\n\nREPORT\n{report}\n\nNOTES\n{notes or 'none'}"
    body = {"model": model, "stream": False, "think": think,
            "options": {"temperature": temp, "num_ctx": ctx, "seed": seed,
                        "num_predict": 2000 if think else 500},
            "messages": [{"role": "system", "content": system}] + history}
    req = urllib.request.Request(OLLAMA, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def ask(report, notes, history):
    """history is a list of chat messages ending with the user's question."""
    return request(report, notes, history)["message"]["content"].strip()


def invented_numbers(text, source):
    def nums(s):
        return {float(n) for n in re.findall(r"\d+(?:\.\d+)?", s)}
    return sorted(nums(text) - nums(source))


def check(text, report, notes, question=""):
    """Warnings about an answer. Catches some mistakes, not all of them."""
    out = []
    extra = invented_numbers(text, f"{report}\n{notes}\n{question}")
    if extra:
        out.append(f"numbers not in the report or notes: {extra}")
    for word in ("lean", "rich"):
        if re.search(rf"\b{word}\b", text, re.I) and not re.search(
                rf"\b{word}\b", f"{report}\n{question}", re.I):
            out.append(f"it says '{word}', but this drive's report does not")
    if re.search(r"\b(both|two) engines\b", text, re.I):
        out.append("it said 'engines', but means banks: there is one engine")
    return out


def chat(report, notes):
    print("\nAsk about this report. Blank line or Ctrl+D to quit.")
    history = []
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            return
        history = history[-4:] + [{"role": "user", "content": q}]  # last two exchanges
        try:
            text = ask(report, notes, history)
        except (OSError, KeyError, ValueError) as e:
            print(f"Model failed ({e}). Try again.")
            history.pop()
            continue
        history.append({"role": "assistant", "content": text})
        print(f"\n{text}")
        for w in check(text, report, notes, q):
            print(f"WARNING: {w}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--vehicle", required=True, choices=VEHICLES)
    ap.add_argument("--codes", default="", help="comma-separated, e.g. P0171,P0174")
    ap.add_argument("--explain", action="store_true", help="add a local model explanation")
    ap.add_argument("--chat", action="store_true", help="ask the local model about the report")
    a = ap.parse_args()
    codes = [c.strip().upper() for c in a.codes.split(",") if c.strip()]
    bad = [c for c in codes if not re.fullmatch(r"[PBCU][0-3][0-9A-F]{3}", c)]
    if bad:
        sys.exit(f"Not a valid trouble code: {', '.join(bad)}")
    try:
        rows, cols, header, guessed = load(a.csv)
    except (OSError, ValueError) as e:
        sys.exit(str(e))
    print("COLUMNS MATCHED (check these on a new export)")
    for key, j in cols.items():
        print(f"  {key:12} <- {header[j].strip()}")
    ignored = [h.strip() for j, h in enumerate(header) if j not in cols.values() and h.strip()]
    if ignored:
        print("  ignored      :", ", ".join(ignored))
    if guessed:
        print("  WARNING: no temperature unit in the header, so F or C was guessed")
    name, facts, flags = analyze(rows, a.vehicle, codes)
    print(f"\n{name}\n\nFACTS\n- " + "\n- ".join(facts) + "\n\nFLAGS\n- " + "\n- ".join(flags))
    report, notes = build_report(name, facts, flags), read_notes(a.vehicle)
    if a.explain:
        q = "Explain this report to me. What should I test first?"
        try:
            text = ask(report, notes, [{"role": "user", "content": q}])
        except (OSError, KeyError, ValueError) as e:
            sys.exit(f"\nModel explanation failed ({e}). The results above still stand.")
        print(f"\nMODEL EXPLANATION (the facts and flags above are the authority)\n{text}")
        for w in check(text, report, notes):
            print(f"WARNING: {w}")
    if a.chat:
        chat(report, notes)


if __name__ == "__main__":
    main()
