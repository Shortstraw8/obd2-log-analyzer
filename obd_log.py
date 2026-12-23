#!/usr/bin/env python3
"""Read-only OBD-II logger. Never clears codes or writes to the vehicle.

  python obd_log.py dakota
  python obd_log.py jeep --port /dev/ttyUSB0 --minutes 20

Writes <name>_<time>_info.txt (protocol, codes, supported sensors)
and    <name>_<time>_log.csv  (live data). Ctrl+C stops early.
"""
import argparse
import csv
import datetime as dt
import sys
import time

import obd

# Kept short on purpose: the older protocols are slow, so each extra
# sensor means fewer samples per second. Unsupported ones are skipped.
WANTED = [
    "RPM", "SPEED", "COOLANT_TEMP", "INTAKE_TEMP", "INTAKE_PRESSURE", "MAF",
    "THROTTLE_POS", "ENGINE_LOAD", "TIMING_ADVANCE", "FUEL_STATUS",
    "SHORT_FUEL_TRIM_1", "LONG_FUEL_TRIM_1",
    "SHORT_FUEL_TRIM_2", "LONG_FUEL_TRIM_2",
    "O2_B1S1", "O2_B1S2", "O2_B2S1",
]


def plain(response):
    """Turn a python-OBD response into something a CSV can hold."""
    if response.is_null():
        return ""
    value = response.value
    if hasattr(value, "magnitude"):
        return round(float(value.magnitude), 3)
    if isinstance(value, (tuple, list)):
        return " / ".join(str(v) for v in value if v)
    return str(value)


def main():
    ap = argparse.ArgumentParser(description="Read-only OBD-II logger")
    ap.add_argument("vehicle", help="short name, e.g. dakota")
    ap.add_argument("--port", help="e.g. /dev/ttyUSB0 (default: auto-detect)")
    ap.add_argument("--minutes", type=float, default=15)
    args = ap.parse_args()

    car = obd.OBD(args.port, fast=False, timeout=5)
    if not car.is_connected():
        sys.exit(f"No vehicle connection ({car.status()}). "
                 "Check key is ON, the port, and dialout permission.")

    base = f"{args.vehicle}_{dt.datetime.now():%Y%m%d_%H%M%S}"
    with open(base + "_info.txt", "w") as f:
        f.write(f"Vehicle: {args.vehicle}\nProtocol: {car.protocol_name()}\n")
        for label, name in (("Stored codes", "GET_DTC"),
                            ("Pending codes", "GET_CURRENT_DTC"),
                            ("Freeze-frame code", "FREEZE_DTC")):
            r = car.query(obd.commands[name])
            f.write(f"{label}: {'no response' if r.is_null() else r.value}\n")
        f.write("Supported:\n")
        for name in sorted(c.name for c in car.supported_commands):
            f.write(f"  {name}\n")

    cmds = [obd.commands[n] for n in WANTED if car.supports(obd.commands[n])]
    if not cmds:
        sys.exit(f"Connected, but none of the wanted sensors are supported. See {base}_info.txt")

    print(f"{car.protocol_name()}: logging {len(cmds)} sensors to {base}_log.csv")
    start = time.monotonic()
    rows = 0
    try:
        with open(base + "_log.csv", "w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["seconds"] + [c.name for c in cmds])
            while time.monotonic() - start < args.minutes * 60:
                t = round(time.monotonic() - start, 2)
                out.writerow([t] + [plain(car.query(c)) for c in cmds])
                f.flush()
                rows += 1
                if not car.is_connected():
                    print("Connection lost.")
                    break
    except KeyboardInterrupt:
        pass
    finally:
        car.close()
    print(f"Saved {rows} rows.")


if __name__ == "__main__":
    main()
