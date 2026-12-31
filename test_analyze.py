import csv, os, tempfile, unittest
import analyze as a

HEAD = ["Time (s)", "Engine RPM (rpm)", "Vehicle Speed (mph)", "Engine Coolant Temperature (°F)",
        "Short Term Fuel Trim - Bank 1 (%)", "Long Term Fuel Trim - Bank 1 (%)",
        "O2 Voltage Bank 1 Sensor 1 (V)", "Intake Air Temperature (°F)"]


def drive(idle=0, cruise=0, peak=195, head=HEAD, pre=2, step=1.0, stuck=False, n=1200):
    """Made-up drive: warm up, idle, then cruise. Not real vehicle data."""
    f = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, newline="", encoding="utf-8")
    w = csv.writer(f)
    for i in range(pre):
        w.writerow([f"preamble {i}"])
    w.writerow(head)
    for i in range(n):
        idling = i < n / 2
        w.writerow([i * step, 750 if idling else 2100, 0 if idling else 55,
                    min(40 + i, peak), 1, (idle if idling else cruise) - 1,
                    0.1 if stuck else (0.2, 0.8)[i % 2], 50])
    f.close()
    return f.name


def run(vehicle="dakota", codes=(), **k):
    path = drive(**k)
    try:
        rows, cols, _, guessed = a.load(path)
    finally:
        os.unlink(path)
    _, facts, flags = a.analyze(rows, vehicle, codes)
    return "\n".join(facts), "\n".join(flags), cols, guessed


class Tests(unittest.TestCase):
    def test_healthy(self):
        facts, flags, cols, guessed = run()
        self.assertIn("Nothing crossed", flags)
        self.assertEqual(len(cols), 7)
        self.assertFalse(guessed)

    def test_lean_idle_is_vacuum_leak(self):
        facts, flags, *_ = run(idle=18, cruise=3)
        self.assertIn("+18.0%", facts)
        self.assertIn("vacuum leak", flags)

    def test_lean_cruise_depends_on_air_metering(self):
        self.assertIn("mass airflow", run("escape", idle=4, cruise=16)[1])
        self.assertIn("manifold pressure", run("dakota", idle=4, cruise=16)[1])

    def test_rich(self):
        self.assertIn("rich", run(idle=-20, cruise=-3)[1])
        self.assertIn("rich", run(idle=-20, cruise=-20)[1])

    def test_rich_at_low_airflow_on_both_banks(self):
        def rows(high):
            return [{"time": i, "rpm": 700 if i < 60 else 2000, "speed": 0 if i < 60 else 40,
                     "coolant": 90, "maf": 0.5 if i < 60 else 4.0, "purge": 0,
                     "stft1": 0, "stft2": 0, "ltft1": -25 if i < 60 else high,
                     "ltft2": -22 if i < 60 else high} for i in range(120)]
        _, facts, flags = a.analyze(rows(-4), "escape")
        self.assertEqual(len(flags), 1)
        self.assertIn("purge valve leaking", flags[0])
        self.assertIn("limit in 60 of 120", "\n".join(facts))
        self.assertNotIn("purge valve leaking", "\n".join(a.analyze(rows(-22), "escape")[2]))

    def test_cut_short_row_is_dropped(self):
        path = drive()
        with open(path, "a", encoding="utf-8") as f:
            f.write("1200,205,4.3,12.2,99.2,8.6,13.5\r\n")  # 7 of 8 cells, as BlueDriver does
        try:
            rows = a.load(path)[0]
        finally:
            os.unlink(path)
        self.assertEqual(len(rows), 1200)
        self.assertLess(max(r["o2_b1s1"] for r in rows), 1.0)

    def test_utf_export(self):
        path = drive()
        with open(path, encoding="utf-8" ) as f:
            text = f.read()
        with open(path, "w", encoding="utf-16") as f:
            f.write(text)
        try:
            rows = a.load(path)[0]
        finally:
            os.unlink(path)
        self.assertEqual(len(rows), 1200
                         )
    def test_mixed(self):
        self.assertIn("lean in one state", run(idle=15, cruise=-15)[1])

    def test_thermostat_and_cold_trims_ignored(self):
        facts, flags, *_ = run(idle=30, cruise=30, peak=140)
        self.assertIn("thermostat", flags)
        self.assertNotIn("lean", flags)

    def test_overheat(self):
        self.assertIn("Stop driving", run(peak=245)[1])

    def test_o2(self):
        self.assertIn("too slow", run()[0])
        self.assertIn("switches per minute", run(step=0.2)[0])
        self.assertIn("not switching", run(stuck=True)[1])

    def test_unit_guess(self):
        head = [h.replace(" (°F)", "") for h in HEAD]
        self.assertTrue(run(head=head)[3])

    def test_codes(self):
        facts = run(codes=["P0171", "P0174", "P1234"])[0]
        self.assertEqual(facts.count("too LEAN"), 2)
        self.assertIn("manufacturer-specific", facts)

    def test_times(self):
        self.assertEqual(a.seconds("1:02:03 PM"), 13 * 3600 + 123)
        self.assertEqual(a.seconds("2026-12-22 10:22:35"), 37355)
        self.assertEqual(a.seconds("01:23.5"), 83.5)
        self.assertEqual(a.seconds("12.5"), 12.5)

    def test_logger_names(self):
        names = ["seconds", "RPM", "SPEED", "COOLANT_TEMP", "SHORT_FUEL_TRIM_1", "LONG_FUEL_TRIM_2",
                 "O2_B1S1", "O2_B1S2", "FUEL_STATUS"]
        self.assertEqual([a.classify(n) for n in names],
                         ["time", "rpm", "speed", "coolant", "stft1", "ltft2", "o2_b1s1", None, "fuel_status"])

    def test_slight_trim_is_mentioned_not_flagged(self):
        facts, flags, *_ = run(idle=8, cruise=0)
        self.assertIn("slightly lean, watch it", facts)
        self.assertIn("Nothing crossed", flags)
        self.assertIn("(1) vacuum hoses", flags)
        self.assertIn("(2) look down the throttle body", flags)
        self.assertNotIn("throttle body", run("escape", idle=8, cruise=0)[1])

    def test_top_speed_and_units(self):
        self.assertIn("Top speed: 55 mph, about 9 miles", run()[0])
        km = [h.replace("(mph)", "(km/h)") for h in HEAD]
        self.assertIn("Top speed: 34 mph", run(head=km)[0])

    def test_answer_checks(self):
        report = "Bank 1 idle: total trim -18.2% (RICH: computer removing fuel)"
        self.assertEqual(a.check("Bank 1 is rich at 18.2%.", report, ""), [])
        self.assertEqual(len(a.check("Both engines are lean, 237.0 cu in.", report, "")), 3)
        self.assertEqual(a.check("It is 238 cubic inches.", report, "238 cubic inches"), [])

    def test_invented_numbers(self):
        self.assertEqual(a.invented_numbers("18% lean, 237.0 cu in", "trim +18.0%"), [237.0])


if __name__ == "__main__":
    unittest.main()
