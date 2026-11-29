"""test_buendel_bericht.py -- Fehlversuche der Buendel (xgb_alle): Verdopplung nach OOM, Versuchsgrenze je Lauf,
Startplan aus speicher_gemessen.tsv, Bericht buendel_bericht.py; gpb_alle unveraendert.
Aufruf: .venv/bin/python -m unittest test_buendel_bericht -v
"""
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import buendel_bericht as bb
import refill
import watch_paper as wp

PLAN = dict(partition="normal.4h", stunden=1, mem=1.5)


def attempt(state, mem, part="normal.4h", hours=1, seconds=600):
    return dict(id="1", index=0, partition=part, stunden=hours, mem=mem, state=state, sekunden=seconds)


class EscalateTests(unittest.TestCase):
    def test_double_only_for_bundles(self):
        oom = [attempt("OUT_OF_MEMORY", 1.5)]
        self.assertEqual(wp.escalate(oom, PLAN)["mem"], 2)                  # wie bisher (gpb_alle)
        self.assertEqual(wp.escalate(oom, PLAN, double_oom=True)["mem"], 3)
        ladder, mem = [], 1.5
        while mem < 32:
            mem = wp.escalate([attempt("OUT_OF_MEMORY", mem)], PLAN, True)["mem"]
            ladder.append(mem)
        self.assertEqual(ladder, [3, 6, 12, 24, 32])
        self.assertEqual(wp.escalate([attempt("OUT_OF_MEMORY", 32)], PLAN, True)["mem"], 64)
        self.assertEqual(wp.escalate([attempt("OUT_OF_MEMORY", 64)], PLAN, True)["mem"], 128)
        self.assertEqual(wp.escalate([attempt("OUT_OF_MEMORY", 128)], PLAN, True)["mem"], 128)
        self.assertEqual(wp.escalate([attempt("OUT_OF_MEMORY", 32)], PLAN)["mem"], 32)    # gpb_alle: bleibt 32

    def test_timeout_unchanged(self):
        out = wp.escalate([attempt("TIMEOUT", 1.5, hours=4)], PLAN, True)
        self.assertEqual((out["partition"], out["stunden"], out["mem"]), ("normal.24h", 24, 1.5))

    def test_steps_needed(self):
        self.assertEqual(bb.steps_needed(8), 4)        # 16, 32, 64, 128
        self.assertEqual(bb.steps_needed(32), 2)
        self.assertEqual(bb.steps_needed(128), 0)
        self.assertEqual(bb.steps_needed(1.5), 7)        # 3 6 12 24 32 64 128


class RaisePlanTests(unittest.TestCase):
    def test_only_raise(self):
        key = (1, 2, "tpe")
        self.assertEqual(wp.raise_plan(PLAN, {key}, {}), dict(partition="normal.4h", stunden=1, mem=1.5))
        self.assertEqual(wp.raise_plan(PLAN, {key}, {key: (0.3, 0.0, 0)})["mem"], 1.5)   # nie senken
        self.assertEqual(wp.raise_plan(PLAN, {key}, {key: (5.0, 0.0, 0)})["mem"], 8)      # 1.3 x 5 -> 8
        self.assertEqual(wp.raise_plan(PLAN, {key}, {key: (5.0, 8.0, 0)})["mem"], 12)     # ueber dem OOM
        out = wp.raise_plan(PLAN, {key}, {key: (0.0, 0.0, 4)})
        self.assertEqual((out["partition"], out["stunden"]), ("normal.24h", 24))

    def test_bundle_jobs_reads_file(self):
        lines = wp.load_jobs("xgb_alle", with_files=False, lines=True)
        table = wp.bundles("xgb_alle")
        plain = wp.bundle_jobs(lines, table, "xgb_alle")
        first = lines.set_index("line").loc[table["zeilen"][0][0]]
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "xgb_alle").mkdir()
            Path(tmp, "xgb_alle", wp.MEASURED).write_text(
                "\t".join(wp.MEASURED_COLUMNS) + f"\n{first.suite}\t{first.task}\t{first.method}\t1\t10.0\t0\t0\n")
            with mock.patch.object(wp, "JOBS", Path(tmp)):
                raised = wp.bundle_jobs(lines, table, "xgb_alle")
        self.assertEqual(raised.loc[0, "mem_gb"], 16)
        self.assertTrue((raised["mem_gb"].iloc[1:].values >= plain["mem_gb"].iloc[1:].values).all())
        self.assertTrue((wp.bundle_jobs(lines, table)["mem_gb"].values == plain["mem_gb"].values).all())


class RefillTests(unittest.TestCase):
    def test_parse_tries(self):
        self.assertEqual(refill.parse_tries("xgb_alle=14"), {"xgb_alle": 14})
        self.assertEqual(refill.parse_tries("xgb_alle=14,gpb_alle=6"), {"xgb_alle": 14, "gpb_alle": 6})
        for bad in ("xgb=3", "xgb_alle", "xgb_alle=0"):
            with self.assertRaises(Exception):
                refill.parse_tries(bad)

    def test_daemon_passes_limit(self):
        args = mock.Mock(run="gpb_alle,xgb_alle", limit=8000, reserve=100, max_versuche=6, account="ls_math",
                         wellen=[1], max_versuche_lauf={"xgb_alle": 14}, daemon_partition="normal.4h",
                         daemon_zeit="4:00:00")
        cmd = refill.daemon_command(args)
        self.assertEqual(cmd[cmd.index("--max_versuche") + 1], "6")
        self.assertEqual(cmd[cmd.index("--max_versuche_lauf") + 1], "xgb_alle=14")
        args.max_versuche_lauf = None
        self.assertNotIn("--max_versuche_lauf", refill.daemon_command(args))

    def test_gpb_alle_unchanged(self):
        """gpb_alle: keine Buendel, keine Verdopplung, Grenze aus --max_versuche, auch mit xgb_alle=14."""
        jobs = wp.load_jobs("gpb_alle", with_files=False).head(3)
        self.assertNotIn("zeilen", jobs)
        line = int(jobs["line"].iloc[0])
        tries = {line: [attempt("OUT_OF_MEMORY", m) for m in (1.5, 2, 3, 4, 6, 8)]}
        with mock.patch.object(wp, "load_jobs", return_value=jobs), \
                mock.patch.object(wp, "attempts", return_value=(tries, True)):
            a = refill.candidates(["gpb_alle"], 6, {}, {"xgb_alle": 14}).set_index("line")
            b = refill.candidates(["gpb_alle"], 7, {}, {"xgb_alle": 14}).set_index("line")
        self.assertEqual(a.loc[line, "aktion"], "aufgegeben")
        self.assertEqual(b.loc[line, "aktion"], "wiederholen")
        self.assertEqual(b.loc[line, "mem_neu"], 12)             # naechste Stufe, nicht verdoppelt

    def test_xgb_alle_own_limit(self):
        lines = wp.load_jobs("xgb_alle", with_files=False, lines=True)
        jobs = wp.bundle_jobs(lines, wp.bundles("xgb_alle")).head(2)
        tries = {1: [attempt("OUT_OF_MEMORY", m) for m in (1.5, 2, 3, 4, 6, 8)]}
        with mock.patch.object(wp, "load_jobs", return_value=jobs), \
                mock.patch.object(wp, "attempts", return_value=(tries, True)):
            a = refill.candidates(["xgb_alle"], 6, {}).set_index("line")
            b = refill.candidates(["xgb_alle"], 6, {}, {"xgb_alle": 14}).set_index("line")
        self.assertEqual(a.loc[1, "aktion"], "aufgegeben")
        self.assertEqual((b.loc[1, "aktion"], b.loc[1, "mem_neu"]), ("wiederholen", 16))


class ReportTests(unittest.TestCase):
    def sacct(self):
        rows = []
        for k, mem in enumerate((1.5, 2, 3, 4, 6, 8)):        # Buendel 1: sechsmal OOM
            rows += [f"10{k}_0|OUT_OF_MEMORY|0|300", f"10{k}_0.batch|OUT_OF_MEMORY|{mem * 1e6:.0f}K|300"]
        rows += ["200_0|COMPLETED|0|4000", "200_0.batch|COMPLETED|2500000K|4000"]   # Buendel 2: fertig, 2.5 GB
        return "\n".join(rows)

    def subs(self):
        out = [dict(id=f"10{k}", idx="x", n="1", partition="normal.4h", stunden=1, mem=mem, lines=[1])
               for k, mem in enumerate((1.5, 2, 3, 4, 6, 8))]
        return out + [dict(id="200", idx="y", n="1", partition="normal.4h", stunden=1, mem=1.5, lines=[2])]

    def test_report_and_table(self):
        with mock.patch.object(wp, "submissions", return_value=self.subs()), \
                mock.patch.object(wp, "queue", return_value=None), \
                mock.patch.object(wp, "file_state", return_value="fehlt"):
            jobs, lines, tries = bb.load("xgb_alle", 6, self.sacct())
        self.assertEqual(jobs.set_index("line").loc[1, "aktion"], "aufgegeben")
        self.assertEqual(bb.cause(tries[1]), "leiter")
        self.assertAlmostEqual(tries[1][-1]["rss"], 8.0)
        out = io.StringIO()
        with redirect_stdout(out):
            bb.report("xgb_alle", jobs, lines, tries, 6)
        text = out.getvalue()
        self.assertIn("Ursache: leiter", text)
        self.assertIn("xgb_alle=12", text)                      # 6 + 4 (8 -> 16 -> 32 -> 64 -> 128) + 2
        table = bb.measurement_table(jobs, lines, tries)
        b1 = {(int(lines.at[z, "suite"]), int(lines.at[z, "task"]), lines.at[z, "method"])
              for z in wp.bundles("xgb_alle")["zeilen"][0]}
        rows = table.set_index(["suite", "task", "method"])
        for key in b1:
            self.assertEqual(rows.loc[key, "oom_bei"], 8.0)
        b2 = {(int(lines.at[z, "suite"]), int(lines.at[z, "task"]), lines.at[z, "method"])
              for z in wp.bundles("xgb_alle")["zeilen"][1]}
        self.assertTrue(any(rows.loc[k, "maxrss_gb"] == 2.5 for k in b2))

    def test_cause(self):
        self.assertEqual(bb.cause([attempt("OUT_OF_MEMORY", 32)]), "ueber_32")
        self.assertEqual(bb.cause([attempt("OUT_OF_MEMORY", 128)]), "ueber_128")
        self.assertEqual(bb.cause([attempt("TIMEOUT", 4, "normal.120h", 120)]), "timeout_120")
        self.assertEqual(bb.cause([attempt("FAILED", 4)]), "fehler")
        self.assertEqual(bb.cause([attempt("TIMEOUT", 4), attempt("OUT_OF_MEMORY", 4)]), "gemischt")


if __name__ == "__main__":
    unittest.main()
