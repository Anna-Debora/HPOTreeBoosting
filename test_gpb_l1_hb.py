"""test_gpb_l1_hb.py -- Lauf gpb_l1_hb: Hyperband mit lambda_l1 (log), 59 Aufgaben x 20 Seeds, nach Results_gpb_l1.
Aufruf: .venv/bin/python -m unittest test_gpb_l1_hb -v
"""
import tempfile
import unittest
from pathlib import Path

import make_paper_jobs as mpj
import refill
import run_ablation
import watch_paper as wp

RUN = "gpb_l1_hb"


class Tests(unittest.TestCase):
    def test_jobs(self):
        jobs = wp.load_jobs(RUN, with_files=False)
        self.assertEqual(len(jobs), 59 * 20)
        self.assertEqual(set(jobs["method"]), {"hyperband"})
        self.assertEqual(set(jobs["seed"]), set(mpj.SEEDS))
        self.assertEqual(set(jobs["folder"]), {"Results_gpb_l1"})
        self.assertEqual(set(jobs["flags"]), {"--l1 on --scales gpboost"})
        args = run_ablation.parse_args(["--method", "hyperband", "--seed", "1", "--result_folder", "x",
                                        "--l1", "on", "--scales", "gpboost"])
        self.assertFalse(args.no_lambda_l1)
        self.assertEqual(args.scales, "gpboost")

    def test_gpb_l1_unchanged(self):
        """gpb_l1 behaelt seine 4 Methoden; die Dateien von gpb_l1_hb sind aktuell."""
        self.assertEqual(mpj.GPB_L1_RUN["methods"], ("random_search", "tpe", "gp_bo", "SMAC"))
        with tempfile.TemporaryDirectory() as out:
            mpj.main_gpb(out, "jobs_paper/zeitmessung_mac.tsv", run=RUN)
            for name in (f"{RUN}/jobs.tsv", f"{RUN}/arrays/probe.idx", f"submit_{RUN}.sh"):
                self.assertEqual(Path(out, name).read_text(), Path("jobs_paper", name).read_text(), name)

    def test_infrastructure(self):
        self.assertEqual(refill.parse_runs(RUN), [RUN])
        self.assertNotIn(RUN, refill.parse_runs("alle"))
        self.assertIn(RUN, refill.LONGEST_FIRST)
        self.assertIn(f"hpo-{RUN}", wp.JOB_NAMES)
        self.assertIn("jobs_paper/run_paper_job.sbatch", refill.sbatch_command(RUN, "normal.4h", 4, 1, "x.idx", 1))


if __name__ == "__main__":
    unittest.main()
