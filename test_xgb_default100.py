"""test_xgb_default100.py -- XGBoost-Default mit 100 Runden (methods.DEFAULT_ROUNDS), Default-Spalten je Bibliothek,
Lauf xgb_default100 (345 Default-Jobs in 4 Buendeln nach Results_xgb_default100). GPBoost-Default unveraendert.
Aufruf: .venv/bin/python -m unittest test_xgb_default100 -v
"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import make_paper_jobs as mpj
import methods
import refill
import watch_paper as wp


def small_obj(library):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 5)), columns=[f"x{i}" for i in range(5)])
    y = pd.DataFrame({"y": X["x0"] * 2 + rng.normal(size=300)})
    return methods.ParameterOptimization(X=X, y=y, categorical_indicator=np.zeros(5, bool), suite_id=335,
                                         library=library)


class DefaultTests(unittest.TestCase):
    def capture(self, library):
        obj = small_obj(library)
        seen = []
        real = obj._train_and_predict

        def spy(**kw):
            seen.append(dict(kw["train_options"]))
            return real(**kw)
        with mock.patch.object(obj, "_train_and_predict", side_effect=spy):
            result = obj.run_default()
        return seen, result

    def test_xgboost_100_rounds(self):
        seen, result = self.capture("xgboost")
        self.assertTrue(seen and all(o.get("num_boost_round") == 100 for o in seen))
        self.assertTrue(all("early_stopping_rounds" not in o for o in seen))
        row = result.iloc[0]
        self.assertEqual((row["learning_rate"], row["max_depth"], row["lambda_l2"], row["max_bin"]), (0.3, 6, 1, 256))

    def test_gpboost_unchanged(self):
        seen, result = self.capture("gpboost")
        self.assertTrue(all("num_boost_round" not in o for o in seen))       # gpb.train-Standard (100) wie bisher
        row = result.iloc[0]
        self.assertEqual((row["learning_rate"], row["num_leaves"], row["max_bin"]), (0.1, 31, 255))

    def test_xgboost_really_100_trees(self):
        obj = small_obj("xgboost")
        X, y = obj.X.iloc[:200], pd.Series(np.ravel(obj.y))[:200]
        with mock.patch("xgboost.train", wraps=__import__("xgboost").train) as train:
            obj._train_and_predict(library="xgboost", X_train=X, y_train=y, X_predict=X,
                                   train_options={"params": {}, "verbose_eval": False, "num_boost_round": 100})
        self.assertEqual(train.call_args.kwargs["num_boost_round"], 100)


class RunTests(unittest.TestCase):
    def test_jobs_and_bundles(self):
        jobs = wp.load_jobs("xgb_default100", with_files=False, lines=True)
        self.assertEqual(len(jobs), 345)
        self.assertEqual(set(jobs["method"]), {"default"})
        self.assertEqual(set(jobs["folder"]), {"Results_xgb_default100"})
        self.assertEqual(set(jobs["flags"]), {"--library xgboost"})
        table = wp.bundles("xgb_default100")
        self.assertEqual(len(table), 4)
        self.assertEqual(sorted(z for zs in table["zeilen"] for z in zs), list(range(1, 346)))
        self.assertIn("run_buendel_job.sbatch", " ".join(refill.sbatch_command("xgb_default100", "normal.4h", 4, 1,
                                                                                "x.idx", 1)))

    def test_files_current(self):
        with tempfile.TemporaryDirectory() as out:
            for name in ("xgb_alle/jobs.tsv", "xgb_alle/kosten.tsv"):
                Path(out, name).parent.mkdir(parents=True, exist_ok=True)
                Path(out, name).write_text(Path("jobs_paper", name).read_text())
            mpj.main_xgb_default100(out)
            for name in ("jobs.tsv", "kosten.tsv", "buendel.tsv"):
                self.assertEqual(Path(out, "xgb_default100", name).read_text(),
                                 Path("jobs_paper", "xgb_default100", name).read_text(), name)

    def test_xgb_alle_unchanged(self):
        self.assertEqual(len(wp.load_jobs("xgb_alle", with_files=False, lines=True)), 65673)


if __name__ == "__main__":
    unittest.main()
