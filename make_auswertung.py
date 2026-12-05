"""Grosse Auswertung der Bachelorarbeit: Hauptlauf (Welle 1), GPBoost und XGBoost, 345 Aufgaben, 10 Methoden.

Daten (keine Ergebnisse der Originalstudie):
  GPBoost  neue 286 Aufgaben: Results_gpb_alle (alle 10 Methoden).
           alte 59 Aufgaben:  Default, Deterministic Grid, Random Grid aus Results_paper; TPE, GP-BO, SMAC, Hyperband
                              aus Results_gpb (log-Skalen); BOHB, DEHB, HEBO aus Results_gpb_alle. Results_paper und
                              Results_gpb haben 20 Seeds: es zaehlen nur die Seeds der Welle 1 (wie --seeds 1-5).
  XGBoost  Results_xgb_alle (9 HPO-Methoden), Default aus Results_xgb_default100 (100 Runden).
  Seeds 27225, 32244, 34326, 92161, 99246 (Welle 1); T = 135; log-Skalen; ohne lambda_l1; Strategie num_leaves.
  Eine Kurve (Aufgabe, Methode, Seed) zaehlt nur mit allen 5 Folds und allen Zeilen (135 bzw. 11 bei Hyperband,
  BOHB, DEHB; Default 1 Zeile je Fold).

Modi:
  ohne --final  Testmodus: je Bibliothek nur Aufgaben, in denen alle 10 Methoden x 5 Seeds vollstaendig sind;
                fehlende werden genannt (fehlend_<lib>_VORLAEUFIG.md); alle Dateinamen enthalten VORLAEUFIG.
  --final       bricht ab, solange nicht 345 Aufgaben x 10 Methoden x 5 Seeds je Bibliothek vollstaendig sind.

Ausgaben (Ordner auswertung/, Tabellen .md, Plots .pdf, je Bibliothek): siehe README_<...>.md und die Kopfzeilen
jeder Datei (enthaltene Aufgaben, Seeds, Methoden, Einstellungen, Abweichungen).
Aufruf: .venv/bin/python make_auswertung.py [--final] [--nur tabellen,elo,plots,laufzeit,seeds,shap,aufwand]
        [--shap_versuche 135] [--shap_zeilen 0] [--jobs 8]
"""
import argparse
import glob
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd

import make_table5 as mt5
from run_ablation import expected_rows

# ------------------------------------------------------------------ Einstellungen
SEEDS = [27225, 32244, 34326, 92161, 99246]
T = 135
START = 45                      # x-Achse der Plots wie im Paper (45 bis 135)
METHODS = ["Default", "Deterministic Grid", "Random Grid", "TPE", "GP-BO", "SMAC", "Hyperband", "BOHB", "DEHB", "HEBO"]
CODE = {"Default": "default", "Deterministic Grid": "grid_search", "Random Grid": "random_search", "TPE": "tpe",
        "GP-BO": "gp_bo", "SMAC": "SMAC", "Hyperband": "hyperband", "BOHB": "bohb", "DEHB": "dehb", "HEBO": "hebo"}
MULTI = ("Hyperband", "BOHB", "DEHB")
LIBS = ("gpboost", "xgboost")
LIB_NAME = {"gpboost": "GPBoost", "xgboost": "XGBoost"}
OLD_FROM_PAPER = ("default", "grid_search", "random_search")
OLD_FROM_GPB = ("tpe", "gp_bo", "SMAC", "hyperband")
COLS = ["current_best_test_score", "current_best_test_rmse", "current_best_test_log_loss"]
METRICS = {"R2": (0, False, True), "RMSE": (1, False, False), "Accuracy": (0, True, True), "Log Loss": (2, True, False)}
OHNE4 = [(1002, 930051), (1002, 930116), (1002, 930128), (1002, 930146)]   # Accuracy 1.0 bei allen Methoden
OHNE4_NOTE = ("Sensitivitätsauswertung OHNE die 4 Klassifikationsaufgaben, bei denen alle Methoden und der Default "
              "Accuracy 1,0 erreichen (eine Spalte bestimmt das Ziel mit einer Schwelle): 1002_930051 "
              "Mobile_Price_Classification, 1002_930116 ibm-employee-performance, 1002_930128 "
              "law-school-admission-bianry, 1002_930146 national-longitudinal-survey-binary.")
GROUPS = ["alle", "Regression", "Klassifikation", "Grinsztajn", "TabArena/TabZilla", "BCCO", "TALENT"]
N_TASKS = {"alle": 345, "Regression": 118, "Klassifikation": 227, "Grinsztajn": 59, "TabArena/TabZilla": 53,
           "BCCO": 83, "TALENT": 150}
BOOT = 200
Z = 1.96
OUT = "auswertung"
HP = ["learning_rate", "min_data_in_leaf", "lambda_l2", "num_leaves", "max_bin", "bagging_fraction",
      "feature_fraction"]
SHAP_SEED = 27225
DEVIATIONS = (
    "Abweichungen von Qu et al. 2026 (TabICLv2, Anhang J.1) und TabArena (Erickson et al. 2025, §2.3, Anhang D): "
    "(1) Fehlermass Klassifikation: Log Loss (Hauptmass) bzw. 1 - Accuracy (zweites Mass) statt 1 - ROC-AUC "
    "(ROC-AUC wurde nicht gespeichert); Regression RMSE wie dort. (2) Elo-Anker: Default der jeweiligen Bibliothek "
    "= 1000 statt Default-RandomForest (kein RandomForest im Vergleich). (3) Gleichstand = halber Sieg (dort nicht "
    "angegeben). (4) Jeder der 5 Seeds ist ein Vergleich mit Gewicht 1/5 (dort: Mittel ueber die aeusseren Folds; "
    "bei uns zuerst Mittel ueber die 5 Folds je Seed). (5) Bootstrap 200 Runden ueber Aufgaben wie TabArena §2.3/D.1 "
    "(TabArena D.2 nennt 100). (6) Kein Repeated-CV wie TabArena (bei uns 5 Folds x 5 Seeds).")

TAG = ""


def name_for(stem, ext):
    return os.path.join(OUT, f"{stem}{TAG}.{ext}")


# ------------------------------------------------------------------ Aufgaben und Sammlungen
def tasks_table():
    """suite, task, name, classification, sammlung (Grinsztajn, TabArena/TabZilla, BCCO, TALENT)."""
    a = pd.read_csv("jobs_paper/aufgaben_alle.tsv", sep="\t")
    a["classification"] = a["classification"].astype(str).isin(["True", "1"])
    coll = {}
    for r in pd.read_csv("new_tasks.csv").itertuples():
        coll[(r.suite_id, r.task_id)] = "TabArena/TabZilla"
    for f, label in (("preprocessing_report_bcco.csv", "BCCO"), ("preprocessing_report_talent.csv", "TALENT")):
        for r in pd.read_csv(f).itertuples():
            coll.setdefault((r.suite_id, r.task_id), label)
    a["sammlung"] = [("Grinsztajn" if s < 1000 else coll.get((s, t))) for s, t in zip(a["suite"], a["task"])]
    if a["sammlung"].isna().any():
        raise ValueError(f"Aufgaben ohne Sammlung: {a[a['sammlung'].isna()][['suite', 'task']].values[:5]}")
    return a


def in_group(row, group):
    if group == "alle":
        return True
    if group == "Regression":
        return not row["classification"]
    if group == "Klassifikation":
        return bool(row["classification"])
    return row["sammlung"] == group


# ------------------------------------------------------------------ Einlesen
def path_for(lib, suite, task, method, seed):
    code = CODE[method]
    if lib == "xgboost":
        if code == "default":
            return f"Results_xgb_default100/default/xgboost/{suite}_{task}.csv"
        return f"Results_xgb_alle/{code}/seed_{seed}/xgboost/{suite}_{task}__num_leaves.csv"
    if suite >= 1000 or code in ("bohb", "dehb", "hebo"):
        root = "Results_gpb_alle"
    else:
        root = "Results_paper" if code in OLD_FROM_PAPER else "Results_gpb"
    if code == "default":
        return f"{root}/default/gpboost/{suite}_{task}.csv"
    return f"{root}/{code}/seed_{seed}/gpboost/{suite}_{task}__num_leaves.csv"


def n_rows(method):
    """Zeilen je fertigem Fold: Default 1 (die Datei wiederholt den Wert 270-mal je Fold, es zaehlt die erste
    Zeile), SMAC T, Hyperband 11 wie BOHB/DEHB, sonst run_ablation.expected_rows."""
    if method == "Default":
        return 1
    if method == "SMAC":
        return T
    if method == "Hyperband":
        return expected_rows("bohb", T, False)
    return expected_rows(CODE[method], T, CODE[method] == "grid_search")


def read_one(args):
    """(Schluessel, Kurven (3, Zeilen) Fold-Mittel, Laufzeit kumuliert (Summe ueber Folds), Fehler oder None)."""
    key, path, rows = args
    if not os.path.exists(path):
        return key, None, None, "Datei fehlt"
    try:
        frame = pd.read_csv(path, usecols=lambda c: c in COLS + ["fold", "runtime"])
    except Exception as error:          # noqa: BLE001
        return key, None, None, f"nicht lesbar ({error.__class__.__name__})"
    if rows == 1:                                   # Default: erste Zeile je Fold
        frame = frame.groupby("fold", sort=True).head(1)
    sizes = frame.groupby("fold").size()
    if len(sizes) < 5:
        return key, None, None, f"{len(sizes)} von 5 Folds"
    if (sizes != rows).any():
        return key, None, None, f"Zeilen je Fold {sorted(set(sizes))} statt {rows}"
    frame = frame.sort_values("fold", kind="stable")
    curves = np.full((3, rows), np.nan)
    for i, c in enumerate(COLS):
        if c in frame:
            curves[i] = frame[c].to_numpy(float).reshape(5, rows).mean(axis=0)
    runtime = (frame["runtime"].to_numpy(float).reshape(5, rows).cumsum(axis=1).sum(axis=0)
               if "runtime" in frame else np.full(rows, np.nan))
    return key, curves, runtime, None


def load_all(tasks, jobs):
    requests = []
    for lib in LIBS:
        for r in tasks.itertuples():
            for m in METHODS:
                for seed in ([0] if m == "Default" else SEEDS):
                    requests.append(((lib, r.suite, r.task, m, seed), path_for(lib, r.suite, r.task, m, seed),
                                     n_rows(m)))
    data, missing = {}, []
    with ProcessPoolExecutor(jobs) as pool:
        for key, curves, runtime, err in pool.map(read_one, requests, chunksize=64):
            if err:
                missing.append((*key, err))
            else:
                data[key] = (curves, runtime)
    return data, missing


def complete_tasks(data, tasks, lib):
    ok = []
    for r in tasks.itertuples():
        if all((lib, r.suite, r.task, m, s) in data for m in METHODS for s in ([0] if m == "Default" else SEEDS)):
            ok.append((r.suite, r.task))
    return ok


def task_curves(data, lib, key, metric):
    """{Methode: Array (Seeds x Zeilen)} wie make_table5.curves; Default (1 x 1)."""
    index = METRICS[metric][0]
    out = {}
    for m in METHODS:
        if m == "Default":
            out[m] = data[(lib, *key, m, 0)][0][index][:1][None, :]
        else:
            out[m] = np.vstack([data[(lib, *key, m, s)][0][index] for s in SEEDS])
    return out


# ------------------------------------------------------------------ Kopf und Hilfstabelle
INVENTORY = []


def header(title, lib, group_tasks, tasks, methods=METHODS, extra=""):
    names = tasks.set_index(["suite", "task"])["name"]
    n_reg = sum(1 for k in group_tasks if not tasks.set_index(["suite", "task"]).loc[k, "classification"])
    lines = [f"# {title}", "",
             f"**{'VORLÄUFIG (Testmodus, nicht alle Aufgaben vollständig)' if TAG else 'Final'}** · erzeugt "
             f"{datetime.now():%Y-%m-%d %H:%M} mit make_auswertung.py", "",
             f"- Bibliothek: {LIB_NAME.get(lib, lib)}",
             f"- Aufgaben: {len(group_tasks)} ({n_reg} Regression, {len(group_tasks) - n_reg} Klassifikation)",
             f"- Seeds: {', '.join(map(str, SEEDS))} (Welle 1; Default ohne Seed)",
             f"- Methoden ({len(methods)}): {', '.join(methods)}",
             f"- Einstellungen: T = {T} Versuche, log-Skalen (--scales gpboost), ohne lambda_l1, Strategie num_leaves, "
             "5 Folds; Endwert = Test-Score des besten Versuchs (current_best_*) nach T Versuchen, Mittel über die "
             "5 Folds; Hyperband/BOHB/DEHB: letzte der 11 Ergebniszeilen",
             "- Daten GPBoost: neue Aufgaben Results_gpb_alle; alte 59: Default/Gitter aus Results_paper, TPE/GP-BO/"
             "SMAC/Hyperband aus Results_gpb (je nur Seeds der Welle 1), BOHB/DEHB/HEBO aus Results_gpb_alle. "
             "XGBoost: Results_xgb_alle, Default aus Results_xgb_default100 (100 Runden).",
             ]
    if extra:
        lines.append(extra)
    lines += ["", f"<details><summary>Aufgaben ({len(group_tasks)})</summary>", "",
              ", ".join(f"{s}_{t} {names.get((s, t), '')}" for s, t in sorted(group_tasks)), "", "</details>", ""]
    return lines


def note_inventory(path, lib, n_tasks, n_seeds, methods, what):
    INVENTORY.append(dict(datei=os.path.basename(path), bibliothek=LIB_NAME.get(lib, lib), aufgaben=n_tasks,
                          seeds=n_seeds, methoden=len(methods), inhalt=what))


# ------------------------------------------------------------------ 1. Tabellen
def norm_bounds(c, higher):
    """(low, high) des Pools wie make_table5.normalize (pool code: Default T x (Zahl HPO-Methoden) mal)."""
    values = [v.ravel() for m, v in c.items() if m != "Default"]
    values.append(np.repeat(c["Default"].ravel()[0], T * (len(c) - 1)))
    values = np.concatenate(values)
    values = values[np.isfinite(values)]
    if higher:
        return np.percentile(values, 10), values.max()
    return values.min(), np.percentile(values, 90)


def scale(x, low, high, higher):
    return np.maximum((x - low) / (high - low), 0) if higher else np.minimum((x - low) / (high - low), 1)


DEGENERATE = defaultdict(set)      # (lib, metric) -> Aufgaben, in denen alle Werte gleich sind (Pool ohne Spannweite)


def usable(data, lib, keys, metric):
    """Aufgaben ohne entarteten Normierungs-Pool (max = Q10 bzw. Q90 = min, z. B. Accuracy 1.0 bei allen Methoden):
    nur dort ist der normierte Score definiert; die anderen werden genannt (DEGENERATE)."""
    higher = METRICS[metric][2]
    out = []
    for key in keys:
        low, high = norm_bounds(task_curves(data, lib, key, metric), higher)
        if high > low:
            out.append(key)
        else:
            DEGENERATE[(lib, metric)].add(key)
    return out


def table_values(data, lib, keys, metric):
    """norm (Mittel ueber Aufgaben und Seeds), rel, rank je Methode; wie make_table5.table5."""
    higher = METRICS[metric][2]
    norm, rel, rank = defaultdict(list), defaultdict(list), defaultdict(list)
    for key in keys:
        c = task_curves(data, lib, key, metric)
        for m, v in mt5.normalize(c, higher, T).items():
            norm[m].append(v.mean())
        final = {m: c[m][:, -1].mean() for m in METHODS}
        best = max(final.values()) if higher else min(final.values())
        for m in METHODS:
            rel[m].append(abs(final[m] - best) / abs(best) if best != 0 else 0.0)
        for m, r in mt5.ranks(final, higher, METHODS).items():
            rank[m].append(r)
    return {b: {m: float(np.mean(v[m])) for m in METHODS} for b, v in (("norm", norm), ("rel", rel), ("rank", rank))}


def group_keys(tasks, keys, group):
    t = tasks.set_index(["suite", "task"])
    return [k for k in keys if in_group(t.loc[k], group)]


def tables(data, tasks, complete, groups=None, suffix="", note=""):
    groups = groups or GROUPS
    for lib in LIBS:
        lines = header(f"Tabellen nach {T} Versuchen: normierter Score (ADTM), relative Differenz, Rang – "
                       f"{LIB_NAME[lib]}", lib, complete[lib], tasks,
                       extra="- Definitionen wie make_table5.py/REPRO_PLAN.md: ADTM je Aufgabe mit Pool aller "
                             "9 HPO-Methoden (alle Seeds, t ≤ T) plus Default (T × 9 mal), R2/Accuracy (s − Q10)/(max − "
                             "Q10) unten bei 0 abgeschnitten, RMSE/Log Loss (s − min)/(Q90 − min) oben bei 1; rel = "
                             "|s − best|/|best| mit Seed-Mittel; Rang 1 = bester (stabile Sortierung, Default zuletzt)."
                             + (f"\n- {note}" if note else ""))
        rows = []
        for group in groups:
            keys = group_keys(tasks, complete[lib], group)
            lines += [f"## {group} ({len(keys)} von {N_TASKS[group]} Aufgaben)", ""]
            if len(keys) < N_TASKS[group] and not suffix:
                lines += [f"Fehlend: {N_TASKS[group] - len(keys)} Aufgaben (siehe fehlend_{lib}{TAG}.md).", ""]
            for block, label in (("norm", "Normierter Score"), ("rel", "Relative Differenz"), ("rank", "Rang")):
                lines += [f"### {label}", "", "| Metrik | n | " + " | ".join(METHODS) + " |",
                          "|---|---:|" + "---:|" * len(METHODS)]
                for metric, (_, classification, _) in METRICS.items():
                    mk = usable(data, lib, [k for k in keys if tasks.set_index(["suite", "task"]).loc[k,
                                "classification"] == classification], metric)
                    if not mk:
                        lines.append(f"| {metric} | 0 | " + " | ".join("–" for _ in METHODS) + " |")
                        continue
                    v = table_values(data, lib, mk, metric)[block]
                    lines.append(f"| {metric} | {len(mk)} | " + " | ".join(f"{v[m]:.3f}" for m in METHODS) + " |")
                    rows += [dict(bibliothek=lib, gruppe=group, block=block, metrik=metric, methode=m, wert=v[m],
                                  aufgaben=len(mk)) for m in METHODS]
                lines.append("")
        names = tasks.set_index(["suite", "task"])["name"]
        lines += ["## Ausgeschlossen wegen entarteter Normierung (alle Methoden und Default gleich)", ""]
        for metric in METRICS:
            bad = sorted(DEGENERATE[(lib, metric)])
            if bad:
                lines.append(f"- {metric}: " + ", ".join(f"{s}_{t} {names[(s, t)]}" for s, t in bad)
                             + " (in allen Gruppen dieser Metrik ausgelassen; Elo/Improvability enthalten sie)")
        lines.append("")
        path = name_for(f"tabellen_{lib}{suffix}", "md")
        open(path, "w").write("\n".join(lines))
        pd.DataFrame(rows).to_csv(name_for(f"tabellen_{lib}{suffix}", "csv"), index=False)
        note_inventory(path, lib, len(complete[lib]), len(SEEDS), METHODS, "Tabellen norm/rel/Rang, 7 Gruppen")
        print("geschrieben", path)


# ------------------------------------------------------------------ 2. Elo und Improvability
def final_errors(data, lib, key, classification, alt):
    """{Methode: Fehler je Seed (5)}; Regression RMSE, Klassifikation Log Loss bzw. 1 - Accuracy (alt)."""
    out = {}
    for m in METHODS:
        if m == "Default":
            c = data[(lib, *key, m, 0)][0]
            vals = np.repeat(c[:, -1][None, :], len(SEEDS), axis=0)
        else:
            vals = np.vstack([data[(lib, *key, m, s)][0][:, -1] for s in SEEDS])
        if not classification:
            out[m] = vals[:, 1]
        else:
            out[m] = 1 - vals[:, 0] if alt else vals[:, 2]
    return out


def task_wins(errors_by_task, names):
    """(Aufgaben, n, n): gewichtete Siege je Aufgabe; jeder Seed Gewicht 1/5, Gleichstand halber Sieg."""
    n = len(names)
    wins = np.zeros((len(errors_by_task), n, n))
    for t, errs in enumerate(errors_by_task):
        e = np.vstack([errs[m] for m in names])          # (n, Seeds)
        w = 1.0 / e.shape[1]
        less = (e[:, None, :] < e[None, :, :]).sum(axis=2)
        equal = (e[:, None, :] == e[None, :, :]).sum(axis=2)
        np.fill_diagonal(equal, 0)
        wins[t] = w * (less + 0.5 * equal)
    return wins


def elo_ci(wins, names, anchor):
    """Bradley-Terry (aggregation_methods._fit_bradley_terry), Skala 400; Anker wie TabArena D.1: Ratings und
    Bootstrap auf der Mittel-Skala, dann alle um 1000 - Rating(Anker) der vollen Daten verschoben."""
    from aggregation_methods import _fit_bradley_terry
    full = _fit_bradley_terry(wins.sum(axis=0), 400.0, 1000.0, None)
    shift = 1000.0 - full[names.index(anchor)]
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(BOOT):
        idx = rng.integers(0, len(wins), len(wins))
        boot.append(_fit_bradley_terry(wins[idx].sum(axis=0), 400.0, 1000.0, None) + shift)
    boot = np.array(boot)
    return full + shift, np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0)


def improvability_ci(errors_by_task, names):
    """(err - bester err)/err je Aufgabe nach Seed-Mittel des Fehlers, Mittel ueber Aufgaben (%), Bootstrap-KI."""
    per = []
    for errs in errors_by_task:
        mean = np.array([np.mean(errs[m]) for m in names])
        best = mean.min()
        per.append(np.where(mean > 0, (mean - best) / np.where(mean > 0, mean, 1), 0.0))
    per = np.array(per) * 100
    rng = np.random.default_rng(0)
    boot = np.array([per[rng.integers(0, len(per), len(per))].mean(axis=0) for _ in range(BOOT)])
    return per.mean(axis=0), np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0)


def elo_tables(data, tasks, complete, groups=None, suffix="", note="", joint=True):
    groups = groups or GROUPS
    info = tasks.set_index(["suite", "task"])
    explain = ("- Fehlermass je Aufgabe: Fehler des nach Validierung besten Versuchs nach T = 135 auf den Testdaten, "
               "Mittel über die 5 Folds; Regression RMSE, Klassifikation Log Loss (Hauptmass) bzw. 1 − Accuracy "
               "(zweites Mass).\n- Elo: Bradley-Terry-Schätzung (Maximum-Likelihood, L-BFGS, winzige Ridge-Strafe "
               "wie aggregation_methods.py), Skala 400 (400 Punkte = 10:1); je Aufgabe und Seed jedes Paar ein "
               "Vergleich mit Gewicht 1/5, Gleichstand = halber Sieg; Anker Default = 1000 (Verschiebung wie "
               "TabArena D.1); 95-%-KI: 200 Bootstrap-Stichproben der Aufgaben mit Zurücklegen, Perzentile 2,5/97,5."
               "\n- Improvability: Fehler je Aufgabe und Methode über die 5 Seeds mitteln, dann (err − bester err)/err "
               "(bester err = Minimum über die Methoden der Tabelle; 0, wenn err = 0), Mittel über die Aufgaben in %; "
               "95-%-KI: 200 Bootstrap-Stichproben der Aufgaben, Perzentile.\n- " + DEVIATIONS)
    for lib in LIBS:
        lines = header(f"Elo und Improvability nach {T} Versuchen – {LIB_NAME[lib]}", lib, complete[lib], tasks,
                       extra=explain + (f"\n- {note}" if note else ""))
        rows = []
        for group in groups:
            keys = group_keys(tasks, complete[lib], group)
            lines += [f"## {group} ({len(keys)} von {N_TASKS[group]} Aufgaben)", ""]
            if not keys:
                lines += ["Keine vollständigen Aufgaben.", ""]
                continue
            for alt, label in ((False, "Hauptmass (RMSE / Log Loss)"), (True, "Zweites Mass (RMSE / 1 − Accuracy)")):
                errs = [final_errors(data, lib, k, info.loc[k, "classification"], alt) for k in keys]
                elo, lo, hi = elo_ci(task_wins(errs, METHODS), METHODS, "Default")
                imp, ilo, ihi = improvability_ci(errs, METHODS)
                lines += [f"### {label}", "", "| Methode | Elo | 95-%-KI | Improvability (%) | 95-%-KI |",
                          "|---|---:|---|---:|---|"]
                for i in np.argsort(-elo):
                    m = METHODS[i]
                    lines.append(f"| {m} | {elo[i]:.0f} | [{lo[i]:.0f}, {hi[i]:.0f}] | {imp[i]:.2f} | "
                                 f"[{ilo[i]:.2f}, {ihi[i]:.2f}] |")
                    rows.append(dict(bibliothek=lib, gruppe=group, mass="haupt" if not alt else "zweit", methode=m,
                                     elo=elo[i], elo_unten=lo[i], elo_oben=hi[i], improvability=imp[i],
                                     imp_unten=ilo[i], imp_oben=ihi[i], aufgaben=len(keys)))
                lines.append("")
        path = name_for(f"elo_improvability_{lib}{suffix}", "md")
        open(path, "w").write("\n".join(lines))
        pd.DataFrame(rows).to_csv(name_for(f"elo_improvability_{lib}{suffix}", "csv"), index=False)
        note_inventory(path, lib, len(complete[lib]), len(SEEDS), METHODS, "Elo und Improvability, 7 Gruppen, 2 Masse")
        print("geschrieben", path)
    if not joint:
        return
    # Anhang: gemeinsamer Vergleich (20 Teilnehmer), Aufgaben in beiden Bibliotheken vollstaendig
    keys = sorted(set(complete["gpboost"]) & set(complete["xgboost"]))
    names = [f"{LIB_NAME[l]} {m}" for l in LIBS for m in METHODS]
    lines = header("Anhang: Elo und Improvability beider Bibliotheken gemeinsam (20 Teilnehmer)", "beide", keys,
                   tasks, methods=names, extra=explain.replace("Anker Default = 1000", "Anker GPBoost-Default = 1000"))
    rows = []
    for alt, label in ((False, "Hauptmass (RMSE / Log Loss)"), (True, "Zweites Mass (RMSE / 1 − Accuracy)")):
        errs = []
        for k in keys:
            e = {}
            for lib in LIBS:
                e.update({f"{LIB_NAME[lib]} {m}": v for m, v in
                          final_errors(data, lib, k, info.loc[k, "classification"], alt).items()})
            errs.append(e)
        elo, lo, hi = elo_ci(task_wins(errs, names), names, "GPBoost Default")
        imp, ilo, ihi = improvability_ci(errs, names)
        lines += [f"## {label} ({len(keys)} Aufgaben)", "", "| Teilnehmer | Elo | 95-%-KI | Improvability (%) | 95-%-KI |",
                  "|---|---:|---|---:|---|"]
        for i in np.argsort(-elo):
            lines.append(f"| {names[i]} | {elo[i]:.0f} | [{lo[i]:.0f}, {hi[i]:.0f}] | {imp[i]:.2f} | "
                         f"[{ilo[i]:.2f}, {ihi[i]:.2f}] |")
            rows.append(dict(mass="haupt" if not alt else "zweit", teilnehmer=names[i], elo=elo[i], elo_unten=lo[i],
                             elo_oben=hi[i], improvability=imp[i], imp_unten=ilo[i], imp_oben=ihi[i]))
        lines.append("")
    path = name_for("elo_improvability_beide_anhang", "md")
    open(path, "w").write("\n".join(lines))
    pd.DataFrame(rows).to_csv(name_for("elo_improvability_beide_anhang", "csv"), index=False)
    note_inventory(path, "beide", len(keys), len(SEEDS), names, "Elo/Improvability gemeinsam (Anhang)")
    print("geschrieben", path)


# ------------------------------------------------------------------ 3. Plots ueber die Versuche
def plot_style():
    import utils_plot_maker as upm
    palette = upm.set_plot_theme(len(METHODS))
    markers = list(upm.MARKERS) + ["h", "p", "<"]
    return upm, palette, markers


def x_of(method, length):
    return np.linspace(0, T - 1, length) if method in MULTI else np.arange(length)


def normalized_curves(data, lib, keys, metric):
    """{Methode: Array (Aufgaben, Seeds, Zeilen)} normiert wie die Tabellen; Default (Aufgaben,)."""
    higher = METRICS[metric][2]
    out = {m: [] for m in METHODS}
    for key in keys:
        c = task_curves(data, lib, key, metric)
        low, high = norm_bounds(c, higher)
        for m in METHODS:
            out[m].append(scale(c[m], low, high, higher))
    return {m: np.array(v) for m, v in out.items()}


def draw_panel(ax, curves, metric, band, upm, palette, markers):
    lows, highs = [], []
    for i, m in enumerate(METHODS[1:], 1):
        arr = curves[m]                                     # (K, L, n)
        mean = arr.mean(axis=(0, 1))
        if band == "datasets":
            unit = arr.mean(axis=1)                          # (K, n)
        else:
            unit = arr.mean(axis=0)                          # (L, n)
        se = unit.std(axis=0, ddof=1) / np.sqrt(unit.shape[0]) if unit.shape[0] > 1 else np.zeros_like(mean)
        x = x_of(m, len(mean))
        ax.plot(x, mean, color=palette[i - 1], label=m, linewidth=upm.avg_linewidth, marker=markers[i - 1],
                markersize=7, markevery=(1 if m in MULTI else (5 * (i - 1) % 12, 12)), markerfacecolor=palette[i - 1])
        ax.fill_between(x, mean - Z * se, mean + Z * se, color=palette[i - 1], alpha=upm.ALPHA_FILL)
        ax.plot(x, mean - Z * se, linestyle="--", color=palette[i - 1], alpha=upm.ALPHA, linewidth=upm.linewidth_2)
        ax.plot(x, mean + Z * se, linestyle="--", color=palette[i - 1], alpha=upm.ALPHA, linewidth=upm.linewidth_2)
        visible = x >= START
        lows.append((mean - Z * se)[visible].min())
        highs.append((mean + Z * se)[visible].max())
    default = float(curves["Default"].mean())
    y_min, y_max = min(lows), max(highs)
    pad = 0.03 * (y_max - y_min)
    y_min, y_max = y_min - pad, y_max + pad
    if y_min <= default <= y_max:
        ax.axhline(default, color=palette[-1], linestyle="-.", linewidth=upm.avg_linewidth, label="Default")
    else:
        ax.text(0.98, 0.02 if METRICS[metric][2] else 0.98, f"Default = {default:.3f}", transform=ax.transAxes,
                ha="right", va="bottom" if METRICS[metric][2] else "top", fontsize=upm.TICKSIZE - 2)
    ax.set_ylim(y_min, y_max)
    ax.set_xlim(START, T - 1)
    ticks = np.linspace(START, T - 1, 7)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(v) for v in np.linspace(START, T, 7, dtype=int)])
    for spine in ax.spines.values():
        spine.set_edgecolor("dimgray")
        spine.set_linewidth(1)
    ax.grid(True, color="lightgray", linestyle="--", linewidth=upm.linewidth_grid, alpha=upm.alpha_grid)
    ax.tick_params(axis="both", which="major", labelsize=upm.TICKSIZE)
    ax.set_title({"R2": r"$\mathrm{R}^2$"}.get(metric, metric), fontsize=upm.SUBTITLESIZE)
    ax.set_box_aspect(1)
    return {m: float(curves[m][..., -1].mean()) for m in METHODS}


def trial_plots(data, tasks, complete):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    upm, palette, markers = plot_style()
    info = tasks.set_index(["suite", "task"])
    table = pd.read_csv(name_for("tabellen_gpboost", "csv"))
    table = pd.concat([table, pd.read_csv(name_for("tabellen_xgboost", "csv"))])
    checks = []
    for lib in LIBS:
        for group in GROUPS:
            keys = group_keys(tasks, complete[lib], group)
            reg = [k for k in keys if not info.loc[k, "classification"]]
            cla = [k for k in keys if info.loc[k, "classification"]]
            panels = [(m, usable(data, lib, reg, m)) for m in ("R2", "RMSE") if reg] + \
                     [(m, usable(data, lib, cla, m)) for m in ("Accuracy", "Log Loss") if cla]
            if not panels:
                continue
            for band, label in (("datasets", "Hauptversion: ±1,96·SE über die Datensätze (nach Mittel über die "
                                               "Seeds)"), ("seeds", "Anhang: ±1,96·SE über die Seeds (nach Mittel "
                                                                    "über die Datensätze)")):
                slug = group.replace("/", "_")
                path = name_for(f"plot_scores_{lib}_{slug}_{band}", "pdf")
                rows = 2 if len(panels) > 2 else 1
                fig, axes = plt.subplots(rows, 2, figsize=(upm.WIDTH, upm.WIDTH * rows / 2 + 1.4))
                axes = np.atleast_1d(axes).ravel()
                for ax, (metric, mk) in zip(axes, panels):
                    curves = normalized_curves(data, lib, mk, metric)
                    ends = draw_panel(ax, curves, metric, band, upm, palette, markers)
                    ref = table[(table.bibliothek == lib) & (table.gruppe == group) & (table.block == "norm")
                                & (table.metrik == metric)].set_index("methode")["wert"]
                    for m, y in ends.items():
                        checks.append(dict(datei=os.path.basename(path), metrik=metric, methode=m, kurve=y,
                                           tabelle=ref[m], ok=abs(y - ref[m]) < 1e-9))
                for ax in axes[len(panels):]:
                    ax.axis("off")
                handles, labels = [], []
                for ax in axes[:len(panels)]:
                    for h, l in zip(*ax.get_legend_handles_labels()):
                        if l not in labels:
                            handles.append(h)
                            labels.append(l)
                fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=upm.FONTSIZE - 3, frameon=True,
                           bbox_to_anchor=(0.5, -0.02))
                n_reg, n_cla = len(reg), len(cla)
                fig.suptitle(f"{LIB_NAME[lib]}, {group}: {n_reg} Regression, {n_cla} Klassifikation; Seeds "
                             f"{', '.join(map(str, SEEDS))}; {len(METHODS)} Methoden; T = {T}"
                             f"{'; VORLÄUFIG' if TAG else ''}\n{label}. Nachgebaute Zeichenfunktion im Stil von "
                             "plot_maker.compare_method (nicht der unveränderte Originalcode).",
                             fontsize=8)
                plt.tight_layout(rect=(0, 0.08, 1, 0.95))
                with PdfPages(path) as pdf:
                    pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
                note_inventory(path, lib, len(keys), len(SEEDS), METHODS, f"Scores über die Versuche ({band})")
    check = pd.DataFrame(checks)
    check.to_csv(name_for("kontrolle_plot_endwerte", "csv"), index=False)
    print(f"Plots: {len(check)} Endpunkte, Abweichungen von der Tabelle: {int((~check['ok']).sum())}")


# ------------------------------------------------------------------ 4. Genauigkeit gegen Laufzeit
def runtime_plots(data, tasks, complete):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    upm, palette, markers = plot_style()
    info = tasks.set_index(["suite", "task"])
    lines = header("Genauigkeit gegen Laufzeit (Spalte runtime)", "beide", sorted(set(complete["gpboost"])
                                                                                   | set(complete["xgboost"])), tasks,
                   extra="- x-Achse: kumulierte Spalte runtime bis Versuch t, Summe über die 5 Folds, geometrisches "
                         "Mittel über Aufgaben und Seeds (Sekunden, log-Skala). runtime misst nur die Validierungsfits "
                         "(ohne Test-Refits, Datenladen, Prozessstart); bei Hyperband/BOHB/DEHB ist die Laufzeit eines "
                         "Brackets gleichmässig auf seine Überlebenden verteilt. Echte Kernstunden nur aus sacct "
                         "(aufwand*.md). y-Achse: normierter Score wie in den Tabellen.")
    path = name_for("plot_genauigkeit_laufzeit", "pdf")
    with PdfPages(path) as pdf:
        for lib in LIBS:
            keys = complete[lib]
            reg = [k for k in keys if not info.loc[k, "classification"]]
            cla = [k for k in keys if info.loc[k, "classification"]]
            fig, axes = plt.subplots(1, 2, figsize=(upm.WIDTH, upm.WIDTH / 2 + 1.2))
            lines += [f"## {LIB_NAME[lib]}", "", "| Methode | Regression: runtime bis T (s, geom. Mittel) | R2 norm | "
                      "Klassifikation: runtime bis T (s) | Accuracy norm |", "|---|---:|---:|---:|---:|"]
            summary = {}
            for ax, (metric, mk) in zip(axes, (("R2", usable(data, lib, reg, "R2")),
                                               ("Accuracy", usable(data, lib, cla, "Accuracy")))):
                curves = normalized_curves(data, lib, mk, metric)
                for i, m in enumerate(METHODS[1:], 1):
                    rt = np.array([[data[(lib, *k, m, s)][1] for s in SEEDS] for k in mk])   # (K, L, n)
                    x = np.exp(np.log(np.maximum(rt, 1e-6)).mean(axis=(0, 1)))
                    y = curves[m].mean(axis=(0, 1))
                    ax.plot(x, y, color=palette[i - 1], label=m, linewidth=upm.avg_linewidth, marker=markers[i - 1],
                            markevery=(1 if m in MULTI else (5 * (i - 1) % 12, 12)), markersize=6)
                    summary.setdefault(m, {})[metric] = (x[-1], y[-1])
                ax.set_xscale("log")
                ax.set_xlabel("runtime kumuliert (s, nur Validierungsfits)", fontsize=10)
                ax.set_title(f"{metric} ({len(mk)} Aufgaben)", fontsize=upm.SUBTITLESIZE - 2)
                ax.grid(True, color="lightgray", linestyle="--", linewidth=0.5)
            h, l = axes[0].get_legend_handles_labels()
            fig.legend(h, l, loc="lower center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, -0.06))
            fig.suptitle(f"{LIB_NAME[lib]}: normierter Score gegen Laufzeit (Spalte runtime); Seeds "
                         f"{', '.join(map(str, SEEDS))}{'; VORLÄUFIG' if TAG else ''}", fontsize=9)
            plt.tight_layout(rect=(0, 0.08, 1, 0.94))
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
            for m in METHODS[1:]:
                (xr, yr), (xc, yc) = summary[m]["R2"], summary[m]["Accuracy"]
                lines.append(f"| {m} | {xr:,.1f} | {yr:.3f} | {xc:,.1f} | {yc:.3f} |")
            lines.append("")
    md = name_for("genauigkeit_laufzeit", "md")
    open(md, "w").write("\n".join(lines))
    note_inventory(path, "beide", len(set(complete["gpboost"]) | set(complete["xgboost"])), len(SEEDS), METHODS[1:],
                   "Genauigkeit gegen runtime")
    note_inventory(md, "beide", len(set(complete["gpboost"]) | set(complete["xgboost"])), len(SEEDS), METHODS[1:],
                   "Genauigkeit gegen runtime (Tabelle)")
    print("geschrieben", path)


# ------------------------------------------------------------------ 5. Seed-Zufaelligkeit, Plots je Datensatz
def seed_outputs(data, tasks, complete):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    upm, palette, markers = plot_style()
    info = tasks.set_index(["suite", "task"])
    for lib in LIBS:
        lines = header(f"Seed-Zufälligkeit nach {T} Versuchen – {LIB_NAME[lib]}", lib, complete[lib], tasks,
                       extra="- Je Aufgabe und Methode: Standardabweichung (n − 1) über die 5 Seeds des normierten "
                             "Endwerts; Tabelle = Mittel über die Aufgaben. Default hat keinen Seed.")
        for group in ("alle", "Regression", "Klassifikation"):
            keys = group_keys(tasks, complete[lib], group)
            lines += [f"## {group} ({len(keys)} Aufgaben)", "", "| Metrik | " + " | ".join(METHODS[1:]) + " |",
                      "|---|" + "---:|" * (len(METHODS) - 1)]
            for metric, (_, classification, _) in METRICS.items():
                mk = usable(data, lib, [k for k in keys if info.loc[k, "classification"] == classification], metric)
                if not mk:
                    continue
                curves = normalized_curves(data, lib, mk, metric)
                sd = {m: curves[m][..., -1].std(axis=1, ddof=1).mean() for m in METHODS[1:]}
                lines.append(f"| {metric} ({len(mk)}) | " + " | ".join(f"{sd[m]:.3f}" for m in METHODS[1:]) + " |")
            lines.append("")
        md = name_for(f"seeds_{lib}", "md")
        open(md, "w").write("\n".join(lines))
        note_inventory(md, lib, len(complete[lib]), len(SEEDS), METHODS[1:], "Seed-Streuung")
        # Plots je Datensatz: R2 bzw. Accuracy (roh), Mittel ueber Seeds +- 1.96 SE ueber Seeds
        path = name_for(f"plots_je_datensatz_{lib}", "pdf")
        keys = sorted(complete[lib])
        per_page = 6
        with PdfPages(path) as pdf:
            for start in range(0, len(keys), per_page):
                fig, axes = plt.subplots(3, 2, figsize=(8.27, 11.0))
                for ax, key in zip(axes.ravel(), keys[start:start + per_page]):
                    metric = "Accuracy" if info.loc[key, "classification"] else "R2"
                    c = task_curves(data, lib, key, metric)
                    for i, m in enumerate(METHODS[1:], 1):
                        arr = c[m]
                        mean, se = arr.mean(axis=0), arr.std(axis=0, ddof=1) / np.sqrt(arr.shape[0])
                        x = x_of(m, len(mean))
                        ax.plot(x, mean, color=palette[i - 1], linewidth=1.2, label=m)
                        ax.fill_between(x, mean - Z * se, mean + Z * se, color=palette[i - 1], alpha=0.12)
                    ax.axhline(float(c["Default"].ravel()[0]), color=palette[-1], linestyle="-.", linewidth=1.2,
                               label="Default")
                    ax.set_xlim(START, T - 1)
                    ax.set_title(f"{key[0]}_{key[1]} {info.loc[key, 'name'][:30]} ({metric})", fontsize=8)
                    ax.tick_params(labelsize=7)
                for ax in axes.ravel()[len(keys[start:start + per_page]):]:
                    ax.axis("off")
                h, l = axes.ravel()[0].get_legend_handles_labels()
                fig.legend(h, l, loc="lower center", ncol=5, fontsize=7)
                fig.suptitle(f"{LIB_NAME[lib]}: Test-Score je Datensatz (roh, Mittel über die 5 Seeds ±1,96·SE über "
                             f"die Seeds), Seiten {start // per_page + 1}/{(len(keys) + per_page - 1) // per_page}"
                             f"{'; VORLÄUFIG' if TAG else ''}", fontsize=8)
                plt.tight_layout(rect=(0, 0.04, 1, 0.97))
                pdf.savefig(fig)
                plt.close(fig)
        note_inventory(path, lib, len(keys), len(SEEDS), METHODS, "Plots je Datensatz (Anhang)")
        print("geschrieben", md, path)


# ------------------------------------------------------------------ 6. SHAP
def shap_rows(args):
    path, suite, task, method = args
    if not os.path.exists(path):
        return None
    frame = pd.read_csv(path, usecols=lambda c: c in HP + ["val_score", "fold"])
    return frame.assign(suite=suite, task=task, method=method)


SHAP_SAMPLE_SEED = 0


def write_json(path, obj):
    """Atomar schreiben (tmp, dann umbenennen); numpy-Zahlen als Python-Zahlen."""
    with open(path + ".tmp", "w") as handle:
        json.dump(obj, handle, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(path + ".tmp", path)


def read_json(path):
    """Inhalt oder None (fehlt oder unlesbar, z. B. nach einem Abbruch beim Schreiben)."""
    try:
        with open(path) as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def shap_analysis(tasks, complete, n_trials, n_rows_shap, jobs, libs=LIBS, shap_method="treeexplainer"):
    import gpboost as gpb
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap
    from ConfigSpace import ConfigurationSpace, Integer
    from smac import Scenario
    from smac.facade.hyperparameter_optimization_facade import HyperparameterOptimizationFacade as HPOFacade
    from sklearn.model_selection import train_test_split
    info = tasks.set_index(["suite", "task"])
    lines = header(f"SHAP: Wichtigkeit der Hyperparameter (Meta-Datensatz, Seed {SHAP_SEED})", "beide",
                   sorted(set(complete["gpboost"]) | set(complete["xgboost"])), tasks, methods=METHODS[1:],
                   extra=(
        f"- Meta-Datensatz je Bibliothek und Aufgabenart: alle gespeicherten Versuche aller 9 HPO-Methoden (ohne "
        f"Default) aller vollständigen Aufgaben, nur Seed {SHAP_SEED}, alle 5 Folds. Hyperband/BOHB/DEHB: nur die 11 "
        "gespeicherten Überlebenden je Fold. Merkmale: " + ", ".join(HP) + " (ohne runtime; max_depth und lambda_l1 "
        "sind konstant und fallen weg).\n"
        "- Zielgrösse: Validierungsverlust val_score (Regression RMSE, Klassifikation Fehlerrate 1 − Accuracy) je "
        "Datensatz normiert wie im Rest der Arbeit (ADTM für Verlustmasse, wo kleiner besser ist, vgl. RMSE/Log Loss "
        "in den Tabellen): y = min(1, (val_score − min_k) / (Q90_k − min_k)), min_k und Q90_k = Minimum und "
        "90-%-Quantil von val_score über alle Zeilen des Datensatzes k im Meta-Datensatz (alle 9 Methoden, Seed "
        f"{SHAP_SEED}, 5 Folds). Das 10-%-Quantil nimmt ADTM nur für Scores, bei denen grösser besser ist "
        "(R2/Accuracy: (s − Q10)/(max − Q10)); für einen Verlust ist die gespiegelte Form mit Minimum und Q90 die "
        "gleiche Normierung. Folge: die schlechtesten 10 % der Versuche je Datensatz liegen bei y = 1. Datensätze "
        "mit Q90_k = min_k (keine Spannweite) fallen weg und werden genannt.\n"
        f"- Modell wie das Originalskript model_gp_boosting.py (Commit a19b4ff): SMAC (HPOFacade, deterministic, "
        f"n_trials = {n_trials}{' – TESTLAUF, Original 135' if n_trials != 135 else ''}, seed = 620176 wie SEED = "
        "seeds[12] im Original) tunt gpb.train ohne Zufallseffekt auf einer 80/20-Aufteilung (train_test_split, "
        "random_state = 42, nicht nach Datensätzen gruppiert), num_boost_round = 1000, early_stopping_rounds = 20, "
        "Kriterium RMSE; Suchraum wie create_param_space(try_num_leaves): learning_rate [0.001, 1], min_data_in_leaf "
        "[1, 1000], lambda_l2 [0, 100], max_bin [255, 10000], bagging_fraction [0.5, 1], feature_fraction [0.5, 1], "
        "num_leaves [2, 1024] (Integer), max_depth = −1, objective regression. Endmodell: gpb.train mit der besten "
        "Konfiguration und ihrem best_iteration auf allen Zeilen mit GPModel(group_data = Datensatz, likelihood = "
        "gaussian) = gruppierter Zufallsachsenabschnitt je Datensatz. SHAP: shap.TreeExplainer(booster)."
        f"shap_values auf {'allen Zeilen' if not n_rows_shap else f'einer Zufallsstichprobe von {n_rows_shap} Zeilen (random_state 0)'}.\n"
        "- Kerne: im Original nicht gesetzt (GPBoost-Standard = alle Kerne) – unbekannt, mit wie vielen gerechnet "
        "wurde; hier ebenfalls nicht gesetzt.\n"
        "- Abweichungen vom Originalskript: Zielgrösse val_score normiert (Original: test_score = R2/Accuracy, "
        "entgegen dem Artikeltext); ohne runtime als Merkmal (Original: runtime blieb als Merkmal); nur Strategie "
        "num_leaves (Original: alle Strategien); Daten des Hauptlaufs (log-Skalen, 345 Aufgaben, 9 Methoden)."))
    for lib in libs:
        req = []
        for key in sorted(complete[lib]):
            for m in METHODS[1:]:
                req.append((path_for(lib, key[0], key[1], m, SHAP_SEED), key[0], key[1], m))
        with ProcessPoolExecutor(jobs) as pool:
            frames = [f for f in pool.map(shap_rows, req, chunksize=32) if f is not None]
        meta = pd.concat(frames, ignore_index=True)
        meta["classification"] = [info.loc[(s, t), "classification"] for s, t in zip(meta["suite"], meta["task"])]
        for classification, label in ((False, "Regression"), (True, "Klassifikation")):
            part = meta[meta["classification"] == classification].copy()
            part["group"] = part["suite"].astype(str) + "_" + part["task"].astype(str)
            low = part.groupby("group")["val_score"].transform("min")
            high = part.groupby("group")["val_score"].quantile(0.9)
            high = part["group"].map(high)
            flat = sorted(part.loc[~(high > low), "group"].unique())
            part["y"] = np.minimum((part["val_score"] - low) / (high - low), 1.0)
            part = part[(high > low) & np.isfinite(part["y"])]
            X, y, g = part[HP].astype(float), part["y"].to_numpy(), part["group"].to_numpy()
            lines += [f"## {LIB_NAME[lib]}, {label}", "",
                      f"- Meta-Datensatz: {len(part):,} Zeilen, {part['group'].nunique()} Datensätze, Merkmale "
                      f"{len(HP)}; ohne Spannweite ausgelassen: {', '.join(flat) if flat else 'keine'}"]
            t0 = time.time()
            print(f"SHAP {lib} {label}: Meta-Datensatz {len(part):,} Zeilen, {part['group'].nunique()} Datensaetze; "
                  f"ohne Spannweite: {flat}", flush=True)
            X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, random_state=42)
            space = ConfigurationSpace(space={"learning_rate": (0.001, 1.0), "min_data_in_leaf": (1, 1000),
                                              "lambda_l2": (0.0, 100.0), "max_bin": (255, 10000),
                                              "bagging_fraction": (0.5, 1.0), "feature_fraction": (0.5, 1.0),
                                              "max_depth": [-1], "verbose": [-1], "objective": ["regression"],
                                              "metric": ["rmse"]})
            space.add([Integer(name="num_leaves", bounds=(2, 1024))])
            cache = os.path.join(OUT, "shap_cache", f"{lib}_{label}{TAG}")
            os.makedirs(cache, exist_ok=True)
            counter = {"n": 0, "best": np.inf, "t": time.time()}

            def objective(config, seed=0):
                params = dict(config)
                bst = gpb.train(params=params, train_set=gpb.Dataset(X_tr, label=y_tr), num_boost_round=1000,
                                valid_sets=[gpb.Dataset(X_va, label=y_va)], early_stopping_rounds=20,
                                verbose_eval=False)
                pred = bst.predict(data=X_va, pred_latent=False)
                cost = float(np.sqrt(np.mean((y_va - pred) ** 2)))
                counter["n"] += 1
                counter["best"] = min(counter["best"], cost)
                rate = (time.time() - counter["t"]) / counter["n"]
                print(f"  SMAC Versuch {counter['n']}/{n_trials} (in diesem Aufruf): RMSE {cost:.5f}, bester "
                      f"{counter['best']:.5f}, {rate:.0f} s/Versuch, Rest ~{rate * (n_trials - counter['n']) / 3600:.1f} h",
                      flush=True)
                return cost
            out_dir = os.path.join(OUT, f"smac_{lib}_{label}{TAG}")
            scenario = Scenario(space, deterministic=True, n_trials=n_trials, seed=620176, output_directory=out_dir)
            best_file = os.path.join(cache, "smac_bestes.json")
            history = glob.glob(os.path.join(out_dir, "*", "620176", "runhistory.json"))
            done = []
            for h in history:
                r = json.load(open(h))
                trials = [x for x in r["data"] if isinstance(x, dict) and x.get("status", 1) == 1]
                if len(trials) == n_trials and r.get("stats", {}).get("finished", n_trials) >= n_trials:
                    done.append((r, trials))
            def refit(config):
                """best_iteration und Validierungs-RMSE der Konfiguration (ein Fit wie in SMAC, deterministisch)."""
                fit = gpb.train(params=config, train_set=gpb.Dataset(X_tr, label=y_tr), num_boost_round=1000,
                                valid_sets=[gpb.Dataset(X_va, label=y_va)], early_stopping_rounds=20,
                                verbose_eval=False)
                return max(1, int(fit.best_iteration)), float(np.sqrt(np.mean((y_va - fit.predict(
                    data=X_va, pred_latent=False)) ** 2)))

            def same(a, b):
                return abs(a - b) <= 1e-9 * max(1.0, abs(b))
            candidates = []
            saved = read_json(best_file)
            if saved and saved.get("n_trials") == n_trials and saved.get("rows") == len(X):
                candidates.append((saved["config"], saved["cost"], f"Zwischenergebnis {best_file}"))
            for r, trials in done:
                top = min(trials, key=lambda x: x["cost"])
                candidates.append((r["configs"][str(top["config_id"])], float(top["cost"]),
                                   f"vorhandene runhistory ({len(trials)} Versuche)"))
            best = None
            for config, cost, source in candidates:
                it, check = refit(config)
                if same(check, cost):
                    best, smac_cost, best_iter, check_cost = config, cost, it, check
                    print(f"  SMAC: {source} übernommen (nicht neu gerechnet); Validierungs-RMSE bestätigt", flush=True)
                    break
                print(f"  SMAC: {source} passt nicht zu diesen Daten (RMSE {check:.6f} statt {cost:.6f}, z. B. "
                      "andere Zielgrösse) -> nicht verwendet", flush=True)
            if best is None:
                smac = HPOFacade(scenario, objective, overwrite=bool(done),
                                 logging_level=40)   # ohne passende fertige runhistory: Abbruch fortsetzen
                incumbent = smac.optimize()
                best = {k: (v.item() if hasattr(v, "item") else v) for k, v in dict(incumbent).items()}
                smac_cost = float(smac.runhistory.get_cost(incumbent))
                best_iter, check_cost = refit(best)
                if not same(check_cost, smac_cost):
                    print(f"  WARNUNG: Validierungs-RMSE {check_cost:.8f} statt {smac_cost:.8f} (SMAC)", flush=True)
            t_smac = time.time() - t0
            print(f"  SMAC fertig nach {t_smac:,.0f} s (best_iteration {best_iter})", flush=True)
            write_json(best_file, dict(config=best, cost=smac_cost, n_trials=n_trials, best_iteration=best_iter,
                                       check_cost=check_cost, rows=len(X)))
            import hashlib
            digest = hashlib.sha1((json.dumps(best, sort_keys=True) + f"{check_cost:.12g}").encode()).hexdigest()[:8]
            run_key = f"{n_trials}v_{best_iter}it_{len(X)}z_{digest}"   # Zwischenergebnisse gehoeren zu genau diesem Modell
            model_file = os.path.join(cache, f"endmodell_{run_key}.json")
            cov_file = os.path.join(cache, f"endmodell_{run_key}_kovarianz.json")
            cov = read_json(cov_file)
            if os.path.exists(model_file) and cov is not None:
                bst = gpb.Booster(model_file=model_file)
                print(f"  Endmodell aus {model_file} geladen", flush=True)
            else:
                model = gpb.GPModel(group_data=g, likelihood="gaussian")
                bst = gpb.train(params=best, train_set=gpb.Dataset(X, label=y), gp_model=model,
                                num_boost_round=best_iter, verbose_eval=False)
                cov = {k: float(v) for k, v in model.get_cov_pars().iloc[0].to_dict().items()}
                bst.save_model(model_file + ".tmp")
                os.replace(model_file + ".tmp", model_file)
                write_json(cov_file, cov)                      # zuletzt: erst dann gilt das Endmodell als fertig
            t_fit = time.time() - t0 - t_smac
            print(f"  Endmodell mit Zufallseffekt fertig nach {t_fit:,.0f} s", flush=True)
            sample = X if not n_rows_shap or n_rows_shap >= len(X) else X.sample(n_rows_shap, random_state=SHAP_SAMPLE_SEED)
            chunks, chunk = [], 10000
            explainer = shap.TreeExplainer(bst) if shap_method == "treeexplainer" else None
            t_s = time.time()
            for i, begin in enumerate(range(0, len(sample), chunk)):
                f = os.path.join(cache, f"shap_{run_key}_{shap_method}_{len(sample)}s{SHAP_SAMPLE_SEED}_{i:04d}.npy")
                if os.path.exists(f):
                    chunks.append(np.load(f))
                    continue
                part_x = sample.iloc[begin:begin + chunk]
                if explainer is not None:
                    v = explainer.shap_values(part_x)
                else:
                    v = np.asarray(bst.predict(data=part_x, pred_contrib=True, ignore_gp_model=True))[:, :len(HP)]
                np.save(f + ".tmp.npy", v)
                os.replace(f + ".tmp.npy", f)
                chunks.append(v)
                done_rows = begin + len(part_x)
                rate = (time.time() - t_s) / done_rows
                print(f"  SHAP {done_rows:,}/{len(sample):,} Zeilen ({done_rows / len(sample):.0%}), Rest "
                      f"~{rate * (len(sample) - done_rows) / 3600:.1f} h", flush=True)
            values = np.vstack(chunks)
            t_shap = time.time() - t0 - t_smac - t_fit
            print(f"  SHAP fertig nach {t_shap:,.0f} s", flush=True)
            mean_abs = pd.Series(np.abs(values).mean(axis=0), index=HP).sort_values(ascending=False)
            plt.figure()
            shap.summary_plot(values, sample, plot_size=(12, 3.5), show=False,
                              feature_names=[f"{c}: {mean_abs[c]:.3f}" for c in sample.columns])
            plt.title(f"{LIB_NAME[lib]}, {label}: {part['group'].nunique()} Datensätze, Seed {SHAP_SEED}, "
                      f"{len(part):,} Versuche{'; VORLÄUFIG' if TAG else ''}"
                      f"{'; TESTLAUF SMAC ' + str(n_trials) + ' Versuche' if n_trials != 135 else ''}", fontsize=9)
            path = name_for(f"shap_{lib}_{label}", "pdf")
            plt.savefig(path, bbox_inches="tight")
            plt.close("all")
            lines += [f"- SMAC: {n_trials} Versuche, beste Konfiguration {best}, best_iteration {best_iter}, "
                      f"Validierungs-RMSE {smac_cost:.4f}; Rechenzeit dieses Aufrufs {time.time() - t0:,.0f} s "
                      f"(SMAC {t_smac:,.0f} s, Endmodell {t_fit:,.0f} s, SHAP {t_shap:,.0f} s; Zwischenergebnisse in "
                      f"{cache})",
                      f"- Varianzparameter (Zufallsachsenabschnitt je Datensatz, Fehler): {cov}",
                      f"- SHAP auf {len(sample):,} Zeilen"
                      + (f" (feste Zufallsstichprobe, random_state {SHAP_SAMPLE_SEED})" if len(sample) < len(X) else
                         " (alle Zeilen wie im Original)")
                      + (", berechnet mit shap.TreeExplainer wie im Original" if shap_method == "treeexplainer" else
                         ", berechnet mit GPBoost Booster.predict(pred_contrib=True, ignore_gp_model=True): dieselben "
                         "TreeSHAP-Werte (path-dependent) wie shap.TreeExplainer, geprüft: max. Abweichung 1,8e-15, "
                         "aber mehrkernig")
                      + f"; Plot {os.path.basename(path)}", "",
                      "| Hyperparameter | mittlerer \\|SHAP\\| |", "|---|---:|"]
            lines += [f"| {k} | {v:.4f} | " for k, v in mean_abs.items()]
            lines += ["", f"Grösstes / kleinstes mittleres \\|SHAP\\|: {mean_abs.max() / mean_abs.min():.2f}", ""]
            note_inventory(path, lib, part["group"].nunique(), 1, METHODS[1:], f"SHAP {label}")
            print("geschrieben", path, f"({time.time() - t0:,.0f} s)")
    md = name_for("shap", "md")
    open(md, "w").write("\n".join(lines))
    note_inventory(md, "beide", len(set(complete["gpboost"]) | set(complete["xgboost"])), 1, METHODS[1:], "SHAP")


# ------------------------------------------------------------------ 7. Rechenaufwand
def parse_rss_gb(value):
    if not value:
        return 0.0
    unit = {"K": 1e-6, "M": 1e-3, "G": 1.0, "T": 1e3}.get(value[-1], 1e-9)
    return float(value[:-1] if value[-1] in "KMGT" else value) * unit


def sacct_main(path):
    """{(Job-ID, Array-Index): (Zustand, Sekunden)} der Hauptzeilen; OOM auch aus den Schritten."""
    out = {}
    for row in open(path):
        f = row.rstrip("\n").split("|")
        if len(f) < 3:
            continue
        job, state, elapsed = f[0], (f[1].split() or ["?"])[0], f[2]
        base = job.split(".")[0]
        array_id, _, index = base.partition("_")
        if not index.isdigit():
            continue
        key = (array_id, int(index))
        if "." not in job:
            prev = out.get(key, (None, 0))[0]
            out[key] = ("OUT_OF_MEMORY" if prev == "OUT_OF_MEMORY" else state, int(elapsed or 0))
        elif state.startswith("OUT_OF_ME"):
            out[key] = ("OUT_OF_MEMORY", out.get(key, (None, 0))[1])
    return out


def hours_per_method():
    """Kernstunden je Methode: sacct-Versuch -> Abgabe (submitted.tsv) -> idx-Datei (Zeile i = Array-Index i) ->
    Zeile von jobs.tsv (gpb_alle) bzw. Buendel (xgb_alle, xgb_default100, buendel.tsv) -> Methoden. Buendel mit
    mehreren Methoden: eigene Kategorie 'gemischt' (ihre Zeit ist nicht sicher aufteilbar)."""
    lines = ["## Kernstunden je Methode (alle Versuche, auch fehlgeschlagene)", "",
             "Zuordnung: Array-Index i einer Abgabe = Zeile i+1 der idx-Datei aus jobs_paper/<lauf>/submitted.tsv; "
             "gpb_alle: Zeile von jobs.tsv (ein Job = eine Methode, exakt); xgb_alle/xgb_default100: Bündelnummer -> "
             "Zeilen aus buendel.tsv. Bündel mit Zeilen verschiedener Methoden zählen als „gemischt“: ihre Zeit "
             "lässt sich nicht sicher auf die Methoden aufteilen. Versuche ohne lesbare idx-Datei: „Zuordnung "
             "unbekannt“.", ""]
    for label, run in (("GPBoost (gpb_alle)", "gpb_alle"), ("XGBoost (xgb_alle)", "xgb_alle"),
                       ("XGBoost-Default (xgb_default100)", "xgb_default100")):
        sacct, subs = f"sacct_{run}.tsv", f"jobs_paper/{run}/submitted.tsv"
        if not (os.path.exists(sacct) and os.path.getsize(sacct) and os.path.exists(subs)):
            lines += [f"- {label}: sacct oder submitted.tsv fehlt", ""]
            continue
        jobs = pd.read_csv(f"jobs_paper/{run}/jobs.tsv", sep="\t", header=None,
                           names=["method", "seed", "suite", "task", "trials", "folder", "flags"])
        bundle_file = f"jobs_paper/{run}/buendel.tsv"
        bundles = None
        if os.path.exists(bundle_file):
            b = pd.read_csv(bundle_file, sep="\t")
            bundles = {int(r.buendel): [int(x) for x in str(r.zeilen).split(",")] for r in b.itertuples()}
        idx_of, missing_idx = {}, set()
        for row in open(subs):
            f = row.rstrip("\n").split("\t")
            if len(f) < 2:
                continue
            job_id, idx = f[0].split(";")[0], f[1]
            if os.path.exists(idx):
                idx_of[job_id] = [int(x) for x in open(idx).read().split()]
            else:
                missing_idx.add(idx)
        hours, counts = defaultdict(float), Counter()
        for (job_id, i), (state, sec) in sacct_main(sacct).items():
            entries = idx_of.get(job_id)
            if entries is None or i >= len(entries):
                cat = "Zuordnung unbekannt"
            else:
                lines_ = bundles.get(entries[i], []) if bundles is not None else [entries[i]]
                methods = {jobs.loc[l - 1, "method"] for l in lines_ if 0 < l <= len(jobs)}
                cat = ({v: k for k, v in CODE.items()}.get(methods.pop(), "?") if len(methods) == 1
                       else ("gemischt" if methods else "Zuordnung unbekannt"))
            hours[cat] += sec / 3600
            counts[cat] += 1
        total = sum(hours.values())
        lines += [f"### {label}", "",
                  f"idx-Dateien vorhanden für {len(idx_of)} Abgaben; fehlend {len(missing_idx)}"
                  + (f" (z. B. {sorted(missing_idx)[:2]})" if missing_idx else ""), "",
                  "| Methode | Versuche | Kernstunden | Anteil |", "|---|---:|---:|---:|"]
        order = [m for m in METHODS if m in hours] + [c for c in ("gemischt", "Zuordnung unbekannt", "?") if c in hours]
        lines += [f"| {c} | {counts[c]:,} | {hours[c]:,.1f} | {hours[c] / total:.1%} |" for c in order]
        lines += [f"| Summe | {sum(counts.values()):,} | {total:,.1f} | 100 % |", ""]
    return lines


def effort(tasks):
    runs = {"GPBoost (gpb_alle)": "gpb_alle", "XGBoost (xgb_alle)": "xgb_alle",
            "XGBoost-Default (xgb_default100)": "xgb_default100"}
    lines = header("Rechenaufwand aus sacct (Hauptlauf, Welle 1)", "beide", list(zip(tasks.suite, tasks.task)), tasks,
                   extra="- Quelle: sacct_<lauf>.tsv (JobID|State|ElapsedRaw|MaxRSS|ReqMem|Partition, mit Schritten), "
                         "erzeugt auf Euler aus den Job-IDs in jobs_paper/<lauf>/submitted.tsv; alle Versuche inkl. "
                         "Wiederholungen und Fehlschläge. Kernstunden = ElapsedRaw der Hauptzeile × 1 Kern / 3600 (alle "
                         "Jobs mit --cpus-per-task=1). MaxRSS = Maximum über die Schritte. Der refill-Daemon und die "
                         "alten Läufe (Results_paper, Results_gpb), deren Ergebnisse für die 59 alten Aufgaben "
                         "wiederverwendet werden, sind nicht enthalten.")
    lines += ["| Lauf | Versuche | Kernstunden | COMPLETED | OUT_OF_MEMORY | TIMEOUT | NODE_FAIL | FAILED | CANCELLED "
              "| andere | MaxRSS > 32 GB |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, run in runs.items():
        path = f"sacct_{run}.tsv"
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            lines.append(f"| {label} | {path} fehlt oder leer | | | | | | | | | |")
            continue
        main, rss = {}, defaultdict(float)
        for row in open(path):
            f = row.rstrip("\n").split("|")
            if len(f) < 4:
                continue
            job, state, elapsed, maxrss = f[0], (f[1].split() or ["?"])[0], f[2], f[3]
            base = job.split(".")[0]
            if "." not in job:
                main[base] = (state, int(elapsed or 0))
            rss[base] = max(rss[base], parse_rss_gb(maxrss))
            if state.startswith("OUT_OF_ME") and base in main:
                main[base] = ("OUT_OF_MEMORY", main[base][1])
        states = Counter(s for s, _ in main.values())
        known = ("COMPLETED", "OUT_OF_MEMORY", "TIMEOUT", "NODE_FAIL", "FAILED", "CANCELLED")
        other = sum(n for s, n in states.items() if s not in known)
        hours = sum(e for _, e in main.values()) / 3600
        over = sum(1 for b in main if rss[b] > 32)
        lines.append(f"| {label} | {len(main):,} | {hours:,.0f} | " + " | ".join(f"{states.get(s, 0):,}" for s in known)
                     + f" | {other:,} | {over} |")
    lines += ["", "Versuche = Slurm-Array-Aufgaben (bei xgb_alle Bündel, bei gpb_alle Einzeljobs). Zustand der "
              "Hauptzeile; OUT_OF_MEMORY auch, wenn nur ein Schritt OOM meldet.", ""]
    lines += ["## Bündel mit OOM bei 32 GB oder MaxRSS über 32 GB (xgb_alle, aus bericht_xgb_final.txt)", ""]
    if os.path.exists("bericht_xgb_final.txt"):
        text = open("bericht_xgb_final.txt").read()
        found = re.findall(r"Buendel (\d+) (\S+) (\d+) GB MaxRSS ([\d.]+) GB: \[(.*?)\]", text)
        names = tasks.set_index(["suite", "task"])["name"]
        per = defaultdict(lambda: dict(versuche=0, rss=0.0, wer=set()))
        for b, job, mem, rss, what in found:
            per[b]["versuche"] += 1
            per[b]["rss"] = max(per[b]["rss"], float(rss))
            for s, t, m in re.findall(r"\(np\.int64\((\d+)\), np\.int64\((\d+)\), '(\w+)'\)", what):
                per[b]["wer"].add(f"{s}_{t} {names.get((int(s), int(t)), '?')} {m}")
        head = next((l for l in text.splitlines() if l.startswith("OOM bei")), "")
        lines += [f"Zusammenfassung im Bericht: {head}", "", "| Bündel | OOM-Versuche ≥ 32 GB | grösstes MaxRSS (GB) | "
                  "Aufgabe, Methode |", "|---|---:|---:|---|"]
        for b, v in sorted(per.items(), key=lambda kv: int(kv[0])):
            lines.append(f"| {b} | {v['versuche']} | {v['rss']:.1f} | {'; '.join(sorted(v['wer']))} |")
        status = text.splitlines()[0] if text else ""
        lines += ["", f"Stand im Bericht: {status}", ""]
    else:
        lines.append("bericht_xgb_final.txt fehlt.")
    lines += hours_per_method()
    md = name_for("aufwand", "md")
    open(md, "w").write("\n".join(lines))
    note_inventory(md, "beide", len(tasks), len(SEEDS), METHODS, "Rechenaufwand (sacct)")
    print("geschrieben", md)


# ------------------------------------------------------------------ Hauptprogramm
def missing_report(tasks, missing, complete):
    names = tasks.set_index(["suite", "task"])["name"]
    for lib in LIBS:
        rows = [m for m in missing if m[0] == lib]
        incomplete = sorted({(m[1], m[2]) for m in rows})
        lines = [f"# Fehlende oder unvollständige Ergebnisse – {LIB_NAME[lib]}", "",
                 f"Vollständig: {len(complete[lib])} von {len(tasks)} Aufgaben (alle 10 Methoden × 5 Seeds). "
                 f"Unvollständig: {len(incomplete)} Aufgaben, {len(rows)} Kurven.", "",
                 "| Aufgabe | Methode | Seed | Grund |", "|---|---|---:|---|"]
        lines += [f"| {s}_{t} {names.get((s, t), '')} | {m} | {seed} | {why} |" for _, s, t, m, seed, why in rows]
        path = name_for(f"fehlend_{lib}", "md")
        open(path, "w").write("\n".join(lines) + "\n")
        print(f"{LIB_NAME[lib]}: {len(complete[lib])} von {len(tasks)} Aufgaben vollständig; fehlend: "
              + ", ".join(f"{s}_{t} {names.get((s, t), '')}" for s, t in incomplete[:10]))


def write_inventory():
    path = name_for("hilfstabelle_inhalte", "md")
    frame = pd.DataFrame(INVENTORY)
    lines = ["# Hilfstabelle: Inhalt der Ausgabedateien", "",
             f"{'VORLÄUFIG (Testmodus)' if TAG else 'Final'}; Seeds {', '.join(map(str, SEEDS))}; T = {T}.", "",
             "| Datei | Bibliothek | Aufgaben | Seeds | Methoden | Inhalt |", "|---|---|---:|---:|---:|---|"]
    lines += [f"| {r.datei} | {r.bibliothek} | {r.aufgaben} | {r.seeds} | {r.methoden} | {r.inhalt} |"
              for r in frame.itertuples()]
    open(path, "w").write("\n".join(lines) + "\n")
    print("geschrieben", path)


def main(argv=None):
    global TAG, OUT
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--nur", default="tabellen,elo,plots,laufzeit,seeds,shap,aufwand")
    parser.add_argument("--shap_versuche", type=int, default=135, help="SMAC-Versuche fuer das Meta-Modell (Original 135)")
    parser.add_argument("--shap_zeilen", type=int, default=0, help="SHAP auf so vielen Zeilen (0 = alle wie im Original)")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--out", default=OUT, help="Ausgabeordner (Standard auswertung)")
    parser.add_argument("--shap_lib", default="gpboost,xgboost", help="Reihenfolge der Bibliotheken fuer SHAP")
    parser.add_argument("--shap_methode", choices=("treeexplainer", "pred_contrib"), default="treeexplainer",
                        help="treeexplainer wie im Original (1 Kern) oder GPBoost pred_contrib (gleiche Werte, mehrkernig)")
    args = parser.parse_args(argv)
    parts = set(args.nur.split(","))
    TAG = "" if args.final else "_VORLÄUFIG"
    OUT = args.out
    os.makedirs(OUT, exist_ok=True)
    tasks = tasks_table()
    counts = tasks.groupby("sammlung").size().to_dict()
    print("Aufgaben:", len(tasks), counts, "Regression", int((~tasks.classification).sum()))
    t0 = time.time()
    data, missing = load_all(tasks, args.jobs)
    print(f"eingelesen: {len(data):,} Kurven in {time.time() - t0:,.0f} s; fehlend/unvollständig {len(missing)}")
    complete = {lib: complete_tasks(data, tasks, lib) for lib in LIBS}
    if args.final and any(len(complete[lib]) < len(tasks) for lib in LIBS):
        for lib in LIBS:
            print(f"{LIB_NAME[lib]}: {len(complete[lib])} von {len(tasks)} vollständig")
        sys.exit("--final: noch nicht alle 345 Aufgaben x 10 Methoden x 5 Seeds vollständig -> Abbruch "
                 "(ohne --final: Testmodus)")
    missing_report(tasks, missing, complete)
    if "tabellen" in parts or "plots" in parts:
        tables(data, tasks, complete)
    if "elo" in parts:
        elo_tables(data, tasks, complete)
    if args.final and ("tabellen" in parts or "elo" in parts):     # Sensitivitaet nur im finalen Lauf
        reduced = {lib: [k for k in complete[lib] if k not in OHNE4] for lib in LIBS}
        if "tabellen" in parts:
            tables(data, tasks, reduced, ["alle", "Klassifikation"], "_ohne4", OHNE4_NOTE)
        if "elo" in parts:
            elo_tables(data, tasks, reduced, ["alle", "Klassifikation"], "_ohne4", OHNE4_NOTE, joint=False)
    if "plots" in parts:
        trial_plots(data, tasks, complete)
    if "laufzeit" in parts:
        runtime_plots(data, tasks, complete)
    if "seeds" in parts:
        seed_outputs(data, tasks, complete)
    if "aufwand" in parts:
        effort(tasks)
    if "shap" in parts:
        shap_analysis(tasks, complete, args.shap_versuche, args.shap_zeilen, args.jobs,
                      [l for l in args.shap_lib.split(",") if l in LIBS], args.shap_methode)
    write_inventory()


if __name__ == "__main__":
    main()
