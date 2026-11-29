"""buendel_bericht.py -- Fehlversuche der Buendel-Laeufe (xgb_alle): aufgegebene Buendel, Ursache, Speicherbedarf.

Liest nur (submitted.tsv, buendel.tsv, jobs.tsv, sacct mit MaxRSS, squeue, Logs); schreibt nur mit --messung.

  Aufgegebene Buendel   je Buendel die Zeilen (Methode, Seed, Aufgabe, Fold, Dateistand) und alle Versuche
                        (Job-ID, Partition, Zeitlimit, Speicher, Zustand, Laufzeit, MaxRSS) mit Ursache:
                          leiter      OOM, groesster Versuch < 32 GB (Versuche reichten nicht fuer die Leiter)
                          ueber_32    OOM bei 32 GB (Buendel gehen weiter auf 64 und 128 GB)
                          ueber_128   OOM bei 128 GB (mehr gibt die Leiter nicht: Ausnahme, SUCHRAEUME_XGB_CAT.md)
                          timeout_120 TIMEOUT in normal.120h
                          fehler      FAILED/andere (Log-Auszug .err)
                          gemischt    sonst (z. B. OOM und TIMEOUT abwechselnd)
  Uebersicht            Fehlversuche nach Zustand, OOM nach angefordertem Speicher, TIMEOUT nach Partition; wie viele
                        weitere Versuche die aufgegebenen Buendel mit Verdopplung bis 32 GB noch brauchen
  --messung             schreibt jobs_paper/<lauf>/speicher_gemessen.tsv: je (Aufgabe, Methode) groesstes MaxRSS
                        (COMPLETED/TIMEOUT ab 5 min), groesster Speicher mit OOM, laengstes Zeitlimit mit TIMEOUT;
                        Messungen eines Buendels gelten fuer alle seine (Aufgabe, Methode). refill.py hebt damit den
                        Startplan der Buendel an (watch_paper.raise_plan, nie senken).

Aufruf (Euler, ~/HPOTreeBoosting, .venv aktiv):
    python buendel_bericht.py --max_versuche 6               # Bericht Welle 1 (Grenze wie beim laufenden Daemon)
    python buendel_bericht.py --max_versuche 6 --wellen 1 2  # andere Wellen
    python buendel_bericht.py --max_versuche 6 --alle        # zusaetzlich jedes Buendel mit OOM bei 32 GB
    python buendel_bericht.py --messung                      # speicher_gemessen.tsv schreiben
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

import speicher
import watch_paper as wp

TOP = speicher.MEM_STEPS[-1]            # Ursache ueber_32
BIG = speicher.BUNDLE_STEPS[-1]          # hoechste Stufe der Buendel (128 GB), Ursache ueber_128


def steps_needed(mem_oom, top=BIG):
    """Weitere OOM-Versuche mit Verdopplung (escalate double_oom), bis top GB versucht sind (0, wenn schon)."""
    n, mem = 0, float(mem_oom)
    while mem < top - 1e-9:
        mem = speicher.double_step(mem)
        n += 1
    return n


def cause(tries):
    """Ursache aus den beendeten Versuchen (siehe Kopf)."""
    bad = [a for a in tries if a["state"] and not wp.never_ran(a) and a["state"] != "COMPLETED"]
    states = {a["state"] for a in bad}
    ooms = [a["mem"] for a in bad if a["state"] == "OUT_OF_MEMORY"]
    if states == {"OUT_OF_MEMORY"}:
        return "ueber_128" if max(ooms) >= BIG - 1e-9 else "ueber_32" if max(ooms) >= TOP - 1e-9 else "leiter"
    if states == {"TIMEOUT"} and any(a["partition"] == wp.PARTITIONS[-1][0] for a in bad):
        return "timeout_120"
    if states and states <= {"FAILED", "CANCELLED", "NODE_FAIL", "BOOT_FAIL"}:
        return "fehler"
    if ooms and max(ooms) >= BIG - 1e-9:
        return "ueber_128"
    if ooms and max(ooms) >= TOP - 1e-9:
        return "ueber_32"
    return "gemischt"


def log_tail(run, attempt, n=3):
    """Letzte Fehlerzeilen der .err-Datei eines Versuchs."""
    path = wp.JOBS / "logs" / f"hpo-{run}_{attempt['id']}_{attempt['index']}.err"
    if not path.exists():
        return [f"(kein Log {path})"]
    keys = ("Error", "FEHLER", "ABBRUCH", "Killed", "oom", "CANCELLED", "Traceback")
    lines = [l.strip() for l in path.read_text(errors="replace").splitlines() if any(k in l for k in keys)]
    return lines[-n:] or [f"(nichts Auffaelliges in {path})"]


def hours(seconds):
    return f"{int(seconds) // 3600}:{int(seconds) % 3600 // 60:02d}"


def load(run, max_tries, sacct_text=None):
    """(Buendel klassiert, Zeilen, Versuche je Buendel mit MaxRSS)."""
    table = wp.bundles(run)
    if table is None:
        raise SystemExit(f"{run}: keine buendel.tsv")
    lines = wp.load_jobs(run, lines=True)
    jobs = wp.bundle_jobs(lines, table, run)
    subs = wp.submissions(run)
    text = sacct_text if sacct_text is not None else wp.run_sacct(
        sorted({s["id"] for s in subs}), fmt="JobID,State,MaxRSS,ElapsedRaw", steps=True)
    if text is None:
        raise SystemExit("kein sacct (nur auf Euler)")
    steps = wp.parse_steps(text)
    tries = {}
    for sub in subs:
        for i, bundle in enumerate(sub["lines"][:int(sub["n"] or len(sub["lines"]))]):
            m = steps.get((sub["id"], i), dict(state=None, sekunden=0, rss=0.0, oom=False))
            state = "OUT_OF_MEMORY" if m["oom"] and m["state"] not in wp.QUEUED else m["state"]
            tries.setdefault(bundle, []).append(dict(id=sub["id"], index=i, partition=sub["partition"],
                                                     stunden=sub["stunden"], mem=sub["mem"], state=state,
                                                     sekunden=m["sekunden"], rss=m["rss"]))
    jobs = wp.classify(jobs, tries, max_tries, wp.queued_tasks(wp.queue()), double_oom=True)
    return jobs, lines.set_index("line"), tries


def fold_of(flags):
    parts = str(flags).split()
    return parts[parts.index("--fold") + 1] if "--fold" in parts else "alle"


def report(run, jobs, lines, tries, max_tries, show_all=False):
    gave_up = jobs[jobs["aktion"] == "aufgegeben"]
    counts = Counter(jobs["aktion"])
    print(f"===== {run}: {len(jobs)} Buendel; " + ", ".join(f"{k} {counts.get(k, 0)}" for k in
          ("fertig", "in_schlange", "neu", "wiederholen", "aufgegeben")) + f" (Grenze {max_tries} Versuche) =====")
    causes = Counter()
    for job in gave_up.itertuples():
        t = tries.get(job.line, [])
        why = cause(t)
        causes[why] += 1
        print(f"\nBuendel {job.line} (Welle {job.welle}, Plan {job.partition} {job.zeitlimit} h "
              f"{speicher.fmt(job.mem_gb)} GB), Ursache: {why}")
        for z in job.zeilen:
            r = lines.loc[z]
            print(f"  Zeile {z:6d} {r.method:13s} seed {r.seed:6d} {r.suite}_{r.task} {r['name'][:28]:28s} "
                  f"Fold {fold_of(r.flags)}: {r.datei}")
        for a in t:
            print(f"    Versuch {a['id']}_{a['index']}: {a['partition']:11s} {a['stunden']:3d} h "
                  f"{speicher.fmt(a['mem']):>4s} GB  {str(a['state']):14s} {hours(a['sekunden']):>7s}  "
                  f"MaxRSS {a['rss']:.2f} GB")
        if why in ("fehler", "gemischt") and t:
            for l in log_tail(run, t[-1]):
                print(f"    log: {l[:150]}")
    print(f"\nAufgegeben nach Ursache: {dict(causes)}")
    over = [(b, a) for b, t in tries.items() for a in t
            if a["state"] == "OUT_OF_MEMORY" and float(a["mem"] or 0) >= TOP - 1e-9]
    print(f"OOM bei {speicher.fmt(TOP)} GB oder mehr: {len(over)} Versuche in {len({b for b, _ in over})} Buendeln"
          + (f"; MaxRSS dabei {min(a['rss'] for _, a in over):.1f} bis {max(a['rss'] for _, a in over):.1f} GB"
             if over else ""))
    if show_all:
        for b, a in over:
            keys = sorted({(lines.at[z, 'suite'], lines.at[z, 'task'], lines.at[z, 'method'])
                           for z in jobs.set_index('line').at[b, 'zeilen']})
            print(f"  Buendel {b} {a['id']}_{a['index']} {speicher.fmt(a['mem'])} GB MaxRSS {a['rss']:.1f} GB: {keys}")
    flat = [a for t in tries.values() for a in t if a["state"] and a["state"] != "COMPLETED" and not wp.never_ran(a)]
    print(f"Fehlversuche aller Buendel: {dict(Counter(a['state'] for a in flat))}")
    print("  OOM nach angefordertem Speicher (GB): "
          + ", ".join(f"{speicher.fmt(m)}: {n}" for m, n in sorted(Counter(float(a['mem'] or 0) for a in flat
                                                                           if a['state'] == 'OUT_OF_MEMORY').items())))
    print("  TIMEOUT nach Partition: " + str(dict(Counter(a["partition"] for a in flat if a["state"] == "TIMEOUT"))))
    leiter = [max(float(a["mem"] or 0) for a in tries[j.line] if a["state"] == "OUT_OF_MEMORY")
              for j in gave_up.itertuples() if cause(tries.get(j.line, [])) in ("leiter", "ueber_32")]
    if leiter:
        need = [steps_needed(m) for m in leiter]
        print(f"Ursache leiter/ueber_32: groesster OOM-Versuch {dict(Counter(speicher.fmt(m) for m in leiter))} GB; mit "
              f"Verdopplung bis 128 GB noch hoechstens {max(need)} Versuche -> --max_versuche_lauf "
              f"{run}={max_tries + max(need) + 2} reicht (2 Reserve fuer TIMEOUT/Knotenfehler)")
    done = jobs[jobs["aktion"] == "fertig"]
    rss = [max(a["rss"] for a in tries.get(b, [{"rss": 0.0}])) for b in done["line"]]
    if rss:
        s = pd.Series(rss)
        plan = done["mem_gb"].astype(float).values
        print(f"MaxRSS fertiger Buendel: Median {s.median():.2f} GB, 90 % {s.quantile(.9):.2f}, max {s.max():.2f}; "
              f"Plan war bei {int((s.values * speicher.FACTOR > plan).sum())} von {len(s)} zu klein "
              "(MaxRSS x 1.3 > Startspeicher)")


def measurement_table(jobs, lines, tries):
    """speicher_gemessen.tsv (wp.MEASURED_COLUMNS)."""
    rows = {}
    for job in jobs.itertuples():
        keys = {(int(lines.at[z, "suite"]), int(lines.at[z, "task"]), lines.at[z, "method"]) for z in job.zeilen}
        for a in tries.get(job.line, []):
            rss = a["rss"] if a["state"] in ("COMPLETED", "TIMEOUT") and a["sekunden"] >= wp.MIN_SECONDS else 0.0
            oom = float(a["mem"] or 0) if a["state"] == "OUT_OF_MEMORY" else 0.0
            timeout = int(a["stunden"] or 0) if a["state"] == "TIMEOUT" else 0
            for key in keys:
                old = rows.get(key, dict(buendel=set(), maxrss_gb=0.0, oom_bei=0.0, timeout_h=0))
                old["buendel"].add(job.line)
                old["maxrss_gb"] = max(old["maxrss_gb"], rss)
                old["oom_bei"] = max(old["oom_bei"], oom)
                old["timeout_h"] = max(old["timeout_h"], timeout)
                rows[key] = old
    return pd.DataFrame([dict(suite=k[0], task=k[1], method=k[2], buendel=len(v["buendel"]),
                              maxrss_gb=round(v["maxrss_gb"], 3), oom_bei=v["oom_bei"], timeout_h=v["timeout_h"])
                         for k, v in sorted(rows.items())], columns=wp.MEASURED_COLUMNS)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="xgb_alle")
    parser.add_argument("--max_versuche", type=int, default=6, help="Grenze wie beim Daemon (aufgegeben)")
    parser.add_argument("--alle", action="store_true", help="jedes Buendel mit OOM bei 32 GB auflisten")
    parser.add_argument("--wellen", type=int, nargs="*", default=[1], help="nur diese Wellen berichten (Standard 1)")
    parser.add_argument("--messung", action="store_true", help=f"jobs_paper/<lauf>/{wp.MEASURED} schreiben")
    args = parser.parse_args(argv)
    jobs, lines, tries = load(args.run, args.max_versuche)
    if args.messung:
        table = measurement_table(jobs, lines, tries)
        path = wp.JOBS / args.run / wp.MEASURED
        tmp = path.with_suffix(".tmp")
        table.to_csv(tmp, sep="\t", index=False)
        tmp.replace(path)
        print(f"{path}: {len(table)} (Aufgabe, Methode), davon mit OOM {int((table['oom_bei'] > 0).sum())}, mit "
              f"TIMEOUT {int((table['timeout_h'] > 0).sum())}")
        after = wp.bundle_jobs(lines.reset_index(), wp.bundles(args.run), args.run)
        open_ = ~after["datei"].eq("fertig")
        base = wp.bundles(args.run)
        raised = (after["mem_gb"].values > base["mem_gb"].astype(float).values) & open_.values
        longer = (after["zeitlimit"].values > base["zeitlimit"].values) & open_.values
        print(f"Offene Buendel mit hoeherem Startspeicher: {int(raised.sum())}, mit laengerem Zeitlimit: "
              f"{int(longer.sum())} (von {int(open_.sum())} offenen)")
        return 0
    report(args.run, jobs[jobs["welle"].isin(args.wellen)], lines, tries, args.max_versuche, args.alle)
    return 0


if __name__ == "__main__":
    sys.exit(main())
