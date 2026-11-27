#!/usr/bin/env python3
"""EBSD runs: the Tata Steel grain map of Bourne et al. (243 grains, bourne_cases
case "ebsd"), fitted by our max H_alpha and by their three methods, with the residual
history of every iterate, the convergence and timing statistics of every run, and the
fit errors in grain sizes.

Stiffnesses (--alpha; the same values for ours, FW and the subgradient, which solve the
same projection: dilation t = 1 + alpha):
  bound        0.99 x our bound (eq:regularized-distinct), bourne_cases.distinct_alpha
  practical    0.99 x our estimate (eq:regularized-practical), bourne_cases.practical_alpha
  practical10  10 x our estimate (the setting of the foam, latex/results.tex)
  theirs       alpha = 9, i.e. t = 10 of Bourne 2026 sec. 6.3.2 ("we set t = 10")

Methods (--method):
  ours     max H_alpha with build/benchBourne, sites = targets, start 0, volume and shift
           residuals <= 1e-8, at most --max-iter-ours Newton iterations per attempt,
           restarts as the solver default. Run --repeats times; the history is the first
           repeat's, the times are the median and minimum over the repeats.
  fw       Bourne 2026, Frank-Wolfe on the convex-order projection, in the unit square,
           from 0.5 (their notebook), R0 = 1. Own rule: gap < 1e-9 within 500 iterations
           (their notebook).
  subgrad  Bourne 2026, subgradient method on the dual of the same projection (their code,
           bourne_ref.convex_order_subgradient), steps 2/(k+1), lengthscale 1, from the
           targets (their initial condition 2 of sec. 6.3.1; they did not run it on EBSD).
           Own rule: change of the running average < 1e-5 within 600 iterations (their
           code's default).
  slsqp    Bourne 2025 sec. 5.3, SLSQP on their least-squares error (finite-difference
           gradient, pairwise distances >= 1e-3) in the box of side sqrt(sum of areas)
           (microns), from the targets, inner OT 1e-3 min V. Own rule: ftol = 1e-8 f(start)
           within 10^4 iterations (their notebook). No alpha: it solves neither H nor
           H_alpha, so it has no common rule and runs only with --own-rules.

Termination:
  default      their methods run until the common rule holds (volume and shift residuals of
               H_alpha <= 1e-8, the rule of ours) or a cap (--max-seconds of charged time,
               --max-iter); their own rule is read off the history.
  --own-rules  their methods stop on their own rules and iteration limits; the common rule
               is still evaluated at every iterate but stops nothing. Ours is unchanged.

The common rule is evaluated at every iterate on the power diagram of the iterate's
generators with the prescribed volumes (an OT solve to 1e-9 min V, not charged): for FW
and the subgradient the generators are alpha (y - B) and alpha Z, with y = t/(t - 1) b,
the scale of our generators q + u (bourne_cases.run_theirs_common). Every iterate also
records the fit error |c_i - b_i| / sqrt(Vbar_i) in grain sizes (median, 90 %, max), as in
benchmarks/figures/plot_ebsd.py.

Output (--out DIR): <method>__<alpha>.json per run (summary and history), its .log,
results.csv, summary.md (tables for the paper and the notes). Re-running a subset updates
its runs only; --report rewrites results.csv and summary.md from the JSON files.

  MPLCONFIGDIR=/tmp/mplcfg external/bourne/.venv/bin/python benchmarks/bourne/run_ebsd.py
      [--method ours fw subgrad slsqp] [--alpha bound practical practical10 theirs]
      [--own-rules] [--repeats 10] [--max-seconds 1800] [--out DIR] [--quick] [--report] [--list]
"""

import argparse
import csv
import json
import math
import os
import platform
import signal
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bourne_cases as bc  # noqa: E402
import bourne_ref as ref  # noqa: E402
from run_table1 import keep_iterate, _last_line  # noqa: E402

TOL = 1e-8  # the common rule, and the tolerance of ours
EVAL_TOL = bc.OT_MIN_REL_TOL
METHODS = ["ours", "fw", "subgrad", "slsqp"]
ALPHAS = ["bound", "practical", "practical10", "theirs"]
THEIR_T = 10.0
FW_GAP, FW_NITER = 1e-9, 500
SUBGRAD_TAU, SUBGRAD_TOL, SUBGRAD_NITER = 2.0, 1e-5, 600
SLSQP_PTOL, SLSQP_MAXITER, SLSQP_OT, SLSQP_D = 1e-8, 10000, 1e-3, 1e-3
COLS = ("iteration", "solves", "seconds", "volume", "shift", "fitMedian", "fitMax", "own")
FIELDS = ["method", "alphaChoice", "alpha", "ownRules", "stop", "status", "iterations", "solves", "seconds",
          "secondsMedian", "secondsMin", "repeats", "volumeResidual", "shiftResidual", "commonMet",
          "commonIteration", "commonSeconds", "ownRule", "ownRuleIteration", "ownRuleSeconds",
          "ownRuleShiftResidual", "fitMedian", "fit90", "fitMax", "wallSeconds", "evalSeconds", "load"]
OUT = os.path.join(HERE, "results", "ebsd")


def variants():
    """(unit-square case of ours, FW and the subgradient; micron-box case of the 2025 SLSQP)."""
    case = next(c for c in bc.make_cases() if c.name == "ebsd")
    by_paper = {v.paper: v for v in case.variants}
    return by_paper["2026"], by_paper["2025"]


def alpha_values(case):
    practical = bc.practical_alpha(case)
    return dict(bound=0.99 * bc.distinct_alpha(case), practical=0.99 * practical, practical10=10 * practical,
                theirs=THEIR_T - 1.0)


def fit_errors(case, c):
    e = np.linalg.norm(np.asarray(c) - case.b, axis=1) / np.sqrt(case.v)
    return float(np.median(e)), float(np.quantile(e, 0.9)), float(np.max(e))


# --------------------------------------------------------------------------
# Child: one run
# --------------------------------------------------------------------------

class Run:
    """History of one run, appended to <tag>.history.jsonl as it goes (so that a killed
    run keeps it), with the charged clock (evaluations excluded) and a hard stop at
    cap + grace (SIGALRM, as run_table1.Run)."""

    def __init__(self, path, meta, args, alpha, own_test=None):
        self.f = open(path, "w", buffering=1)
        self.f.write(json.dumps(dict(meta=meta)) + "\n")
        self.args, self.alpha = args, alpha
        self.t0 = time.perf_counter()
        self.cols = {k: [] for k in COLS}
        self.met, self.common = False, None
        self.own_test, self.own = own_test, None
        self.pending = None
        self.arm()

    def arm(self):
        signal.setitimer(signal.ITIMER_REAL,
                         max(1.0, self.args.max_seconds + self.args.grace - self.elapsed()))

    def elapsed(self):
        return time.perf_counter() - self.t0 - ref.COUNTERS.evalSeconds

    def out_of_time(self):
        return self.elapsed() > self.args.max_seconds

    def evaluate(self, case, X, scale):
        """Common residuals (of H_alpha, or None without alpha) and fit errors of the diagram
        of generators X with the prescribed volumes; scale maps X to our generators."""
        with ref.Evaluation():
            _, c, V = ref.solve_OT_problem(np.asarray(X, dtype=float), case.v, case.om, relTol=EVAL_TOL,
                                           strict=False)
        if self.alpha is None:
            vol, shift = float(np.max(np.abs(V - case.v) / case.v)), None
        else:
            vol, shift = bc.common_residuals(case, V, c, scale * np.asarray(X), self.alpha)
        return vol, shift, fit_errors(case, c)

    def add(self, k, solves, seconds, vol, shift, fit, own=None):
        row = dict(iteration=int(k), solves=int(solves), seconds=float(seconds), volume=float(vol),
                   shift=None if shift is None else float(shift), fitMedian=fit[0], fitMax=fit[2],
                   own=None if own is None else float(own))
        first_common = shift is not None and self.common is None and vol <= TOL and shift <= TOL
        if first_common:
            self.common = row
        first_own = (self.own is None and own is not None and self.own_test is not None and self.own_test(k, own))
        if first_own:
            self.own = row
        self.met = self.common is not None and not self.args.own_rules
        if keep_iterate(k) or first_common or first_own:
            self._store(row)
            self.pending = None
        else:
            self.pending = row
        self.last = row
        self.arm()
        return self.met

    def _store(self, row):
        for key in self.cols:
            self.cols[key].append(row[key])
        self.f.write(json.dumps(dict(row, evalSeconds=ref.COUNTERS.evalSeconds)) + "\n")

    def close(self):
        if self.pending is not None:
            self._store(self.pending)
            self.pending = None
        signal.setitimer(signal.ITIMER_REAL, 0)


def bench_ours(case, alpha, args, trajectory):
    lines = ["box %r %r %r %r" % tuple(float(x) for x in case.box), "n %d" % case.n, "solver Halpha",
             "alpha %r" % float(alpha), "start 0", "volumetol %r" % TOL, "shifttol %r" % TOL,
             "maxiter %d" % args.max_iter_ours, "lighttrajectory" if trajectory else "notrajectory",
             "volumes " + " ".join(repr(float(x)) for x in case.v),
             "targets " + " ".join(repr(float(x)) for x in case.b.ravel()),
             "sites " + " ".join(repr(float(x)) for x in np.asarray(case.sites).ravel())]
    with tempfile.TemporaryDirectory() as d:
        cpath, opath = os.path.join(d, "case.txt"), os.path.join(d, "out.json")
        with open(cpath, "w") as f:
            f.write("\n".join(lines) + "\n")
        subprocess.run([bc.BENCH, cpath, opath], check=True)
        with open(opath) as f:
            return json.load(f)


def run_ours(case, alpha, args, run):
    r = bench_ours(case, alpha, args, True)
    for k, it in enumerate(bc.trim_to_solution(r["trajectory"], r["generators"])):
        V, c = np.asarray(it["volumes"]), np.reshape(it["centroids"], (-1, 2))
        vol, shift = bc.common_residuals(case, V, c, np.reshape(it["generators"], (-1, 2)), alpha)
        run.add(k, it["numBuilds"], it["seconds"], vol, shift, fit_errors(case, c))
    # Timings: further solves without the trajectory (its recording is excluded from the
    # solver's clock, but not its memory traffic).
    times = [float(r["seconds"])] + [float(bench_ours(case, alpha, args, False)["seconds"])
                                     for _ in range(args.repeats - 1)]
    stop = "converged" if r["converged"] else ("iteration cap" if r["status"] == "max iterations" else
                                               "failed: %s" % r["status"])
    c = np.reshape(r["centroids"], (-1, 2)) if r["centroids"] else None
    return dict(stop=stop, status=r["status"], iterations=int(r["iterations"]), solves=int(r["numBuilds"]),
                seconds=statistics.median(times), secondsMedian=statistics.median(times), secondsMin=min(times),
                secondsAll=times, repeats=len(times), attempts=r.get("attempts"),
                finalFit=None if c is None else fit_errors(case, c),
                solverResiduals=dict(volume=r["volumeResidual"], shift=r["shiftResidual"]))


def their_stop(status, run, args):
    if status == "converged":
        return "own rule"
    if run.met:
        return "common rule"
    if status == "stopped" or run.out_of_time():
        return "time cap"
    if status == "max iterations":
        return "iteration cap"
    return "failed: %s" % status


def run_fw(case, alpha, args, run):
    t = 1.0 + alpha
    y = t / (t - 1) * case.b

    def cb(it, B, gap):
        vol, shift, fit = run.evaluate(case, y - B, alpha)
        return run.add(it, ref.COUNTERS.otSolves, run.elapsed(), vol, shift, fit, gap) or run.out_of_time()

    niter, tol = (FW_NITER, FW_GAP) if args.own_rules else (args.max_iter, -1.0)
    _, _, status = ref.convex_order_projection_frank_wolfe(case.om, y, case.start.copy(), R0=case.R0, masses=case.v,
                                                           niter=niter, tol=tol, callback=cb)
    return dict(stop=their_stop(status, run, args), status=status)


def run_subgrad(case, alpha, args, run):
    t = 1.0 + alpha
    y = t / (t - 1) * case.b
    start = case.b.copy()
    # The diagram of an iterate Z has the rescaled Z as generators (their code), the same cells
    # as Z itself (a homothety); at a fixed point Z = y - B, as FW's y - B, so our generators are alpha Z.
    vol, shift, fit = run.evaluate(case, start, alpha)
    if run.add(0, 0, run.elapsed(), vol, shift, fit):
        return dict(stop="common rule", status="met at the start")

    def cb(i, Z, error):
        vol, shift, fit = run.evaluate(case, Z, alpha)
        return run.add(i + 1, ref.COUNTERS.otSolves, run.elapsed(), vol, shift, fit, error) or run.out_of_time()

    niter, tol = (SUBGRAD_NITER, SUBGRAD_TOL) if args.own_rules else (args.max_iter, -1.0)
    _, _, status, _ = ref.convex_order_subgradient(case.om, start, y, case.v, niter=niter, tau=SUBGRAD_TAU, tol=tol,
                                                   callback=cb)
    return dict(stop=their_stop(status, run, args), status=status)


def run_slsqp(case, args, run):
    ref.OT_REL_TOL["value"] = SLSQP_OT
    f = []

    def record(X):
        vol, _, fit = run.evaluate(case, X, 1.0)
        with ref.Evaluation():
            _, c, _ = ref.solve_OT_problem(np.asarray(X), case.v, case.om, relTol=EVAL_TOL, strict=False)
        f.append(float(np.linalg.norm(case.v[:, None] * (case.b - c)) ** 2
                       / ref.normalisation(case.om.measure(), case.n)))
        own = None if len(f) < 2 else abs(f[-1] - f[-2]) / f[0]
        run.add(len(f) - 1, ref.COUNTERS.otSolves, run.elapsed(), vol, None, fit, own)
        return run.out_of_time()

    record(case.start)
    res, _ = ref.min_F_solver(case.start, case.b, case.v, case.om, d=SLSQP_D, max_iter=SLSQP_MAXITER,
                              ptol=SLSQP_PTOL, callback=record)
    msg = str(res.message)
    stop = ("time cap" if run.out_of_time() else "own rule" if res.success else
            "iteration cap" if "Iteration limit" in msg else "failed: %s" % msg)
    return dict(stop=stop, status=msg)


def settings(method, alpha_choice, alpha, own_rules):
    if method == "ours":
        return dict(objective="H_alpha", alpha=alpha, sites="targets", start=0, tol=TOL)
    if method == "fw":
        return dict(t=1.0 + alpha, R0=1.0, start="0.5", gapRuleTol=FW_GAP,
                    **({"niter": FW_NITER} if own_rules else {}))
    if method == "subgrad":
        return dict(t=1.0 + alpha, tau=SUBGRAD_TAU, lengthscale=1.0, tolcluster=1e-6, start="targets (Y1)",
                    ruleTol=SUBGRAD_TOL, **({"niter": SUBGRAD_NITER} if own_rules else {}))
    return dict(objective="least squares", box="sqrt(sum of areas) microns", d=SLSQP_D, ptol=SLSQP_PTOL,
                maxiter=SLSQP_MAXITER, innerOTRelTol=SLSQP_OT, start="targets")


OWN_RULE = {"fw": "FW gap < %g" % FW_GAP, "subgrad": "change of the running average < %g" % SUBGRAD_TOL,
            "slsqp": "SLSQP ftol = %g f(start)" % SLSQP_PTOL}
OWN_TEST = {"fw": lambda k, x: x < FW_GAP, "subgrad": lambda k, x: x < SUBGRAD_TOL,
            "slsqp": lambda k, x: k > 0 and x <= SLSQP_PTOL}


def summarize(method, choice, alpha, s, run_cols, summary, own_row, common_row, own_rules, wall, evals):
    last = len(run_cols["iteration"]) - 1
    out = dict(method=method, alphaChoice=choice, alpha=alpha, ownRules=own_rules, settings=s, tol=TOL,
               wallSeconds=wall, evalSeconds=evals, load=os.getloadavg()[0], host=platform.node())
    out.update(summary)
    if last >= 0:
        out.setdefault("iterations", run_cols["iteration"][last])
        out.setdefault("solves", run_cols["solves"][last])
        out.setdefault("seconds", run_cols["seconds"][last])
        out.update(volumeResidual=run_cols["volume"][last], shiftResidual=run_cols["shift"][last],
                   fitMedian=run_cols["fitMedian"][last], fitMax=run_cols["fitMax"][last])
    out["common"] = None if common_row is None else dict(
        (k, common_row[k]) for k in ("iteration", "solves", "seconds", "volume", "shift"))
    out["ownRule"] = None if method == "ours" else dict(
        rule=OWN_RULE[method], met=own_row is not None,
        **({} if own_row is None else dict((k, own_row[k]) for k in ("iteration", "solves", "seconds", "volume",
                                                                      "shift", "fitMedian", "fitMax"))))
    out["history"] = run_cols
    return out


def worker(args):
    case26, case25 = variants()
    m, choice = args.method[0], args.alpha[0]
    alpha = None if m == "slsqp" else alpha_values(case26)[choice]
    case = case25 if m == "slsqp" else case26
    s = settings(m, choice, alpha, args.own_rules)
    tag = os.path.join(args.out, "%s__%s" % (m, choice))
    ref.COUNTERS.reset()
    run = Run(tag + ".history.jsonl", dict(method=m, alphaChoice=choice, alpha=alpha, settings=s), args, alpha,
              OWN_TEST.get(m))
    t0 = time.time()
    try:
        summary = {"ours": lambda: run_ours(case, alpha, args, run), "fw": lambda: run_fw(case, alpha, args, run),
                   "subgrad": lambda: run_subgrad(case, alpha, args, run),
                   "slsqp": lambda: run_slsqp(case, args, run)}[m]()
        if m != "ours":
            summary.update(seconds=run.elapsed(), solves=ref.COUNTERS.otSolves)
    except Exception as e:  # noqa: BLE001
        summary = dict(stop="error: %s" % e, status="error: %s" % e)
    run.close()
    if m != "ours" and run.cols["iteration"]:
        summary.setdefault("iterations", run.cols["iteration"][-1])
    out = summarize(m, choice, alpha, s, run.cols, summary, run.own, run.common, args.own_rules,
                    time.time() - t0, ref.COUNTERS.evalSeconds)
    with open(tag + ".json", "w") as f:
        json.dump(out, f)
    run.f.close()
    os.remove(tag + ".history.jsonl")
    print("%-8s %-11s %-16s %7s it %9.3f s  vol %.1e  shift %s  fit median %.3f max %.3f" % (
        m, choice, out["stop"][:16], out.get("iterations"), out.get("seconds", float("nan")),
        out.get("volumeResidual", float("nan")),
        "-" if out.get("shiftResidual") is None else "%.1e" % out["shiftResidual"],
        out.get("fitMedian", float("nan")), out.get("fitMax", float("nan"))), flush=True)


# --------------------------------------------------------------------------
# Parent: runs the children, enforces the caps, writes the tables
# --------------------------------------------------------------------------

def plan(args):
    runs = []
    for m in args.method:
        if m == "slsqp":
            if args.own_rules:
                runs.append((m, "none"))
            continue
        runs += [(m, a) for a in args.alpha]
    return runs


def spawn(m, choice, args):
    tag = os.path.join(args.out, "%s__%s" % (m, choice))
    cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--method", m, "--alpha", choice,
           "--out", args.out, "--max-seconds", repr(args.max_seconds), "--max-iter", str(args.max_iter),
           "--max-iter-ours", str(args.max_iter_ours), "--grace", repr(args.grace), "--repeats", str(args.repeats)]
    if args.own_rules:
        cmd.append("--own-rules")
    for p in (tag + ".json", tag + ".history.jsonl"):
        if os.path.exists(p):
            os.remove(p)
    load = os.getloadavg()[0]
    print("== %s %s (cap %.0f s, load %.2f)" % (m, choice, args.max_seconds, load), flush=True)
    t0 = time.time()
    killed = False
    with open(tag + ".log", "w") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        while p.poll() is None:
            time.sleep(0.5)
            last = _last_line(tag + ".history.jsonl")
            evals = last.get("evalSeconds", 0.0) if last else 0.0
            if not killed and time.time() - t0 - evals > args.max_seconds + 2 * args.grace + 60:
                try:
                    p.kill()
                except PermissionError:
                    pass
                killed = True
    killed = killed or p.returncode == -signal.SIGALRM
    if not os.path.exists(tag + ".json"):
        # Killed at the cap inside an iteration, or crashed: the history written so far.
        cols, meta, evals, common, own = {k: [] for k in COLS}, {}, 0.0, None, None
        if os.path.exists(tag + ".history.jsonl"):
            with open(tag + ".history.jsonl") as f:
                for line in f:
                    try:
                        d = json.loads(line)
                    except ValueError:
                        continue
                    if "meta" in d:
                        meta = d["meta"]
                        continue
                    for k in cols:
                        cols[k].append(d[k])
                    evals = d["evalSeconds"]
                    if common is None and d["shift"] is not None and d["volume"] <= TOL and d["shift"] <= TOL:
                        common = d
                    if own is None and d["own"] is not None and m in OWN_TEST and OWN_TEST[m](d["iteration"], d["own"]):
                        own = d
            os.remove(tag + ".history.jsonl")
        wall = time.time() - t0
        summary = (dict(stop="time cap", status="killed inside an iteration at %.0f s" % (wall - evals))
                   if killed else dict(stop="error: exit %d" % p.returncode, status="see %s.log" % tag))
        summary["seconds"] = wall - evals
        out = summarize(m, choice, meta.get("alpha"), meta.get("settings"), cols, summary, own, common,
                        args.own_rules, wall, evals)
        with open(tag + ".json", "w") as f:
            json.dump(out, f)
    with open(tag + ".json") as f:
        out = json.load(f)
    out["load"] = load
    with open(tag + ".json", "w") as f:
        json.dump(out, f)
    with open(tag + ".log") as f:
        sys.stdout.write(f.read())


def load_results(d):
    rs = []
    for m in METHODS:
        for a in ALPHAS + ["none"]:
            p = os.path.join(d, "%s__%s.json" % (m, a))
            if os.path.exists(p):
                with open(p) as f:
                    rs.append(json.load(f))
    return rs


def _num(x, fmt="%.1e"):
    return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else fmt % x


def write_reports(d):
    rs = load_results(d)
    rows = []
    for r in rs:
        own, common = r.get("ownRule") or {}, r.get("common") or {}
        fin = r.get("finalFit") or [r.get("fitMedian"), None, r.get("fitMax")]
        rows.append(dict(method=r["method"], alphaChoice=r["alphaChoice"], alpha=r.get("alpha"),
                         ownRules=r.get("ownRules"), stop=r["stop"], status=r.get("status"),
                         iterations=r.get("iterations"), solves=r.get("solves"), seconds=r.get("seconds"),
                         secondsMedian=r.get("secondsMedian"), secondsMin=r.get("secondsMin"),
                         repeats=r.get("repeats"), volumeResidual=r.get("volumeResidual"),
                         shiftResidual=r.get("shiftResidual"), commonMet=bool(common),
                         commonIteration=common.get("iteration"), commonSeconds=common.get("seconds"),
                         ownRule=own.get("rule"), ownRuleIteration=own.get("iteration"),
                         ownRuleSeconds=own.get("seconds"), ownRuleShiftResidual=own.get("shift"),
                         fitMedian=fin[0], fit90=fin[1], fitMax=fin[2], wallSeconds=r.get("wallSeconds"),
                         evalSeconds=r.get("evalSeconds"), load=r.get("load")))
    with open(os.path.join(d, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)

    host = rs[0].get("host") if rs else platform.node()
    lines = ["# EBSD runs (benchmarks/bourne/run_ebsd.py)", "",
             "Generated %s from the runs in this directory (host %s). Times are charged seconds: the "
             "evaluations of the common rule are excluded; ours is the median of its repeats." % (
                 time.strftime("%Y-%m-%d %H:%M"), host), "",
             "Common rule: volume and shift residuals of H_alpha <= %g. Fit: |c_i - b_i| / sqrt(Vbar_i), "
             "in grain sizes, at the last iterate." % TOL, "",
             "| method | α | stop | iterations | solves | time (s) | volume | shift | common rule at | own rule at "
             "| fit median | fit max |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        common = "-" if r["commonIteration"] is None else "it %d, %s s" % (r["commonIteration"],
                                                                           _num(r["commonSeconds"], "%.3g"))
        own = "-" if r["ownRule"] is None else ("not met" if r["ownRuleIteration"] is None else "it %d, %s s, shift %s" % (
            r["ownRuleIteration"], _num(r["ownRuleSeconds"], "%.3g"), _num(r["ownRuleShiftResidual"])))
        sec = _num(r["seconds"], "%.3g")
        if r["repeats"]:
            sec += " (min %s, %d runs)" % (_num(r["secondsMin"], "%.3g"), r["repeats"])
        lines.append("| %s | %s %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["method"], r["alphaChoice"], _num(r["alpha"], "%.4g"), r["stop"], r["iterations"], r["solves"], sec,
            _num(r["volumeResidual"]), _num(r["shiftResidual"]), common, own, _num(r["fitMedian"], "%.3f"),
            _num(r["fitMax"], "%.3f")))
    with open(os.path.join(d, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[8:]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", nargs="+", choices=METHODS, default=METHODS)
    ap.add_argument("--alpha", nargs="+", choices=ALPHAS + ["none"], default=ALPHAS)
    ap.add_argument("--own-rules", action="store_true", help="their methods stop on their own rules")
    ap.add_argument("--repeats", type=int, default=10, help="solves of ours per alpha, for the timings")
    ap.add_argument("--max-seconds", type=float, default=1800.0, help="time cap of their methods (charged)")
    ap.add_argument("--grace", type=float, default=None, help="kill at cap + grace (default max(60, 5%% of the cap))")
    ap.add_argument("--max-iter", type=int, default=10000000, help="iteration cap of FW and the subgradient")
    ap.add_argument("--max-iter-ours", type=int, default=100, help="Newton iterations per attempt")
    ap.add_argument("--out", default=None, help="output directory (default %s[-own], or /tmp/ebsd-quick)" % OUT)
    ap.add_argument("--quick", action="store_true", help="smoke test: 10 s caps, 3 repeats, /tmp/ebsd-quick")
    ap.add_argument("--report", action="store_true", help="only rewrite results.csv and summary.md from --out")
    ap.add_argument("--list", action="store_true", help="print the runs and the alphas, and exit")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.quick:
        args.max_seconds = min(args.max_seconds, 10.0)
        args.repeats = min(args.repeats, 3)
        args.grace = 15.0 if args.grace is None else args.grace
    if args.grace is None:
        args.grace = max(60.0, 0.05 * args.max_seconds)
    default = "/tmp/ebsd-quick" if args.quick else OUT + ("-own" if args.own_rules else "")
    args.out = os.path.abspath(args.out or default)
    os.makedirs(args.out, exist_ok=True)
    if args.worker:
        worker(args)
        return
    if args.list:
        values = alpha_values(variants()[0])
        for m, a in plan(args):
            print("%-8s %-11s %s" % (m, a, "-" if a == "none" else "alpha %.4g" % values[a]))
        return
    if not args.report:
        t0 = time.time()
        for m, a in plan(args):
            spawn(m, a, args)
        print("total %.0f s" % (time.time() - t0))
    write_reports(args.out)
    print("wrote", os.path.join(args.out, "results.csv"), "and summary.md")


if __name__ == "__main__":
    main()
