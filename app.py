"""Interactive demo of DriftDiagnosis.ipynb: process drift or metrology drift?

Run from the repo root:   python app.py            (opens http://127.0.0.1:7860)
                          python app.py --share    (also prints a temporary public gradio.live link)

The demo does not copy the methods. It loads the definitions from DriftDiagnosis.ipynb (and, through it, Chris K.'s
generate_scenario from DataSimulator.ipynb) the same way DriftDiagnosis.ipynb loads the simulator: it reads the notebook
JSON and runs only the statements it needs. At startup it fits everything once, on the notebook's own fit, calibration,
training and validation seeds, and caches it:
  - the healthy baseline (seeds 1000-1049) and the rule limits (calibration seeds 2000-2999),
  - the classifier, trained exactly as in section 6 (seeds 10000-12399) and its alarm thresholds (seeds 20000-20499),
  - the Kalman noise model, limits and warning level (same fit and calibration seeds).
The Kalman q values and the tuned rule's EWMA memories are read from results/manifest.json, where the notebook saved
what its own tuning chose (re-running the tuning would take minutes and gives the same values).
Each click then simulates ONE new 200-run history and runs the four methods on it. Nothing is refitted per click.
The methods see only the model inputs (observed CD, reference reading and error, reference flag, wafers since PM);
the true CD and the injected fault are used only to score the result.
"""
import ast
import builtins
import contextlib
import io
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
from matplotlib.figure import Figure    # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
NOTEBOOK = os.path.join(HERE, "DriftDiagnosis.ipynb")
MANIFEST = os.path.join(HERE, "results", "manifest.json")

# Default seed for the demo history. Every seed range the notebook uses (listed below) ends below 100000,
# so 500000 is outside all fit, calibration, test, training, validation and tuning blocks.
DEFAULT_SEED = 500000
NOTEBOOK_SEED_BLOCKS = [            # (first, last, purpose): from the CONFIG cell of DriftDiagnosis.ipynb
    (42, 42, "simulator sample file (synthetic_output/)"),
    (1000, 1049, "healthy baseline fit"),
    (2000, 2999, "limit calibration"),
    (3000, 3499, "healthy test"),
    (4000, 8149, "drift test (5 scenarios x 150)"),
    (10000, 12399, "classifier training"),
    (20000, 20499, "classifier threshold validation"),
    (40000, 43149, "unseen fault sizes"),
    (70000, 74059, "Kalman tuning validation"),
    (80000, 83149, "ablation validation (drift)"),
    (90000, 90299, "ablation validation (healthy)"),
]

# Scenario shown in the demo -> (notebook scenario key, fault whose size the input sets, fault mode)
SCENARIOS = {
    "healthy": (None, None, None),
    "process step": ("process step", "process", "step"),
    "process ramp": ("process ramp", "process", "ramp"),
    "metrology step": ("metrology step", "metrology", "step"),
    "metrology ramp": ("metrology ramp", "metrology", "ramp"),
    "simultaneous (process ramp, then metrology ramp 50 runs later)": ("process then metrology", "process", "ramp"),
}

# Reference policy shown in the demo -> (reference every N runs, on demand, Kalman warning quantile)
KALMAN_WARNING = "Kalman warning policy (every 200 + warning 90%)"
POLICIES = {
    "every 5": (5, False, None),
    "every 10": (10, False, None),
    "every 20": (20, False, None),
    "every 40": (40, False, None),
    "every 20 + on demand": (20, True, None),
    "every 40 + on demand": (40, True, None),
    KALMAN_WARNING: (200, True, 0.90),      # Kalman: every 200 + warning 90%; the other methods: every 200 + on demand
}
METHODS = ["rule (default)", "rule (tuned)", "classifier", "Kalman 2-state"]

# Code cells of DriftDiagnosis.ipynb, found by a line they contain (not by position)
CELL_MARKERS = {
    "env": "TESTED_VERSIONS = {", "imports": "from sklearn.ensemble import HistGradientBoostingClassifier",
    "config": "QUICK = False    # True: small", "simulator": "def load_generator(", "inputs": "def check_inputs(",
    "scoring": "def score_diagnosis(", "baseline": "class CDBaseline", "monitor": "class CDMonitor",
    "timeline": "def draw_states(", "training": "def fault_config(", "features": "def features(",
    "decide": "def decide(", "kalman": "def kalman_filter(", "kalman_limits": "def kf_limits(",
    "scheduling": "def label_warning(",
}


# ----------------------------------------------------------------------------------------------- loading the notebook
def _has_call(node):
    return any(isinstance(n, ast.Call) for n in ast.walk(node))


def _reads_only(node, ns):
    """True if every name the expression reads is already defined (in ns, builtins, or bound inside a comprehension)."""
    loads = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    bound = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    return all(v in ns or v in bound or hasattr(builtins, v) for v in loads)


def _is_definition(stmt, ns):
    """def / class / import, or a plain constant assignment: no function call on the right-hand side, and every
    name it reads already defined (so a line like `mon = mons[20]`, which needs the notebook's computed results, is left out)."""
    if isinstance(stmt, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)):
        return True
    if isinstance(stmt, ast.Assign) and not _has_call(stmt.value) and _reads_only(stmt.value, ns):
        names = [t for t in stmt.targets if isinstance(t, ast.Name)
                 or (isinstance(t, ast.Tuple) and all(isinstance(e, ast.Name) for e in t.elts))]
        return len(names) == len(stmt.targets)
    return False


class NotebookLoader:
    """Runs chosen statements of DriftDiagnosis.ipynb in one namespace (the notebook's own code, not a copy)."""

    def __init__(self, path=NOTEBOOK):
        with open(path, encoding="utf8") as f:
            nb = json.load(f)
        self.path = path
        self.code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        self.ns = {"__name__": "drift_diagnosis_notebook"}

    def cell(self, key):
        hits = [s for s in self.code if CELL_MARKERS[key] in s]
        if len(hits) != 1:
            raise RuntimeError(f"expected one cell containing {CELL_MARKERS[key]!r} in {self.path}, found {len(hits)}")
        return hits[0]

    def run(self, key, whole=False, extra=(), skip=()):
        """whole=True: run the whole cell. Otherwise run its definitions plus the statements that start with one of `extra`,
        leaving out the statements that start with one of `skip`."""
        src = self.cell(key)
        with contextlib.redirect_stdout(io.StringIO()):
            if whole:
                exec(compile(src, f"{os.path.basename(self.path)}[{key}]", "exec"), self.ns)
                return
            count = dict.fromkeys(extra + skip, 0)
            for stmt in ast.parse(src).body:
                seg = ast.get_source_segment(src, stmt)
                hit = [e for e in extra if seg.startswith(e)]
                drop = [e for e in skip if seg.startswith(e)]
                for e in hit + drop:
                    count[e] += 1
                if (hit or _is_definition(stmt, self.ns)) and not drop:
                    exec(compile(ast.Module(body=[stmt], type_ignores=[]), f"{os.path.basename(self.path)}[{key}]", "exec"), self.ns)
        bad = [e for e, c in count.items() if c != 1]
        if bad:
            raise RuntimeError(f"statements not found exactly once in cell '{key}': {bad}")


# ----------------------------------------------------------------------------------------------- the engine
class DemoEngine:
    """Everything fitted once at startup; `run` diagnoses one new history."""

    def __init__(self, verbose=True):
        t0 = time.time()
        self.timings = {}
        L = NotebookLoader()
        ns = self.ns = L.ns
        say = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)

        # Config, simulator, input checks, scoring: exactly the notebook cells
        L.run("env", whole=True)
        L.run("imports", whole=True)
        L.run("config", whole=True)
        if ns["QUICK"]:
            raise RuntimeError("DriftDiagnosis.ipynb has QUICK = True; the demo uses the full settings")
        ns["CONFIG"]["simulator_notebook"] = os.path.join(HERE, ns["CONFIG"]["simulator_notebook"])
        ns["CONFIG"]["sample_dir"] = os.path.join(HERE, ns["CONFIG"]["sample_dir"])
        L.run("simulator", whole=True)          # loads generate_scenario and DEFAULT_CONFIG from DataSimulator.ipynb
        L.run("inputs", whole=True)             # includes the check that the simulator still reproduces synthetic_output/
        L.run("scoring", whole=True)
        C = ns["CONFIG"]
        self.sim_config = ns["sim_config"]

        # Healthy fit and calibration histories (same seeds as the notebook), baseline, rule monitors
        say("generating the healthy fit and calibration histories ...")
        ns["data"] = {"fit": [ns["make_history"]({}, C["seed_fit"] + i) for i in range(C["n_fit"])],
                      "cal": [ns["make_history"]({}, C["seed_cal"] + i) for i in range(C["n_cal"])]}
        L.run("baseline")
        ns["base"] = ns["CDBaseline"]().fit(ns["data"]["fit"])
        L.run("monitor")
        L.run("timeline")
        self.timings["histories + baseline"] = time.time() - t0

        # Classifier: section 6 training set and fit, the notebook's own statements
        t1 = time.time()
        say("training the classifier as in section 6 (2400 training histories) ...")
        L.run("training", extra=('for i in range(CONFIG["n_train"])', "yi = "))
        L.run("features", extra=("_SLOPE_W = ", "Xs = []", "for h, (e, od) in zip(train_h, train_pol)", "X = np.vstack(Xs)", "del Xs, train_h"))
        M_CLF = ns["M_CLF"]
        ns["MODELS"] = {M_CLF: ns["fit"](ns["FEATS"])}   # the CD-only control model of section 6 is not needed here
        del ns["X"], ns["yi"]
        L.run("decide")
        ns["GROUPS"] = {}
        L.run("decide", extra=('GROUPS["val_clf"] = ',))
        self.timings["classifier"] = time.time() - t1

        # Kalman filter: noise model and inputs (section 7); q chosen by the notebook's tuning, read from the manifest
        t2 = time.time()
        with open(MANIFEST, encoding="utf8") as f:
            manifest = json.load(f)
        q = manifest["kalman"]["chosen_q"]["2-state"]
        tuned = manifest["ablation"]["tuned_rule"]
        ns["Q_BEST"] = {"2-state": (q["q_d"], q["q_m"])}
        L.run("kalman", extra=("NM = noise_model(", "RC, EC = model_inputs("))
        L.run("kalman_limits")
        L.run("scheduling")                     # Q_D, Q_M and the borrowing rule; limits for the demo's policies are built below
        self.tuned = (float(tuned["lam_cd"]), float(tuned["lam_ref"]))

        # Monitors, thresholds and Kalman limits for each demo policy (the notebook's functions and rules)
        say("calibrating limits and thresholds for each reference policy ...")
        FAR, bor = ns["FAR"], ns["bor"]
        get_monitor, CDMonitor = ns["get_monitor"], ns["CDMonitor"]

        def sparse(mon_every, mon_borrow):
            """Section 8 fix 1: for intervals of 80 runs and more, the reference-chart limit comes from every 40."""
            m = CDMonitor(ns["base"], mon_every.lam_cd, mon_every.lam_ref, L_cd=mon_every.L_cd, L_ref=mon_borrow.L_ref)
            m.tag = mon_every.tag + (f"L_ref of every {bor['from_every']}",)
            return m

        self.mon, self.thr, self.klim, self.warn = {}, {}, {}, {}
        for label, (every, od, wq) in POLICIES.items():
            for kind, (lc, lr) in (("rule (default)", (C["lam_cd"], C["lam_ref"])), ("rule (tuned)", self.tuned)):
                m = get_monitor(every, FAR, lc, lr)
                if every >= bor["for_every_at_least"]:
                    m = sparse(m, get_monitor(bor["from_every"], FAR, lc, lr))
                self.mon[(kind, label)] = m
            self.thr[label] = ns["clf_threshold"](M_CLF, self.mon[("rule (default)", label)], every, od, FAR)
            lim = ns["kf_limits"](every)
            if every >= bor["for_every_at_least"]:
                lim = {**lim, "m": ns["kf_limits"](bor["from_every"])["m"]}      # section 8 fix 2
            if wq is not None:                                                  # section 8: warning level, limits under the policy
                level = float(np.quantile(ns["kf_cal_stats"](every)[0], wq))
                lim = ns["limits_from"](ns["kf_stats"](ns["RC"], ns["EC"], ns["Q_D"], ns["Q_M"], every, False, warn=level, gap=ns["GAP"]), FAR)
                self.warn[label] = level
            self.klim[label] = lim
        for k in ("RUNS", "_PROBA"):            # free the validation-run caches
            ns[k].clear()
        ns["_FEAT"].update(key=None, X=None)
        del ns["GROUPS"]["val_clf"]
        self.timings["Kalman + limits"] = time.time() - t2
        self.timings["startup total"] = time.time() - t0
        say(f"ready in {self.timings['startup total']:.0f} s")

    # ------------------------------------------------------------------ one history
    def default_size(self, scenario):
        _, fault, mode = SCENARIOS[scenario]
        if fault is None:
            return 0.0
        key = f"{fault}_step_nm" if mode == "step" else f"{fault}_ramp_slope_nm_per_run"
        return float(self.sim_config[key])

    def history_config(self, scenario, size, onset):
        """Simulator overrides. At the simulator's default size this is exactly the notebook's drift-test scenario
        (scenario_config); another size replaces that fault's size, and a ramp then stops growing after 100 runs,
        as in the notebook's classifier training and unseen-size histories."""
        key, fault, mode = SCENARIOS[scenario]
        if key is None:
            return {}
        cfg = self.ns["scenario_config"](key, int(onset))
        if not np.isclose(size, self.default_size(scenario), rtol=0, atol=1e-12):
            if mode == "step":
                cfg[f"{fault}_step_nm"] = float(size)
            else:
                cfg[f"{fault}_ramp_slope_nm_per_run"] = float(size)
                cfg[f"{fault}_ramp_max_abs_nm"] = abs(float(size)) * self.ns["RAMP_RUNS"]
        return cfg

    def warnings(self, scenario, size, onset, seed):
        out = []
        _, _, mode = SCENARIOS[scenario]
        if mode is not None:
            lo, hi = self.ns["SIZES"]["train"]["step" if mode == "step" else "slope"]
            unit = "nm" if mode == "step" else "nm/run"
            if not lo <= abs(size) <= hi:
                out.append(f"Fault size {size:g} {unit} is outside the training range ({lo}-{hi} {unit}, either sign). "
                           "The classifier never saw this size; treat its output with care.")
            if not 50 <= onset <= 119:
                out.append(f"Onset run {onset} is outside the range the notebook tested (50-119).")
        for a, b, what in NOTEBOOK_SEED_BLOCKS:
            if a <= seed <= b:
                out.append(f"Seed {seed} is inside the notebook's {what} block ({a}-{b}). Pick a seed outside the "
                           f"notebook's blocks (the default is {DEFAULT_SEED}) for a history the methods were not fitted or tested on.")
        return out

    def run(self, scenario, size, onset, policy, seed):
        ns = self.ns
        every, od, wq = POLICIES[policy]
        h = ns["make_history"](self.history_config(scenario, size, onset), int(seed))
        tr = ns["truth"](h)                                  # scoring only
        x = h[["run_id"] + ns["FEATURES"]].copy()            # the methods see the model inputs and nothing else
        res = {}
        for kind in ("rule (default)", "rule (tuned)"):
            o = self.mon[(kind, policy)].run(x, every=every, on_demand=od)
            res[kind] = {"state": o["state"], "used": o["used_ref"], "out": o}
        mon = self.mon[("rule (default)", policy)]
        m, idx = ns["MODELS"][ns["M_CLF"]]
        P = m.predict_proba(ns["features"](x, mon, res["rule (default)"]["out"])[:, idx])
        res["classifier"] = {"state": ns["decide"](P, self.thr[policy], res["rule (default)"]["used"]),
                             "used": res["rule (default)"]["used"], "P": P}
        r, e = ns["model_inputs"]([x], ns["base"])
        k = ns["kalman_filter"](r, e, ns["NM"], ns["REF_VAR"], ns["Q_D"], ns["Q_M"], every,
                                od if wq is None else False, self.klim[policy], False, self.warn.get(policy), ns["GAP"])
        res["Kalman 2-state"] = {"state": k["state"][0], "used": k["used"][0]}
        return {"history": h, "truth": tr, "methods": res, "summary": self.summary(res, tr),
                "warnings": self.warnings(scenario, size, onset, seed), "policy": policy}

    def summary(self, res, tr):
        ns = self.ns
        H, U = ns["HEALTHY"], ns["UNKNOWN"]
        onset = tr["onset"]
        rows = []
        for name in METHODS:
            s = np.asarray(res[name]["state"], object)
            d = ns["score_diagnosis"](s, tr["state"], onset)
            row = {"method": name}
            if onset is None:
                row.update({"detection delay (runs)": "-", "first cause named": "-", "first cause correct": "-",
                            "share of runs correct": float(np.mean(s == H))})
            else:
                post = s[onset:]
                decided = np.flatnonzero((post != H) & (post != U))
                row.update({
                    "detection delay (runs)": d["delay"] if np.isfinite(d["delay"]) else "not detected",
                    "first cause named": f"{d['first_call']} (run {onset + int(decided[0]) + 1})" if decided.size else "none",
                    "first cause correct": "yes" if d["first_call_correct"] else "no",
                    "share of runs correct": d["frac_correct"],
                })
            row["false alarms before onset (runs)"] = d["false_alarms"]
            row["references used"] = int(np.asarray(res[name]["used"]).sum())
            rows.append(row)
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ figure
    def figure(self, result):
        ns = self.ns
        h, tr, res = result["history"], result["truth"], result["methods"]
        b = ns["base"]
        t = h["run_id"].to_numpy(int)      # run numbers 1-200, the same numbers as the onset input
        fig = Figure(figsize=(10, 7.2))
        axs = fig.subplots(3, 1, sharex=True, gridspec_kw={"height_ratios": [2.2, 1.4, 1.6]})
        colors = {"rule (default)": ns["MUTED"], "rule (tuned)": ns["INK"], "classifier": ns["BLUE"], "Kalman 2-state": ns["ORANGE"]}

        ax = axs[0]
        ax.plot(t, h["observed_cd_nm"], color=ns["BLUE"], lw=1, label="observed CD")
        ax.plot(t, b.a_ + b.b_ * h["wafers_since_pm"], color=ns["MUTED"], ls="--", lw=1, label="healthy seasoning line (fitted)")
        ax.set_ylabel("observed CD (nm)")
        ytop = ax.get_ylim()[1]
        for j, name in enumerate(METHODS):
            s = np.asarray(res[name]["state"], object)
            al = np.flatnonzero(s != ns["HEALTHY"])
            first = al[al >= (tr["onset"] or 0)] if tr["onset"] is not None else al
            if first.size:
                ax.plot(t[first[0]], ytop, marker="v", ms=8, color=colors[name], ls="none", label=f"first alarm, {name}")
        ax.legend(loc="upper left", fontsize=7, ncol=3, frameon=False)

        ax = axs[1]
        ref = h["reference_reading_nm"].to_numpy(float)
        healthy_ref = float(np.nanmean(ref - h["reference_error_nm"].to_numpy(float))) + b.ref_mean_
        ax.axhline(healthy_ref, color=ns["MUTED"], ls="--", lw=1, label="healthy reading of the standard (fitted)")
        markers = {"rule (default)": "o", "rule (tuned)": "s", "classifier": "x", "Kalman 2-state": "^"}
        for j, name in enumerate(["rule (default)", "Kalman 2-state"]):
            u = np.asarray(res[name]["used"], bool)
            ax.plot(t[u], ref[u], markers[name], ms=5 if name == "Kalman 2-state" else 4, mfc="none" if name == "Kalman 2-state" else colors[name],
                    color=colors[name], ls="none", label=f"reference used, {name}" + (" (and tuned rule, classifier)" if j == 0 else ""))
        ax.set_ylabel("reference reading (nm)")
        ax.legend(loc="upper left", fontsize=7, ncol=2, frameon=False)

        ax = axs[2]
        for j, name in enumerate(METHODS[::-1]):
            s = list(np.asarray(res[name]["state"], object))
            i = 0
            while i < len(s):
                k = i
                while k + 1 < len(s) and s[k + 1] == s[i]:
                    k += 1
                ax.axvspan(t[i] - .5, t[k] + .5, ymin=(j + .12) / len(METHODS), ymax=(j + .88) / len(METHODS), color=ns["STATE_COL"][s[i]], lw=0)
                i = k + 1
            u = t[np.asarray(res[name]["used"], bool)]
            ax.plot(u, np.full(u.size, j + .5), "|", color="k", ms=7)
        ax.set_ylim(0, len(METHODS))
        ax.set_yticks(np.arange(len(METHODS)) + .5, METHODS[::-1], fontsize=8)
        ax.grid(False)
        ax.set_xlabel("run")
        handles = [matplotlib.patches.Patch(color=c, label=k) for k, c in ns["STATE_COL"].items()]
        handles.append(matplotlib.lines.Line2D([], [], marker="|", color="k", ls="none", label="reference used"))
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=6, fontsize=7, frameon=False)

        for a in axs:
            for key, ls in (("process_onset", "--"), ("metrology_onset", ":")):
                if tr[key] is not None:
                    a.axvline(t[tr[key]], color=ns["INK"], ls=ls, lw=1)
        title = f"{result['policy']}"
        if tr["onset"] is not None:
            parts = [f"{f} fault starts at run {t[tr[f + '_onset']]}" for f in ("process", "metrology") if tr[f + "_onset"] is not None]
            title += " | " + ", ".join(parts) + " (dashed / dotted line)"
        axs[0].set_title(title, fontsize=9)
        axs[0].set_xlim(0, len(h) + 1)
        fig.tight_layout()
        return fig


SCOPE_NOTE = """**Scope.** Everything here is simulated with the project simulator (DataSimulator.ipynb). Faults are additive
steps or ramps on the process CD or on the metrology tool. Results are preliminary: the methods were fitted, calibrated
and tuned on simulator histories, and there is no frozen test on histories from a freshly fitted simulator. One history is
one draw; the notebook's tables average 150 histories per scenario, so a single history can look better or worse than
the averages. The false-alarm target is 0.27% of healthy runs per method.

**How to read it.** *Detection delay*: runs from the fault onset to the first alarm. *First cause named*: the first
process / metrology / both label after the onset ("unknown" alarms do not count). *Share of runs correct*: share of the
post-onset runs whose label matches the truth (for a healthy history: share of runs labelled healthy). Under the Kalman
warning policy, the rule and classifier use every 200 + on demand, because the warning trigger is a Kalman statistic.
The tuned rule under that policy uses the same limit borrowing as the default rule; it is not in the paper's tables."""


# ----------------------------------------------------------------------------------------------- user interface
_ENGINE = None


def get_engine():
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = DemoEngine()
    return _ENGINE


def diagnose(scenario, size, onset, policy, seed):
    eng = get_engine()
    size = eng.default_size(scenario) if size is None else float(size)
    onset = int(onset)
    seed = DEFAULT_SEED if seed is None else int(seed)
    if seed < 0:
        raise ValueError("the seed must be 0 or larger")
    res = eng.run(scenario, size, onset, policy, seed)
    table = res["summary"].copy()
    table["share of runs correct"] = table["share of runs correct"].map(lambda v: f"{v:.0%}")
    msg = "\n".join(f"- {w}" for w in res["warnings"]) if res["warnings"] else ""
    return eng.figure(res), table, msg


def size_label(scenario):
    import gradio as gr
    eng = get_engine()
    _, _, mode = SCENARIOS[scenario]
    if mode is None:
        return gr.update(label="fault size (not used for a healthy history)", value=0.0, interactive=False)
    unit, (lo, hi) = ("nm", eng.ns["SIZES"]["train"]["step"]) if mode == "step" else ("nm/run", eng.ns["SIZES"]["train"]["slope"])
    return gr.update(label=f"fault size ({unit}; training range {lo}-{hi}, either sign; default = simulator default)",
                     value=eng.default_size(scenario), interactive=True)


def build_ui():
    import gradio as gr
    eng = get_engine()
    first = "process ramp"
    with gr.Blocks(title="Process drift or metrology drift?") as demo:
        gr.Markdown("## Process drift or metrology drift?\nECE 8803 project demo. Simulate one 200-run CD history with "
                    "periodic reference measurements and see how four methods from DriftDiagnosis.ipynb diagnose it.")
        with gr.Row():
            scenario = gr.Dropdown(list(SCENARIOS), value=first, label="scenario")
            policy = gr.Dropdown(list(POLICIES), value="every 10", label="reference policy")
        with gr.Row():
            size = gr.Number(value=eng.default_size(first), label="fault size (nm/run; training range 0.006-0.015, either sign; default = simulator default)")
            onset = gr.Slider(50, 119, value=80, step=1, label="fault onset (run number of the first faulty run, 1-200)")
            seed = gr.Number(value=DEFAULT_SEED, precision=0, label=f"random seed (default {DEFAULT_SEED} is outside every notebook seed block)")
        btn = gr.Button("Simulate and diagnose", variant="primary")
        warn = gr.Markdown()
        plot = gr.Plot(label="history and diagnosis")
        table = gr.Dataframe(label="summary per method", interactive=False, wrap=True)
        gr.Markdown(SCOPE_NOTE)
        scenario.change(size_label, scenario, size)
        inputs = [scenario, size, onset, policy, seed]
        btn.click(diagnose, inputs, [plot, table, warn], api_name="diagnose")
        demo.load(diagnose, inputs, [plot, table, warn])
    return demo


if __name__ == "__main__":
    get_engine()
    build_ui().launch(share="--share" in sys.argv)
