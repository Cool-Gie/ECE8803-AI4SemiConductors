"""Checks for app.py without the user interface.

Run from the repo root:   python test_app.py        (about a minute; pytest test_app.py also works if pytest is installed)

1. The models fitted at startup are the notebook's: limits and thresholds equal the values DriftDiagnosis.ipynb saved in results/.
2. One history per scenario: output shapes, the methods see only the model inputs, and the summary table equals what the
   notebook's own functions give when called directly.
3. Fresh histories (seeds never used by the notebook): the Kalman every-10 summary is recomputed and compared with the
   reported one. Nothing is tuned here.
4. The user-interface callback returns a figure, a table and a message, and the interface builds.
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import app

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
SEED = app.DEFAULT_SEED

# Fresh seeds for check 3: outside every notebook block and outside the demo default.
# Drift histories: 600000 + 1000 * k + i (k = single-fault scenario index, i < 150); onsets from default_rng([29, k, i]).
# Healthy histories: 650000 + i (i < 500).
FRESH_DRIFT, FRESH_STRIDE, FRESH_HEALTHY, FRESH_ONSET_TAG = 600000, 1000, 650000, 29
REPRO_TOLERANCE = 0.03     # share correct may differ from the reported value by sampling noise; 0.03 is about 4 standard errors
RTOL = 1e-9                # limits are quantiles of the same numbers; different numpy versions change only the last digits

_ENG = None


def engine():
    global _ENG
    if _ENG is None:
        _ENG = app.get_engine()
    return _ENG


def manifest():
    import json
    with open(os.path.join(RESULTS, "manifest.json"), encoding="utf8") as f:
        return json.load(f)


# ------------------------------------------------------------------------------------- 1. startup = notebook
def test_limits_and_thresholds_match_saved_results():
    eng, m = engine(), manifest()
    sched = m["scheduling"]
    tuned = pd.read_csv(os.path.join(RESULTS, "ablation_tuned_rule.csv"))
    tuned = tuned[(tuned["method"] == "rule baseline (tuned)") & (tuned["scenario"] == "healthy")].set_index("policy")
    for label, (every, od, wq) in app.POLICIES.items():
        mon = eng.mon[("rule (default)", label)]
        if wq is None:                    # the six policies of sections 5 to 7
            L = m["classifier"]["monitor_limits_per_policy"][label]
            thr = m["classifier"]["alarm_threshold_per_policy"]["all features"][label]
            klim = m["kalman"]["limits_per_policy"][label]["2-state"]
        else:                             # section 8: every 200 + on demand (rule, classifier), every 200 + warning 90% (Kalman)
            L = {"L_cd": sched["rule_baseline"]["L_cd"][str(every)], "L_ref": sched["rule_baseline"]["L_ref_used"][str(every)]}
            thr = sched["classifier"]["alarm_threshold_per_policy"][f"every {every} + on demand"]
            klim = sched["kalman"]["limits_per_policy"][f"every {every} + warning {int(round(wq * 100))}%"]
        assert np.isclose(mon.L_cd, L["L_cd"], rtol=RTOL) and np.isclose(mon.L_ref, L["L_ref"], rtol=RTOL), f"rule limits, {label}"
        assert np.isclose(eng.thr[label], thr, rtol=RTOL), _clf_message(m, label, eng.thr[label], thr)
        for k in ("s", "m", "d"):
            assert np.isclose(eng.klim[label][k], klim[k], rtol=RTOL), f"Kalman limit z_{k}, {label}"
        if label in tuned.index:          # the tuned rule was reported for the six notebook policies
            mt = eng.mon[("rule (tuned)", label)]
            assert (mt.lam_cd, mt.lam_ref) == (tuned.loc[label, "lam_cd"], tuned.loc[label, "lam_ref"]), f"tuned rule settings, {label}"
            assert np.isclose(mt.L_cd, tuned.loc[label, "L_cd"], rtol=RTOL) and np.isclose(mt.L_ref, tuned.loc[label, "L_ref"], rtol=RTOL), f"tuned rule limits, {label}"
    level = sched["warning"]["levels_on_z_s"]["every 200 + warning 90%"]
    assert np.isclose(eng.warn[app.KALMAN_WARNING], level, rtol=RTOL), "Kalman warning level"
    nm = m["kalman"]["noise_model"]
    assert all(np.isclose(eng.ns["NM"][k], nm[k], rtol=RTOL) for k in nm), "Kalman noise model"


def _clf_message(m, label, got, saved):
    """Explain a classifier-threshold mismatch: most often results/ were made with another scikit-learn version."""
    from importlib.metadata import version
    msg = f"classifier alarm threshold, {label}: fitted now {got:.6f}, saved in results/ {saved:.6f}."
    made, have = m["versions"].get("scikit_learn"), version("scikit-learn")
    if made != have:
        msg += (f" results/ were produced with scikit-learn {made}, installed is {have}; the classifier fit differs between"
                " versions. Rerun DriftDiagnosis.ipynb with the installed versions (or install the versions in results/manifest.json),"
                " then rerun this test.")
    return msg


# ------------------------------------------------------------------------------------- 2. one history per scenario
def _direct(eng, h, policy):
    """The four methods called straight from the notebook namespace, on the FULL history (truth columns included)."""
    ns = eng.ns
    every, od, wq = app.POLICIES[policy]
    out = {}
    o_def = eng.mon[("rule (default)", policy)].run(h, every=every, on_demand=od)
    o_tun = eng.mon[("rule (tuned)", policy)].run(h, every=every, on_demand=od)
    out["rule (default)"] = (o_def["state"], o_def["used_ref"])
    out["rule (tuned)"] = (o_tun["state"], o_tun["used_ref"])
    m, idx = ns["MODELS"][ns["M_CLF"]]
    P = m.predict_proba(ns["features"](h, eng.mon[("rule (default)", policy)], o_def)[:, idx])
    out["classifier"] = (ns["decide"](P, eng.thr[policy], o_def["used_ref"]), o_def["used_ref"])
    r, e = ns["model_inputs"]([h], ns["base"])
    k = ns["kalman_filter"](r, e, ns["NM"], ns["REF_VAR"], ns["Q_D"], ns["Q_M"], every, od if wq is None else False,
                            eng.klim[policy], False, eng.warn.get(policy), ns["GAP"])
    out["Kalman 2-state"] = (k["state"][0], k["used"][0])
    return out


def test_one_history_per_scenario():
    eng = engine()
    ns = eng.ns
    for scenario in app.SCENARIOS:
        for policy in ("every 10", "every 40 + on demand", app.KALMAN_WARNING):
            res = eng.run(scenario, eng.default_size(scenario), 80, policy, SEED)
            h, tr = res["history"], res["truth"]
            assert len(h) == 200 and list(res["summary"]["method"]) == app.METHODS
            assert res["summary"].shape == (4, 7)
            for name in app.METHODS:
                st, used = res["methods"][name]["state"], np.asarray(res["methods"][name]["used"])
                assert len(st) == 200 and used.shape == (200,) and used.dtype == bool
                assert set(st) <= {"healthy", "unknown", "process", "metrology", "both"}
            if scenario == "healthy":
                assert tr["onset"] is None
            else:
                assert tr["onset"] == 79          # onset input 80 = run_id 80 = 0-based index 79
            # the methods give the same states when the truth columns are present and scrambled: they do not read them
            hs = h.copy()
            hs["true_cd_nm"] = np.random.default_rng(0).normal(size=len(hs))
            hs["process_fault_active"] = ~hs["process_fault_active"]
            direct = _direct(eng, hs, policy)
            for name in app.METHODS:
                assert np.array_equal(np.asarray(direct[name][0], object), np.asarray(res["methods"][name]["state"], object)), (scenario, policy, name)
                assert np.array_equal(direct[name][1], res["methods"][name]["used"]), (scenario, policy, name)
            # the summary table equals the notebook's score_diagnosis on those states
            for i, name in enumerate(app.METHODS):
                d = ns["score_diagnosis"](direct[name][0], tr["state"], tr["onset"])
                row = res["summary"].iloc[i]
                assert row["false alarms before onset (runs)"] == d["false_alarms"]
                assert row["references used"] == int(np.sum(direct[name][1]))
                if tr["onset"] is None:
                    assert np.isclose(row["share of runs correct"], np.mean(np.asarray(direct[name][0]) == "healthy"))
                else:
                    assert np.isclose(row["share of runs correct"], d["frac_correct"])
                    assert row["first cause correct"] == ("yes" if d["first_call_correct"] else "no")
                    assert row["detection delay (runs)"] == (d["delay"] if np.isfinite(d["delay"]) else "not detected")


def test_size_and_seed_warnings():
    eng = engine()
    assert eng.warnings("process step", 1.0, 80, SEED) == []
    assert any("outside the training range" in w for w in eng.warnings("process step", 2.0, 80, SEED))
    assert any("outside the training range" in w for w in eng.warnings("metrology ramp", 0.03, 80, SEED))
    assert any("classifier training" in w for w in eng.warnings("process ramp", 0.012, 80, 10005))
    assert eng.warnings("healthy", 0.0, 80, SEED) == []
    # at the simulator's default size the history is the notebook's drift-test scenario exactly
    assert eng.history_config("metrology ramp", eng.default_size("metrology ramp"), 77) == eng.ns["scenario_config"]("metrology ramp", 77)
    cfg = eng.history_config("process ramp", 0.010, 77)
    assert cfg["process_ramp_slope_nm_per_run"] == 0.010 and np.isclose(cfg["process_ramp_max_abs_nm"], 1.0)


# ------------------------------------------------------------------------------------- 3. fresh seeds, Kalman every 10
def fresh_summary(policy="every 10", n_drift=150, n_healthy=500):
    """Every method's every-10 summary on fresh histories, scored like summary_comparison.csv
    (mean over the four single-fault scenarios; delay = median of the four scenario medians)."""
    eng = engine()
    ns = eng.ns
    states = {m: {} for m in app.METHODS}
    healthy = {m: [] for m in app.METHODS}
    for i in range(n_healthy):
        res = eng.run("healthy", 0.0, 80, policy, FRESH_HEALTHY + i)
        for m in app.METHODS:
            healthy[m].append(np.asarray(res["methods"][m]["state"], object) != ns["HEALTHY"])
    for k, scen in enumerate(ns["SINGLE"]):
        rows = {m: [] for m in app.METHODS}
        for i in range(n_drift):
            onset = int(np.random.default_rng([FRESH_ONSET_TAG, k, i]).integers(ns["CONFIG"]["onset_low"], ns["CONFIG"]["onset_high"]))
            res = eng.run(scen, eng.default_size(scen), onset, policy, FRESH_DRIFT + FRESH_STRIDE * k + i)
            for m in app.METHODS:
                rows[m].append(ns["score_diagnosis"](res["methods"][m]["state"], res["truth"]["state"], res["truth"]["onset"]))
        for m in app.METHODS:
            states[m][scen] = ns["summarize_diagnosis"](rows[m])
    out = []
    for m in app.METHODS:
        s = ns["summarize"](healthy[m], [None] * len(healthy[m]))
        d = states[m]
        out.append({"method": m, "far_run": s["far_run"], "far_history": s["far_history"],
                    "frac_correct": float(np.mean([d[x]["mean_frac_correct"] for x in d])),
                    "delay_correct": float(np.median([d[x]["median_delay_correct"] for x in d])),
                    "first_ok": float(np.mean([d[x]["p_first_call_correct"] for x in d]))})
    return pd.DataFrame(out)


def test_fresh_seed_kalman_every10():
    t = time.time()
    fresh = fresh_summary()
    paper = pd.read_csv(os.path.join(RESULTS, "summary_comparison.csv"))
    paper = paper[paper["policy"] == "every 10"].set_index("method")
    print(f"\nfresh-seed every-10 summary ({time.time() - t:.0f} s); reported value in brackets")
    for _, r in fresh.iterrows():
        p = paper.loc[r["method"]]
        print(f"  {r['method']:15s} share correct {r['frac_correct']:.3f} [{p['frac_correct']:.3f}]   "
              f"delay to correct {r['delay_correct']:.2f} [{p['delay_correct']:.2f}]   first call ok {r['first_ok']:.3f} [{p['first_ok']:.3f}]   "
              f"false alarms per run {r['far_run']:.5f} [{p['far_run']:.5f}]   per history {r['far_history']:.3f} [{p['far_history']:.3f}]")
    k = fresh.set_index("method").loc["Kalman 2-state"]
    assert abs(k["frac_correct"] - paper.loc["Kalman 2-state", "frac_correct"]) <= REPRO_TOLERANCE


# ------------------------------------------------------------------------------------- 4. user-interface callback
def test_ui_callback_and_build():
    from matplotlib.figure import Figure
    engine()
    for scenario in app.SCENARIOS:
        fig, table, msg = app.diagnose(scenario, None, 80, "every 10", SEED)
        assert isinstance(fig, Figure) and isinstance(table, pd.DataFrame) and isinstance(msg, str)
        assert table.shape == (4, 7) and msg == ""
    _, _, msg = app.diagnose("process step", 2.0, 80, "every 10", SEED)
    assert "outside the training range" in msg
    demo = app.build_ui()
    assert demo is not None


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    engine()
    print(f"startup: {engine().timings}")
    tests = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for f in tests:
        t = time.time()
        try:
            f()
            print(f"PASS {f.__name__} ({time.time() - t:.1f} s)")
        except Exception as exc:          # report every test, then exit non-zero
            failed += 1
            print(f"FAIL {f.__name__} ({time.time() - t:.1f} s): {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed} passed, {failed} failed, {time.time() - t0:.0f} s in total")
    sys.exit(1 if failed else 0)
