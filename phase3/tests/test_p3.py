"""Synthetic tests (a)-(g) from PLAN.md step 3.4, plus evaluate hand example (3.5)."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import p3  # noqa: F401,E402
from p3.evaluate import evaluate, rmse, verdict  # noqa: E402
from p3.schedules import SCHEDULES, eligible_people, numbered, predict_person, run_schedules  # noqa: E402
from p3.weighting import choose_h, weighted_mean  # noqa: E402


def synth(n_people=12, n_visits=10, seed=0, drift=0.0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_people):
        level = 100 + 10 * rng.standard_normal()
        for v in range(n_visits):
            rows.append({"subject": f"{i:03d}",
                         "visit": pd.Timestamp("2026-01-01") + pd.Timedelta(days=v),
                         "GLU": level + drift * v + rng.standard_normal(),
                         "MEAN24": level + rng.standard_normal(),
                         "SD24": 20 + rng.standard_normal()})
    return pd.DataFrame(rows)


def test_a_schedules_pick_stated_visits():
    assert SCHEDULES["cgmacros"][2]["spaced"] == (1, 5)
    assert SCHEDULES["cgmacros"][3]["late"] == (3, 4, 5)
    assert SCHEDULES["cgmacros"][1]["mid"] == (3,)
    assert SCHEDULES["bigideas"][2] == {"early": (1, 2), "spaced": (1, 3), "late": (2, 3)}
    d = numbered(synth(), "GLU")
    own = d[d.subject == "000"]
    assert own[own.vnum.isin((1, 5))]["visit"].dt.day.tolist() == [1, 5]


def test_b_test_days_identical_across_schedules():
    out = run_schedules("cgmacros", synth())
    for (_, _), g in out.groupby(["target", "k"]):
        sets = [set(zip(x.subject, x.visit)) for _, x in g.groupby("schedule")]
        assert all(s == sets[0] for s in sets)


def test_c_test_values_do_not_change_predictions_or_h():
    table = synth()
    d1 = numbered(table, "GLU")
    p1 = predict_person(d1, "GLU", "000", (1, 2), 5)
    h1 = choose_h(d1, "GLU", "000")
    changed = table.copy()
    mask = (changed.subject == "000") & (changed.visit.dt.day > 5)
    changed.loc[mask, "GLU"] += 1000
    d2 = numbered(changed, "GLU")
    p2 = predict_person(d2, "GLU", "000", (1, 2), 5)
    assert [r["pred"] for r in p1] == [r["pred"] for r in p2]
    assert choose_h(d2, "GLU", "000") == h1


def test_d_calibration_value_changes_predictions():
    table = synth()
    d1 = numbered(table, "GLU")
    changed = table.copy()
    changed.loc[(changed.subject == "000") & (changed.visit.dt.day == 1), "GLU"] += 50
    d2 = numbered(changed, "GLU")
    assert (predict_person(d1, "GLU", "000", (1, 2), 5)[0]["pred"]
            != predict_person(d2, "GLU", "000", (1, 2), 5)[0]["pred"])


def test_e_n_eff():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    _, n_eff = weighted_mean(y, np.arange(5.0), math.inf)
    assert n_eff == 5.0
    for h in (1.0, 2.0, 4.0, 8.0):
        _, n_eff = weighted_mean(y, np.arange(5.0), h)
        assert 1.0 <= n_eff <= 5.0


def test_f_h_selection_never_reads_held_out():
    table = synth()
    d1 = numbered(table, "GLU")
    changed = table.copy()
    changed.loc[changed.subject == "000", "GLU"] += 5000  # all of held-out person's values
    d2 = numbered(changed, "GLU")
    assert choose_h(d1, "GLU", "000") == choose_h(d2, "GLU", "000")


def test_g_drifting_person_late_beats_early():
    errs = {"early": [], "late": []}
    for seed in range(30):
        out = run_schedules("cgmacros", synth(n_people=8, seed=seed, drift=3.0))
        g = out[(out.target == "GLU") & (out.k == 2)]
        for name in errs:
            x = g[g.schedule == name]
            errs[name].append(np.mean((x.y - x.pred) ** 2))
    assert np.mean(errs["late"]) < np.mean(errs["early"])


def test_evaluate_hand_example():
    assert rmse(np.array([3.0, 4.0])) == math.sqrt(12.5)
    assert verdict(-1.5, 0.01) == "win for first"
    assert verdict(1.5, 0.01) == "win for second"
    assert verdict(-0.5, 0.01) == "no reliable difference"
    assert verdict(-2.0, 0.20) == "no reliable difference"
    # identical predictions -> diff 0, Wilcoxon P = 1
    rows = []
    for sched in ("early", "spaced", "late"):
        for i in range(6):
            rows.append({"dataset": "cgmacros", "target": "GLU", "k": 2, "schedule": sched,
                         "subject": f"{i:03d}", "visit": pd.Timestamp("2026-01-10"),
                         "y": 100.0 + i, "pred": 100.0})
    for sched in ("early", "mid", "late"):
        for i in range(6):
            rows.append({"dataset": "cgmacros", "target": "GLU", "k": 1, "schedule": sched,
                         "subject": f"{i:03d}", "visit": pd.Timestamp("2026-01-10"),
                         "y": 100.0 + i, "pred": 100.0})
    for sched in ("early", "spaced", "late"):
        for i in range(6):
            rows.append({"dataset": "cgmacros", "target": "GLU", "k": 3, "schedule": sched,
                         "subject": f"{i:03d}", "visit": pd.Timestamp("2026-01-10"),
                         "y": 100.0 + i, "pred": 100.0})
    for sched in ("weighted", "unweighted"):
        for i in range(6):
            rows.append({"dataset": "cgmacros", "target": "GLU", "k": 5, "schedule": sched,
                         "subject": f"{i:03d}", "visit": pd.Timestamp("2026-01-10"),
                         "y": 100.0 + i, "pred": 100.0})
    _, comp = evaluate(pd.DataFrame(rows), n_boot=50)
    h1 = comp[comp.hypothesis == "H1"]
    assert (h1.diff_RMSE == 0).all() and (h1.p_value == 1.0).all()
    assert (comp[comp.hypothesis == "exploratory"].p_value.isna()).all()
