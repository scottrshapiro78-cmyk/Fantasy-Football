"""Dec 1 2026: when the model's own read (season average + recent form) disagrees with FantasyPros on a QB start/sit,
who is right? Prompted by week 12: the model said Dak (20.6) over Lawrence (19.1), the Nov 26 QB fix and FantasyPros
said Lawrence; Dak scored 25.54, Lawrence 16.42 (Burbs).

Uses the per-player-week table from study_consensus_misses.py (build first, LAST_2026=12 to include week 12).
Every prediction for a season comes from a fit on the other seasons (leave-one-season-out); ECR is converted to points
the same way. Pairs: two QBs in the same week, both inside the top 20 by model or ECR (the start/sit pool).

LAST_2026=12 PYTHONPATH=src python3 scripts/study_consensus_misses.py build
PYTHONPATH=src python3 scripts/study_form_vs_consensus.py
"""
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, "scripts")
from study_consensus_misses import frame, loso  # noqa: E402

RNG = np.random.default_rng(7)
NEW = ["base", "eff", "dimp", "implvl", "q", "returning"]  # the Nov 26 QB formula's inputs (PR #4)


def ecr_points(q):
    """FantasyPros rank -> points, fitted on the other seasons (median regression on log rank)."""
    q = q.assign(lecr=np.log(q.ecr))
    out = pd.Series(index=q.index, dtype=float)
    for s in q.season.unique():
        tr, te = q[q.season != s], q[q.season == s]
        m = sm.QuantReg(tr.y, sm.add_constant(tr[["lecr"]])).fit(q=0.5)
        out[te.index] = m.predict(sm.add_constant(te[["lecr"]], has_constant="add"))
    return out


def pairs(q):
    rows = []
    for (s, w), g in q.groupby(["season", "week"]):
        g = g.reset_index(drop=True)
        i, j = np.triu_indices(len(g), 1)
        a, b = g.iloc[i].reset_index(drop=True), g.iloc[j].reset_index(drop=True)
        p = pd.DataFrame({"season": s, "week": w, "wk": f"{s}-{w}", "a": a.player_display_name, "b": b.player_display_name,
                          "dy": a.y.values - b.y.values})
        for c in ["old", "new", "form", "ecrpts", "blend", "newform", "sofar", "l3"]:
            p["d_" + c] = a[c].values - b[c].values
        p["d_ecr"] = b.ecr.values - a.ecr.values  # positive = experts prefer a
        rows.append(p)
    p = pd.concat(rows, ignore_index=True)
    return p[p.dy != 0]


def boot(x, wk, n=2000):
    """95% interval for a mean, resampling whole weeks (pairs in one week share outcomes)."""
    df = pd.DataFrame({"x": x.values, "wk": wk.values})
    g = df.groupby("wk").x.agg(["sum", "count"])
    s, c = g["sum"].values, g["count"].values
    idx = RNG.integers(0, len(g), (n, len(g)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return np.percentile(m, [2.5, 97.5])


def line(label, right, dy, wk):
    lo, hi = boot(right.astype(float), wk)
    return f"{label:<62} n={len(right):>5} weeks={wk.nunique():>3}  right {right.mean():.0%} ({lo:.0%}-{hi:.0%})  avg edge {dy.mean():+.1f} pts"


def main():
    q = frame("burbs")
    q = q[(q.position == "QB") & q.ecr.notna()].copy()
    q["old"] = q["prod"]
    q["new"], _ = loso(q, NEW)
    q["form"] = q["l3_burbs"].fillna(q.sofar)
    q["l3"] = q["form"]
    q["l3dev"] = (q.form - q.sofar).fillna(0)
    q["newform"], coef = loso(q, NEW + ["l3dev"])
    q["ecrpts"] = ecr_points(q)
    q["blend"] = (q.new + q.ecrpts) / 2
    print("QB player-weeks:", len(q), "seasons", sorted(q.season.unique()), "| last-3 deviation weight (median over folds):",
          round(coef["l3dev"], 3))

    print("\nMiss per QB-week (average absolute error, Burbs points)")
    for c in ["old", "new", "newform", "form", "ecrpts", "blend"]:
        e = (q[c] - q.y).abs()
        print(f"  {c:<8} all {e.mean():.2f}   2026 {e[q.season == 2026].mean():.2f}")

    p = pairs(q)
    print(f"\nPairs: {len(p)} from {p.wk.nunique()} weeks (2026: {int((p.season == 2026).sum())} pairs, {p[p.season == 2026].wk.nunique()} weeks)")
    print("\n1) Pick the higher of each pair (all pairs, ties dropped)")
    for c in ["old", "new", "newform", "form", "ecr", "blend"]:
        d = p["d_" + c]
        k = d != 0
        print("  " + line(c, (np.sign(d[k]) == np.sign(p.dy[k])), p.dy[k] * np.sign(d[k]), p.wk[k]))

    print("\n2) Model vs FantasyPros when they disagree: share where the model's side scored more")
    for c in ["old", "new"]:
        for lo in [0, 2, 4]:
            k = (np.sign(p["d_" + c]) != np.sign(p.d_ecr)) & (p.d_ecr != 0) & (p["d_" + c].abs() >= lo)
            for yrs, kk in [("2021-26", k), ("2026", k & (p.season == 2026))]:
                print("  " + line(f"{c}, model margin {lo}+ pts, {yrs}", np.sign(p["d_" + c][kk]) == np.sign(p.dy[kk]),
                                  p.dy[kk] * np.sign(p["d_" + c][kk]), p.wk[kk]))

    print("\n3) The Dak case: experts rank QB B ahead, but QB A is ahead on BOTH season average and last 3 games")
    base = (p.d_ecr != 0)
    a_hot = lambda m_s, m_l: ((np.sign(p.d_ecr) < 0) & (p.d_sofar >= m_s) & (p.d_l3 >= m_l)) | \
                             ((np.sign(p.d_ecr) > 0) & (p.d_sofar <= -m_s) & (p.d_l3 <= -m_l))
    for m_s, m_l in [(0, 0), (1, 3), (2, 5), (2, 8), (3, 10)]:
        k = base & a_hot(m_s, m_l)
        side = -np.sign(p.d_ecr[k])  # the hot / higher-average QB
        print("  " + line(f"A ahead by {m_s}+ season avg and {m_l}+ last-3", np.sign(p.dy[k]) == side, p.dy[k] * side, p.wk[k]))
        k26 = k & (p.season == 2026)
        side = -np.sign(p.d_ecr[k26])
        print("  " + line("   2026 only", np.sign(p.dy[k26]) == side, p.dy[k26] * side, p.wk[k26]))

    print("\n4) Recent form alone vs experts: experts rank B ahead, A's last 3 is higher (season average either way)")
    for m_l in [3, 5, 8, 10]:
        k = base & (((np.sign(p.d_ecr) < 0) & (p.d_l3 >= m_l)) | ((np.sign(p.d_ecr) > 0) & (p.d_l3 <= -m_l)))
        side = -np.sign(p.d_ecr[k])
        print("  " + line(f"A's last-3 higher by {m_l}+", np.sign(p.dy[k]) == side, p.dy[k] * side, p.wk[k]))

    print("\n5) Close calls only (experts' ranks within 3 spots, both top-15 by ECR), A ahead on both averages")
    q2 = q.set_index(["season", "week", "player_display_name"]).ecr
    ea = q2.reindex(pd.MultiIndex.from_arrays([p.season, p.week, p.a])).values
    eb = q2.reindex(pd.MultiIndex.from_arrays([p.season, p.week, p.b])).values
    close = (np.abs(ea - eb) <= 3) & (ea <= 15) & (eb <= 15)
    for m_s, m_l in [(0, 0), (1, 5), (2, 8)]:
        k = base & close & a_hot(m_s, m_l)
        side = -np.sign(p.d_ecr[k])
        print("  " + line(f"close, A ahead by {m_s}+ avg and {m_l}+ last-3", np.sign(p.dy[k]) == side, p.dy[k] * side, p.wk[k]))

    wk12 = q[(q.season == 2026) & (q.week == 12) & q.player_display_name.isin(["Dak Prescott", "Trevor Lawrence"])]
    print("\nWeek 12 check (out-of-season fits):")
    print(wk12[["player_display_name", "ecr", "sofar", "l3", "old", "new", "newform", "ecrpts", "blend", "y"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
