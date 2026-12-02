"""Sensitivity of the note's conclusions to arbitrary choices (development only, NOT submitted).

Varies: trailing window length, window edges, window dates, the high-volatility rule.
For each variant it reports which of the note's four stress-window claims still hold:
  A  correlation above its full-sample value in the demand-driven windows (GFC, Covid-19)
  B  correlation below its full-sample value in the oil-supply windows (Ukraine, Iran war)
  C  the 50/50 portfolio is more volatile than XOM alone in GFC and Covid-19
  D  the 50/50 portfolio is less volatile than either stock in Ukraine and Iran war
  E  the 25/75 split costs volatility in GFC and Covid-19 and saves it in Ukraine and Iran war
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qmdrun  # noqa: E402

ns = qmdrun.run()
y, R_all, a, b = ns["y"], ns["R_all"], ns["asset_a"], ns["asset_b"]
corr_hat, sigma_hat, ANN = ns["corr_hat"], ns["sigma_hat"], ns["ANN"]
ya, yb = ns["ya"], ns["yb"]
rho_full = ns["rho_full"]
BASE = ns["STRESS"]
DEMAND, SUPPLY = ("GFC", "Covid-19"), ("Ukraine", "Iran war")


def window_numbers(slices):
    out = {}
    for k, (i0, i1) in slices.items():
        sub = R_all.iloc[i0:i1]
        out[k] = {"rho": corr_hat(ya[i0:i1], yb[i0:i1]),
                  **{c: np.sqrt(ANN) * sigma_hat(sub[c].to_numpy()) for c in ("DAL", "XOM", "PORT", "ALT")}}
    return out


def claims(w):
    A = all(w[k]["rho"] > rho_full for k in DEMAND)
    B = all(w[k]["rho"] < rho_full for k in SUPPLY)
    C = all(w[k]["PORT"] > w[k]["XOM"] for k in DEMAND)
    D = all(w[k]["PORT"] < min(w[k]["DAL"], w[k]["XOM"]) for k in SUPPLY)
    if abs(ns["W_ALT"][0] - 0.25) < 1e-12:            # old text: the 25/75 split costs volatility in demand windows, saves it in supply windows
        E = all(w[k]["ALT"] > w[k]["XOM"] for k in DEMAND) and all(w[k]["ALT"] < w[k]["XOM"] for k in SUPPLY)
    else:                                             # new text: the capped portfolio is at most 0.5 point riskier than XOM alone anywhere
        E = all(w[k]["ALT"] - w[k]["XOM"] < 0.005 for k in DEMAND + SUPPLY)
    return "".join(f"{n}{'Y' if ok else '-'} " for n, ok in zip("ABCDE", (A, B, C, D, E)))


def to_slices(spec):
    return {k: (y.index.searchsorted(pd.Timestamp(s)), y.index.searchsorted(pd.Timestamp(e), side="right"))
            for k, (s, e) in spec.items()}


print("Claims: A demand-window correlation above full sample; B supply-window correlation below it;")
print("        C 50/50 riskier than XOM in demand windows; D 50/50 less risky than both stocks in supply windows;")
print("        E old text: 25/75 costs volatility in demand windows and saves it in supply windows; new text: the capped portfolio is at most")
print("          0.5 point more volatile than XOM alone in any window. Y = holds.\n")

print("== 1. Base specification ==")
base = to_slices(BASE)
print("base", claims(window_numbers(base)))

print("\n== 2. Every window edge moved by -42, -21, -10, 0, +10, +21, +42 trading days (all combinations, per window) ==")
shifts = (-42, -21, -10, 0, 10, 21, 42)
for k in BASE:
    i0, i1 = base[k]
    rows = []
    for d0, d1 in itertools.product(shifts, shifts):
        if i1 + d1 - (i0 + d0) < 10:
            continue
        w = window_numbers({k: (i0 + d0, i1 + d1)})[k]
        rows.append((w["rho"], w["PORT"] - w["XOM"], w["PORT"] - min(w["DAL"], w["XOM"]), w["ALT"] - w["XOM"]))
    r = np.array(rows)
    n = len(r)
    demand = k in DEMAND
    holds = (r[:, 0] > rho_full) if demand else (r[:, 0] < rho_full)
    print(f"{k:9s} n={n:2d} rho range [{r[:, 0].min():+.2f}, {r[:, 0].max():+.2f}] | "
          f"rho on the claimed side of the full sample in {holds.sum()}/{n} | "
          + (f"50/50 riskier than XOM in {(r[:, 1] > 0).sum()}/{n}; 25/75 riskier than XOM in {(r[:, 3] > 0).sum()}/{n}"
             if demand else
             f"50/50 less risky than both in {(r[:, 2] < 0).sum()}/{n}; 25/75 less risky than XOM in {(r[:, 3] < 0).sum()}/{n}"))

print("\n== 3. Alternative window dates (plausible alternatives chosen without looking at results) ==")
ALT_SPECS = {
    "end of sample for Iran war": {**BASE, "Iran war": (BASE["Iran war"][0], ns["END_DATE"])},
    "Iran war ends at the ceasefire (8 Apr 2026)": {**BASE, "Iran war": (BASE["Iran war"][0], "2026-04-08")},
    "GFC from 1 Sep 2008 to 30 Jun 2009": {**BASE, "GFC": ("2008-09-01", "2009-06-30")},
    "Covid-19 from 1 Feb to 31 Mar 2020": {**BASE, "Covid-19": ("2020-02-01", "2020-03-31")},
    "Covid-19 from 19 Feb to 23 Mar 2020 (peak to trough)": {**BASE, "Covid-19": ("2020-02-19", "2020-03-23")},
    "Ukraine to 31 Dec 2022": {**BASE, "Ukraine": (BASE["Ukraine"][0], "2022-12-31")},
    "Ukraine to 31 Mar 2022": {**BASE, "Ukraine": (BASE["Ukraine"][0], "2022-03-31")},
}
for label, spec in ALT_SPECS.items():
    w = window_numbers(to_slices(spec))
    print(f"{label:55s} {claims(w)} rho: " + " ".join(f"{k}={w[k]['rho']:+.2f}" for k in spec))

print("\n== 4. Rolling window length: mean rolling correlation inside each window ==")
for win in (60, 120, 250):
    rc = ns["on_dates"](ns["rolling_corr"](ya, yb, win), win)
    means = {k: float(rc[m].mean()) for k, m in list(ns["in_window"].items())[:4]}
    print(f"{win:3d}-day: " + " ".join(f"{k}={v:+.2f}" for k, v in means.items()) + f" | full-sample mean of rolling = {rc.mean():+.2f}")

print("\n== 5. High-volatility rule: quantile and volatility window ==")
for win, q in itertools.product((40, 60, 120), (0.7, 0.8, 0.9)):
    vols = [ns["on_dates"](ns["rolling_sigma"](y[c].to_numpy(), win), win) for c in (a, b)]
    avg = ((vols[0] + vols[1]) / 2).shift(1)
    thr = np.quantile(avg.dropna(), q)
    hi, lo = (avg > thr).to_numpy(), (avg <= thr).to_numpy()
    print(f"window {win:3d}, quantile {q}: rho after high vol {corr_hat(ya[hi], yb[hi]):+.2f} vs other {corr_hat(ya[lo], yb[lo]):+.2f} "
          f"(n={hi.sum()} / {lo.sum()})")

print("\n== 6. Log versus simple returns for the correlation ==")
R = ns["R"]
for k, (i0, i1) in base.items():
    print(f"{k:9s} log {corr_hat(ya[i0:i1], yb[i0:i1]):+.3f} | simple {corr_hat(R[a].to_numpy()[i0:i1], R[b].to_numpy()[i0:i1]):+.3f}")
print(f"full      log {rho_full:+.3f} | simple {corr_hat(R[a].to_numpy(), R[b].to_numpy()):+.3f}")


if "cap_rule" in ns:                       # new-text package only
    rs, on = ns["rolling_sigma"], ns["on_dates"]
    Ra, Rb, mvw = ns["Ra"], ns["Rb"], ns["min_variance_weight"]
    print("\n== 7. The cap on DAL's weight ==")
    print("cap rule (stressed 60-day windows, at least half won): raw %.0f%%, cap %.0f%%, share won at the cap %.1f%%, at 25%%: %.1f%%" %
          (100 * ns["cap_raw"], 100 * ns["CAP"], 100 * ns["cap_shares"][int(round(100 * ns["CAP"]))], 100 * ns["cap_shares"][25]))
    print("27 variants (quantile x classification window x risk window):", sorted(int(round(100 * c)) for c in ns["cap_variants"]))
    for level in (0.4, 0.5, 0.6, 0.7):
        shares = ns["cap_shares"]; ok = np.where(shares >= level)[0]
        print(f"  share required {int(100 * level)}%: largest weight {100 * ns['CAP_GRID'][ok.max()] if len(ok) else 0:.0f}%")
    for q in (0.6, 0.7, 0.8, 0.9):
        print(f"  high-volatility quantile {q}: cap_raw = {100 * ns['cap_rule'](q=q)[0]:.0f}%")
    for rw in (20, 120, 250):
        print(f"  risk window {rw} days: cap_raw = {100 * ns['cap_rule'](rw=rw)[0]:.0f}%")
    idx = y.index
    for name, lo, hi_ in (("2007-2016", "2007-01-01", "2016-12-31"), ("2017-2026", "2017-01-01", "2026-12-31")):
        avg = ((on(rs(Ra, 60), 60) + on(rs(Rb, 60), 60)) / 2).shift(1)
        thr = np.quantile(avg.dropna(), 0.8)
        sx = on(rs(Rb, 60), 60).to_numpy()
        hi = ((avg > thr).to_numpy()) & ~np.isnan(sx) & ((idx >= lo) & (idx <= hi_))
        sh = np.array([np.mean(on(rs(w * Ra + (1 - w) * Rb, 60), 60).to_numpy()[hi] < sx[hi]) for w in ns["CAP_GRID"]])
        ok = np.where(sh >= 0.5)[0]
        print(f"  sub-period {name}: {int(hi.sum())} stressed days, cap_raw {100 * ns['CAP_GRID'][ok.max()]:.0f}%, share at 10%: {100 * sh[10]:.0f}%")
    # the rule that was REJECTED: break-even weight (twice the variance-minimising weight) of the four stress windows
    print("\n-- rejected rule: largest weight never riskier than XOM alone in any of the four windows (min of 2 x w*) --")
    print("exact: " + ", ".join(f"{k} {200 * ns['by_window'][k]['w_star']:.1f}%" for k in ns["STRESS"]) + f" -> {200 * min(ns['by_window'][k]['w_star'] for k in ns['STRESS']):.1f}%")
    shifts = (-42, -21, -10, 0, 10, 21, 42)
    for k, (s_, e_) in ns["STRESS"].items():
        i0, i1 = y.index.searchsorted(pd.Timestamp(s_)), y.index.searchsorted(pd.Timestamp(e_), side="right")
        be = [200 * mvw(Ra[i0 + d0:i1 + d1], Rb[i0 + d0:i1 + d1]) for d0 in shifts for d1 in shifts
              if i1 + d1 - i0 - d0 >= 10 and i0 + d0 >= 0 and i1 + d1 <= len(idx)]
        print(f"  {k:9s} break-even weight when the edges move: {min(be):6.1f}% .. {max(be):6.1f}% (median {np.median(be):.1f}%)")
    print("  => the rule depends on the 51-day Covid-19 window and moves from negative values to above 100%: not defensible; replaced by the stressed-window rule")

    print("\n== 8. How much independent information do the stressed windows carry? ==")
    sx = on(rs(Rb, 60), 60).to_numpy()
    pos = np.flatnonzero(ns["in_window"]["High vol."])
    won = {w: on(rs(w * Ra + (1 - w) * Rb, 60), 60).to_numpy() < sx for w in (0.05, 0.10, 0.11, 0.15, 0.25)}
    print(f"{len(pos)} stressed days; share of stressed windows won by the pair: " + ", ".join(f"{int(100 * w)}%: {100 * won[w][pos].mean():.1f}%" for w in won))
    for gap in (5, 20, 60):
        br = np.flatnonzero(np.diff(pos) > gap)
        eps = [pos[(pos >= a_) & (pos <= b_)] for a_, b_ in zip(np.r_[pos[0], pos[br + 1]], np.r_[pos[br], pos[-1]])]
        line = ", ".join(f"{int(100 * w)}%: majority won in {sum(won[w][e].mean() > 0.5 for e in eps)} of {len(eps)} episodes" for w in (0.10, 0.25))
        print(f"  gap of more than {gap:2d} trading days separates episodes -> {len(eps)} episodes; {line}")
    sel = [pos[0]]
    for q_ in pos[1:]:
        if q_ - sel[-1] >= 60:
            sel.append(q_)
    sel = np.array(sel)
    print(f"  non-overlapping windows (stressed days at least 60 trading days apart): {len(sel)} windows; won at 10%: {won[0.10][sel].sum()} ({100 * won[0.10][sel].mean():.0f}%), "
          f"at 11%: {100 * won[0.11][sel].mean():.0f}%, at 15%: {100 * won[0.15][sel].mean():.0f}%, at 25%: {won[0.25][sel].sum()} ({100 * won[0.25][sel].mean():.0f}%)")
    print("  => with so few independent windows, 52% at 10% is indistinguishable from a coin flip and from 43% at 25%: the stressed-window rule cannot by itself")
    print("     separate 10% from 25%. The case for 10% rests on the cost-benefit in the four windows and at the worst crisis correlation (see dev/explainer.md).")
    s_a_, s_b_ = ns["s_a"], ns["s_b"]
    for w in (0.05, 0.10, 0.15, 0.25):
        print(f"  cost at the worst crisis correlation with full-sample volatilities, DAL weight {int(100 * w)}%: {100 * (ns['pair_volatility'](w, ns['rho_worst'], s_a_, s_b_) - s_b_):+.2f} point")
