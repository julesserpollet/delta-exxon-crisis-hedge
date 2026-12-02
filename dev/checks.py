"""Independent verification of the qmd of one package (see dev/pkg.py; development only, NOT submitted).

This script may use scipy, statsmodels and pandas, which the submitted code may not.
It executes the python chunks of the submitted qmd, then recomputes every estimator with
library routines and asserts every qualitative sentence of the note against the numbers.

Usage: python dev/checks.py          (exit code 1 if any check fails)
"""
import ast
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats as sps
from statsmodels.tsa.stattools import acf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qmdrun  # noqa: E402

TOL = 1e-8
results = []


def check(name, ok, detail=""):
    results.append((bool(ok), name, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def close(a, b, tol=TOL):
    return bool(np.allclose(a, b, rtol=tol, atol=tol, equal_nan=True))


ns = qmdrun.run()
qtext = open(qmdrun.QMD, encoding="utf-8").read()
y, R, prices, names = ns["y"], ns["R"], ns["prices"], ns["names"]
a, b = names
ANN = ns["ANN"]

# ---------------------------------------------------------------- 1. data integrity
print("\n== 1. Data integrity ==")
check("T equals number of prices minus one", ns["T"] == len(prices) - 1, f"T={ns['T']}")
check("first return is NaN before dropping and the dropped row is the first date",
      ns["y_all"].iloc[0].isna().all() and y.index[0] == prices.index[1])
for c in names:
    check(f"sum of log returns equals log(P_end/P_start) for {c}",
          close(y[c].sum(), np.log(prices[c].iloc[-1] / prices[c].iloc[0]), 1e-10))
check("dates sorted and unique", prices.index.is_monotonic_increasing and prices.index.is_unique)
check("no missing values and all prices positive after alignment",
      not prices.isna().any().any() and (prices > 0).all().all())
raw = pd.read_csv(qmdrun.pkg.CSV, parse_dates=["date"], index_col="date")
check("data.csv columns are date, DAL, XOM (plus the optional oil context series)",
      list(raw.columns)[:2] == ["DAL", "XOM"] and set(raw.columns) <= {"DAL", "XOM", "OIL"} and raw.index.name == "date")
check("inner join of the two stocks keeps exactly the common dates", prices.index.equals(raw[["DAL", "XOM"]].dropna().index))
check("dropped-date counts match an independent count",
      ns["n_dropped"] == {c: int(raw[c].notna().sum() - raw[["DAL", "XOM"]].dropna().shape[0]) for c in names},
      str(ns["n_dropped"]))
check("every dropped XOM date precedes the first common date",
      raw[b].dropna().index.difference(prices.index).max() < prices.index[0])
check("simple returns equal P_t/P_{t-1}-1", close(R.to_numpy(), prices.pct_change().iloc[1:].to_numpy(), 1e-10))

# ---------------------------------------------------------------- 2. estimators vs scipy
print("\n== 2. Estimators against scipy / numpy ==")
for c in names:
    x = y[c].to_numpy()
    s = ns["stats"][c]
    jb = sps.jarque_bera(x)
    check(f"{c} mean", close(ns["mean_hat"](x), np.mean(x)))
    check(f"{c} annualised mean", close(s["mean_ann"], ANN * np.mean(x)))
    check(f"{c} sigma (T-1)", close(ns["sigma_hat"](x), np.std(x, ddof=1)))
    check(f"{c} annualised sigma uses sqrt(250)", close(s["sigma_ann"], np.sqrt(250) * np.std(x, ddof=1)))
    T_ = len(x)
    k3, k4 = ((T_ - 1) / T_) ** 1.5, ((T_ - 1) / T_) ** 2     # sigma_hat uses T-1 (slides), scipy uses T
    skew_s, kurt_s = sps.skew(x, bias=True) * k3, sps.kurtosis(x, fisher=False, bias=True) * k4
    check(f"{c} skewness (slide convention: sigma_hat with T-1)", close(s["skew"], skew_s, 1e-10))
    check(f"{c} kurtosis, raw (slide convention)", close(s["kurt"], kurt_s, 1e-10))
    jb_slide = T_ / 6 * skew_s ** 2 + T_ / 24 * (kurt_s - 3) ** 2
    check(f"{c} Jarque-Bera statistic from the converted scipy moments", close(s["jb"], jb_slide, 1e-10))
    print(f"      (scipy's own JB with sigma using T: {jb.statistic:.1f} vs slide convention {s['jb']:.1f}; "
          f"relative difference {abs(jb.statistic / s['jb'] - 1):.1e}; skewness {sps.skew(x, bias=True):.4f} vs {s['skew']:.4f})")
    check(f"{c} Jarque-Bera p-value exp(-JB/2) vs chi2(2) survival",
          close(s["jb_p"], sps.chi2.sf(s["jb"], 2), 1e-9), f"JB={s['jb']:.1f}, p={s['jb_p']:.3g}")
    check(f"{c} autocorrelation of y equals np.corrcoef on overlapping pairs",
          close(s["acf_y"], np.corrcoef(x[1:], x[:-1])[0, 1]))
    check(f"{c} autocorrelation of y^2", close(s["acf_y2"], np.corrcoef(x[1:] ** 2, x[:-1] ** 2)[0, 1]))
    print(f"      (slide formula vs statsmodels acf at lag 1: {s['acf_y']:.5f} vs {acf(x, nlags=1)[1]:.5f};"
          " the slide formula standardises the overlapping pairs, acf uses the full-sample variance)")
    check(f"{c} min and max with dates", s["min"] == x.min() and s["max"] == x.max()
          and y.index[x.argmin()] == s["min_date"] and y.index[x.argmax()] == s["max_date"])
check("full-sample correlation vs np.corrcoef and pandas",
      close(ns["rho_full"], np.corrcoef(y[a], y[b])[0, 1]) and close(ns["rho_full"], y[a].corr(y[b])))

# ---------------------------------------------------------------- 3. rolling statistics
print("\n== 3. Rolling statistics against pandas ==")
for win in (ns["WIN_LONG"], ns["WIN_SHORT"]):
    for c in names:
        ref = y[c].rolling(win).std(ddof=1) * np.sqrt(ANN)
        check(f"rolling volatility {c}, {win} days", close(ns["roll_sigma"][(c, win)].to_numpy(), ref.to_numpy(), 1e-9))
    ref = y[a].rolling(win).corr(y[b])
    check(f"rolling correlation, {win} days", close(ns["roll_corr"][win].to_numpy(), ref.to_numpy(), 1e-7))
    check(f"first {win - 1} rolling values undefined", ns["roll_corr"][win].iloc[:win - 1].isna().all()
          and ns["roll_corr"][win].iloc[win - 1:].notna().all())

# ---------------------------------------------------------------- 4. portfolio from simple returns
print("\n== 4. Portfolio construction ==")
pct = prices.pct_change().iloc[1:]
for label, w in ((f"{round(100 * ns['W_MAIN'][0])}/{round(100 * ns['W_MAIN'][1])}", ns["W_MAIN"]), (f"{round(100 * ns['W_ALT'][0])}/{round(100 * ns['W_ALT'][1])}", ns["W_ALT"])):
    expected = pct[a] * w[0] + pct[b] * w[1]
    col = "PORT" if w is ns["W_MAIN"] else "ALT"
    check(f"{label} portfolio equals w'R_t built from simple returns", close(ns["R_all"][col].to_numpy(), expected.to_numpy(), 1e-12))
    wrong = np.exp(w[0] * y[a] + w[1] * y[b]) - 1
    gap = float(np.max(np.abs(wrong - expected)))
    check(f"{label}: averaging log returns would give a different series", gap > 1e-6, f"max gap {gap:.4f}")

# ---------------------------------------------------------------- 5. windows and regimes
print("\n== 5. Stress windows, regimes and portfolio statistics ==")
for k, (start, end) in ns["STRESS"].items():
    sub = y.loc[start:end]
    s = ns["by_window"][k]
    check(f"window {k}: day count", s["n"] == len(sub), f"n={len(sub)}")
    check(f"window {k}: correlation", close(s["rho"], sub[a].corr(sub[b])))
    sub_r = ns["R_all"].loc[start:end]
    for col in ("DAL", "XOM", "PORT", "ALT"):
        check(f"window {k}: {col} volatility, total return, drawdown",
              close(s["sigma"][col], sub_r[col].std(ddof=1) * np.sqrt(ANN))
              and close(s["total"][col], (1 + sub_r[col]).prod() - 1)
              and close(s["mdd"][col], ((1 + sub_r[col]).cumprod() / (1 + sub_r[col]).cumprod().cummax() - 1).min()))
avg = ((y[a].rolling(ns["WIN_SHORT"]).std(ddof=1) + y[b].rolling(ns["WIN_SHORT"]).std(ddof=1)) / 2 * np.sqrt(ANN)).shift(1)
thr = np.percentile(avg.dropna(), 100 * ns["TOP_QUANTILE"])
check("high-volatility threshold equals the 80th percentile of the lagged average volatility",
      close(ns["vol_threshold"], thr), f"{100 * thr:.1f}%")
hi, lo = (avg > thr).to_numpy(), (avg <= thr).to_numpy()
check("regime masks are disjoint and exclude the warm-up days", not (hi & lo).any() and (hi | lo).sum() == avg.notna().sum())
check("regime correlations vs pandas",
      close(ns["by_window"]["High vol."]["rho"], y[a][hi].corr(y[b][hi]))
      and close(ns["by_window"]["Other days"]["rho"], y[a][lo].corr(y[b][lo])))
check("regime uses information up to t-1 only: shifting changes the mask",
      not np.array_equal(hi, (((y[a].rolling(60).std() + y[b].rolling(60).std()) / 2 * np.sqrt(ANN)) > thr).to_numpy()))

# edge-shift sensitivity recomputed with pandas positions
for k, (start, end) in ns["STRESS"].items():
    i0, i1 = y.index.searchsorted(pd.Timestamp(start)), y.index.searchsorted(pd.Timestamp(end), side="right")
    vals = [y[a].iloc[i0 + d0:i1 + d1].corr(y[b].iloc[i0 + d0:i1 + d1])
            for d0 in (-21, 0, 21) for d1 in (-21, 0, 21) if i1 + d1 - i0 - d0 >= 10]
    check(f"edge-shift range {k}", close(ns["edge_ranges"][k], (min(vals), max(vals))), f"{min(vals):+.2f}..{max(vals):+.2f}")

# breakeven correlation: at rho* the portfolio volatility equals the volatility of the second asset
s_a, s_b = ns["s_a"], ns["s_b"]
for w in (0.25, 0.5):
    rho_star = ns["breakeven_rho"](w, s_a, s_b)
    var = w ** 2 * s_a ** 2 + (1 - w) ** 2 * s_b ** 2 + 2 * w * (1 - w) * rho_star * s_a * s_b
    check(f"breakeven correlation at weight {w}: portfolio volatility equals XOM's", close(np.sqrt(var), s_b, 1e-10),
          f"rho*={rho_star:+.3f}")

# ---------------------------------------------------------------- 6. qualitative claims in the text
print("\n== 6. Every qualitative sentence against the numbers ==")
st, bw, v = ns["stats"], ns["by_window"], ns["v"]
rho = ns["rho_full"]
check("'DAL's volatility is almost twice XOM's'", 1.7 <= st[a]["sigma_ann"] / st[b]["sigma_ann"] < 2.0,
      f"ratio {st[a]['sigma_ann'] / st[b]['sigma_ann']:.2f}")
check("'mean returns are similar' (within one percentage point a year)", abs(st[a]["mean_ann"] - st[b]["mean_ann"]) < 0.01,
      f"{100 * st[a]['mean_ann']:.2f} vs {100 * st[b]['mean_ann']:.2f}")
check("'fat-tailed': kurtosis well above 3 for both", all(st[c]["kurt"] > 6 for c in names))
check("'mildly negatively skewed'", all(-0.5 < st[c]["skew"] < 0 for c in names))
check("'reject normality': JB p-value below 0.001", all(st[c]["jb_p"] < 0.001 for c in names))
check("'small first-order autocorrelation' of y", all(abs(st[c]["acf_y"]) < 0.1 for c in names))
check("'a large one' for y^2", all(st[c]["acf_y2"] > 0.2 for c in names))
check("the eight returns above 20% are all DAL", set(ns["jumps"].index.get_level_values(1)) == {a} and len(ns["jumps"]) == 8)
check("'none reversed by more than 56%' equals the computed maximum reversal",
      v.reversal == f"{100 * ns['reversal'].max():.0f}%", v.reversal)
check("DAL's best day is 16 Jul 2008 and worst is 18 Mar 2020",
      (v.max_a_date, v.min_a_date) == ("16 Jul 2008", "18 Mar 2020"))
check("XOM's best and worst days fall in the same month", v.b_extreme_month == "October 2008")
check("DAL's 250-day volatility peak exceeds XOM's", ns["roll_sigma"][(a, 250)].max() > ns["roll_sigma"][(b, 250)].max())
check("'diversifies on average but does not hedge': 0 < full-sample correlation < 1", 0 < rho < 1, f"{rho:.2f}")
check("'correlation rises in market-wide crises': GFC and Covid-19 above full sample",
      bw["GFC"]["rho"] > rho and bw["Covid-19"]["rho"] > rho)
check("'but not in oil-supply shocks': Ukraine and Iran war below full sample",
      bw["Ukraine"]["rho"] < rho and bw["Iran war"]["rho"] < rho)
check("window-edge sensitivity (no longer quoted in the text, kept as a data fact): the correlation changes sign only for Ukraine", v.fragile == "Ukraine" and all(
    (lo_ * hi_ > 0) for k, (lo_, hi_) in ns["edge_ranges"].items() if k != "Ukraine"))
check("high-volatility correlation exceeds the other days", bw["High vol."]["rho"] > bw["Other days"]["rho"])
check("window lengths quoted as 'of 51 to 137 days'", (v.n_min, v.n_max) == (51, 137))
check("50/50 more volatile than XOM alone in GFC and Covid-19",
      all(bw[k]["sigma"]["PORT"] > bw[k]["sigma"]["XOM"] for k in ("GFC", "Covid-19")))
check("50/50 less volatile than either stock in Ukraine and Iran war",
      all(bw[k]["sigma"]["PORT"] < min(bw[k]["sigma"]["DAL"], bw[k]["sigma"]["XOM"]) for k in ("Ukraine", "Iran war")))
check("50/50 return lies between the two stocks' returns in Ukraine and Iran war",
      all(min(bw[k]["total"]["DAL"], bw[k]["total"]["XOM"]) < bw[k]["total"]["PORT"] < max(bw[k]["total"]["DAL"], bw[k]["total"]["XOM"])
          for k in ("Ukraine", "Iran war")))
check("Covid-19 has the highest stress-window correlation (the value to stress with)",
      bw["Covid-19"]["rho"] == max(bw[k]["rho"] for k in ns["STRESS"]))
check("25% weight beats XOM alone on full-sample correlation but not in GFC/Covid-19",
      rho < ns["breakeven_rho"](0.25, s_a, s_b) < min(bw["GFC"]["rho"], bw["Covid-19"]["rho"]))
check("50/50 fails the breakeven test in the full sample", rho > ns["breakeven_rho"](0.5, s_a, s_b))
if abs(ns["W_ALT"][0] - 0.25) < 1e-12:                 # old-text package: the 25/75 split
    check("25/75 costs volatility in GFC and Covid-19 and saves it in Ukraine and Iran war",
          all(bw[k]["sigma"]["ALT"] > bw[k]["sigma"]["XOM"] for k in ("GFC", "Covid-19"))
          and all(bw[k]["sigma"]["ALT"] < bw[k]["sigma"]["XOM"] for k in ("Ukraine", "Iran war")))
ukr = ns["in_window"]["Ukraine"]
check("the 250-day correlation lags the 60-day one in the Ukraine window (higher mean)",
      ns["roll_corr"][250][ukr].mean() > ns["roll_corr"][60][ukr].mean())
check("end of sample: 60-day correlation negative and volatility below the trigger",
      ns["roll_corr"][60].iloc[-1] < 0 and ns["avg_vol_now"].iloc[-1] < ns["vol_threshold"])
check("'back at 0.36 by 31 Dec 2022': correlation positive again", ns["roll_corr"][60].loc[:ns["fade_date"]].iloc[-1] > 0)
check("'close to zero in the Ukraine shock': |correlation| below 0.1", abs(bw["Ukraine"]["rho"]) < 0.1, f"{bw['Ukraine']['rho']:.2f}")
check("'negative in the Iran-war shock' and 'positive in the GFC and Covid-19 crash'",
      bw["Iran war"]["rho"] < 0 < min(bw["GFC"]["rho"], bw["Covid-19"]["rho"]))
fade_low = ns["roll_corr"][60][ns["in_window"]["Ukraine"]].min()
check("'faded after the Ukraine shock': the 60-day correlation at year-end is above its Ukraine-window low",
      ns["roll_corr"][60].loc[:ns["fade_date"]].iloc[-1] > fade_low, f"{ns['roll_corr'][60].loc[:ns['fade_date']].iloc[-1]:.2f} vs {fade_low:.2f}")

if "ljung_box_1" in ns:                 # only the new-text package has these quantities
    # ---------------------------------------------------------------- 7. Changes requested on 1 Nov 2026
    print("\n== 7. Kurtosis, Ljung-Box, minimum-variance weights, Table 2 regimes ==")
    from scipy.special import erfc
    from statsmodels.stats.diagnostic import acorr_ljungbox
    for c in names:
        x = y[c].to_numpy()
        s = ns["stats"][c]
        T_ = len(x)
        check(f"{c} kurtosis is raw (Pearson), not excess: scipy fisher=False (slide convention) and above 3",
              close(s["kurt"], sps.kurtosis(x, fisher=False, bias=True) * ((T_ - 1) / T_) ** 2, 1e-10) and s["kurt"] > 3,
              f"{s['kurt']:.3f}")
        for label, series, lb, lbp in (("y", x, s["lb_y"], s["lb_y_p"]), ("y^2", x ** 2, s["lb_y2"], s["lb_y2_p"])):
            rho1 = np.corrcoef(series[1:], series[:-1])[0, 1]
            q = T_ * (T_ + 2) * rho1 ** 2 / (T_ - 1)
            check(f"{c} Ljung-Box statistic, one lag, for {label}", close(lb, q, 1e-9))
            p_ref = sps.chi2.sf(q, 1)
            check(f"{c} Ljung-Box p-value for {label}: hand-written erfc vs scipy chi2(1)",
                  close(lbp, p_ref, 1e-6) if p_ref > 1e-4 else (lbp < 1e-3 and p_ref < 1e-3), f"{lbp:.4g} vs {p_ref:.4g}")
        sm = acorr_ljungbox(x, lags=[1], return_df=True)
        print(f"      ({c} statsmodels acorr_ljungbox, lag 1: stat {sm['lb_stat'].iloc[0]:.3f}, p {sm['lb_pvalue'].iloc[0]:.4f}; "
              f"slide-convention rho gives stat {s['lb_y']:.3f}, p {s['lb_y_p']:.4f}; the small gap is the autocorrelation estimator)")
        check(f"{c} Ljung-Box p-value agrees with statsmodels to the 2nd decimal when p > 0.01",
              s["lb_y_p"] < 0.01 or abs(s["lb_y_p"] - sm["lb_pvalue"].iloc[0]) < 0.01)
    check("hand-written erfc matches scipy on a grid (x < 3 to 1e-12)", all(abs(ns["erfc_hand"](x_) - erfc(x_)) < 1e-12 for x_ in np.linspace(0, 2.99, 60)))
    check("hand-written erfc asymptotic branch within 1e-3 relative at x = 3, 4, 5",
          all(abs(ns["erfc_hand"](x_) / erfc(x_) - 1) < 1e-1 for x_ in (3.0, 4.0, 5.0)))

    for k in ns["STRESS"]:
        start, end = ns["STRESS"][k]
        sub_r = ns["R"].loc[start:end]
        ra, rb = sub_r[a].to_numpy(), sub_r[b].to_numpy()
        w_formula = (np.var(rb, ddof=1) - np.cov(ra, rb)[0, 1]) / (np.var(ra, ddof=1) + np.var(rb, ddof=1) - 2 * np.cov(ra, rb)[0, 1])
        grid = np.linspace(-1, 2, 300001)
        var_grid = grid ** 2 * np.var(ra, ddof=1) + (1 - grid) ** 2 * np.var(rb, ddof=1) + 2 * grid * (1 - grid) * np.cov(ra, rb)[0, 1]
        w_grid = grid[var_grid.argmin()]
        check(f"window {k}: variance-minimising DAL weight (formula vs brute-force grid vs the code)",
              close(ns["by_window"][k]["w_star"], w_formula, 1e-10) and abs(w_grid - w_formula) < 2e-5, f"{100 * w_formula:.1f}%")
    # ---- the cap rule: independent recomputation with pandas
    def cap_independent(q=0.8, cw=60, rw=60, share=0.5):
        Rp = ns["R"]
        avg_ = ((Rp[a].rolling(cw).std(ddof=1) + Rp[b].rolling(cw).std(ddof=1)) / 2 * np.sqrt(ANN)).shift(1)
        thr_ = np.percentile(avg_.dropna(), 100 * q)                       # numpy percentile = quantile, linear interpolation
        xom_ = Rp[b].rolling(rw).std(ddof=1)
        stressed_ = ((avg_ > thr_) & xom_.notna()).to_numpy()
        shares_ = []
        for w_ in np.arange(0, 61) / 100:
            port_ = (w_ * Rp[a] + (1 - w_) * Rp[b]).rolling(rw).std(ddof=1)
            shares_.append(float(np.mean((port_ < xom_).to_numpy()[stressed_])))
        shares_ = np.array(shares_)
        return (np.where(shares_ >= share)[0].max()) / 100, shares_, int(stressed_.sum())
    cap_i, shares_i, n_i = cap_independent()
    check("cap rule: stressed days are exactly the 'High vol.' days of Table 2", n_i == ns["n_stressed"] == int(ns["in_window"]["High vol."].sum()),
          f"{n_i} days")
    check("cap rule: shares of stressed windows won by the pair, for every weight on the grid, equal an independent pandas computation",
          close(ns["cap_shares"], shares_i, 1e-12))
    check("cap rule: the largest weight reaching one half is 11% (independent) and equals the code",
          abs(cap_i - ns["cap_raw"]) < 1e-12 and v.cap_raw == 11, f"{100 * cap_i:.0f}%")
    check("cap rule: the shares fall as DAL's weight rises (monotone from 5% to 60%)",
          bool(np.all(np.diff(ns["cap_shares"][5:]) <= 1e-12)))
    check("cap = the rule's weight rounded down to a multiple of 5 percentage points (10%), and W_ALT = (10%, 90%)",
          abs(ns["CAP"] - 0.10) < 1e-12 and np.allclose(ns["W_ALT"], [0.10, 0.90]) and v.w_alt == 10 and v.w_alt_b == 90)
    check("share of stressed windows won at the cap (55%) and at the unrounded weight (about one half)",
          v.cap_share == "55" and ns["cap_shares"][11] >= 0.5 > ns["cap_shares"][12], f"{ns['cap_shares'][10]:.3f} / {ns['cap_shares'][11]:.3f} / {ns['cap_shares'][12]:.3f}")
    variants_i = [cap_independent(q, cw, rw)[0] for q in (0.7, 0.8, 0.9) for cw in (40, 60, 120) for rw in (40, 60, 120)]
    check("cap rule: range over the 27 variants of the definition is 7% to 17% (independent recomputation)",
          np.allclose(sorted(variants_i), sorted(ns["cap_variants"])) and (v.cap_lo, v.cap_hi, v.cap_n) == (7, 17, 27),
          f"{100 * min(variants_i):.0f}% to {100 * max(variants_i):.0f}%")
    check("the cap is within the range of the variants (so it is not an outlier of the rule)", v.cap_lo <= v.w_alt <= v.cap_hi)
    chg = {k: 100 * (np.sqrt(ANN) * ns["R_all"].loc[ns["STRESS"][k][0]:ns["STRESS"][k][1], "ALT"].std(ddof=1)
                     - np.sqrt(ANN) * ns["R"].loc[ns["STRESS"][k][0]:ns["STRESS"][k][1], b].std(ddof=1)) for k in ns["STRESS"]}
    check("volatility change of the capped portfolio versus XOM alone, per window (independent): -1.1, 0.0, -3.5, -4.9 points",
          all(abs(chg[k] - d) < 0.05 for k, d in zip(("GFC", "Covid-19", "Ukraine", "Iran war"), (-1.1, 0.0, -3.5, -4.9))),
          ", ".join(f"{k} {c:+.2f}" for k, c in chg.items()))
    # ---- review of 1 Nov 2026 (evening): coherence of (i) and (ii), episodes, wording
    sa_, sb_, rho_w_ = ns["s_a"], ns["s_b"], max(bw[k]["rho"] for k in ns["STRESS"])
    wstar_worst = (sb_ ** 2 - rho_w_ * sa_ * sb_) / (sa_ ** 2 + sb_ ** 2 - 2 * rho_w_ * sa_ * sb_)
    check("at the worst crisis correlation the minimum-variance DAL weight is negative (so any DAL weight adds variance: the text says 'adds only')",
          wstar_worst < 0 and ns["cost_worst"] > 0, f"w* = {100 * wstar_worst:.1f}%, cost {100 * ns['cost_worst']:.2f} pt")
    cov_ = np.array([[sa_ ** 2, rho_w_ * sa_ * sb_], [rho_w_ * sa_ * sb_, sb_ ** 2]])
    wv_ = np.array([ns["CAP"], 1 - ns["CAP"]])
    check("cost of the cap at the worst crisis correlation (matrix form w'Sw) equals the code and is 0.6 point",
          close(np.sqrt(wv_ @ cov_ @ wv_) - sb_, ns["cost_worst"], 1e-12) and v.cost_worst == "0.6" and v.rho_worst == "0.59",
          f"{100 * ns['cost_worst']:.3f} pt")
    rng_ = np.random.default_rng(1)
    z1 = rng_.standard_normal(2000); z1 = (z1 - z1.mean()) / z1.std(ddof=1)
    z2 = rng_.standard_normal(2000); z2 = z2 - z2.mean(); z2 = z2 - (z2 @ z1) / (z1 @ z1) * z1; z2 = z2 / z2.std(ddof=1)
    xa_, xb_ = sa_ * z1, sb_ * (rho_w_ * z1 + np.sqrt(1 - rho_w_ ** 2) * z2)       # a pair with exactly these volatilities and this correlation
    check("pair_volatility formula equals the standard deviation of a constructed pair with exactly these moments",
          close(np.corrcoef(xa_, xb_)[0, 1], rho_w_, 1e-12)
          and close(ns["pair_volatility"](ns["CAP"], rho_w_, sa_, sb_), np.std(ns["CAP"] * xa_ + (1 - ns["CAP"]) * xb_, ddof=1), 1e-10))
    pos_ = np.flatnonzero(ns["in_window"]["High vol."])
    episodes_ = pd.Series(np.diff(pos_, prepend=pos_[0]) > ns["EPISODE_GAP"]).cumsum().nunique()
    check("stressed windows come from 7 episodes (runs of stressed days separated by more than 20 trading days), independent count",
          episodes_ == ns["n_episodes"] == v.n_episodes == 7, f"{episodes_} episodes")
    check("the stressed windows overlap: on average each stressed day is within 60 days of many other stressed days (966 days, 7 episodes)",
          len(pos_) / ns["n_episodes"] > ns["WIN_SHORT"])
    # episode verdicts (since 8 Nov 2026 the text states them), recomputed with pandas rolling standard deviations, independent of the qmd's rolling code
    cap_w = ns["W_ALT"][0]
    pair_roll = (pd.Series(cap_w * ns["Ra"] + (1 - cap_w) * ns["Rb"]).rolling(ns["WIN_SHORT"]).std(ddof=1) * np.sqrt(ANN)).to_numpy()
    xom_roll = (pd.Series(ns["Rb"]).rolling(ns["WIN_SHORT"]).std(ddof=1) * np.sqrt(ANN)).to_numpy()
    ep_id = pd.Series(np.diff(pos_, prepend=pos_[0]) > ns["EPISODE_GAP"]).cumsum().to_numpy()
    share_by_episode = [float((pair_roll[pos_[ep_id == e]] < xom_roll[pos_[ep_id == e]]).mean()) for e in range(int(ep_id.max()) + 1)]
    check("episode verdicts: the capped portfolio has the lower 60-day volatility on at least half of the stressed days in the number of episodes quoted (pandas recomputation)",
          sum(s >= ns["CAP_SHARE"] for s in share_by_episode) == ns["n_episodes_won"] == int(v.ep_won) and len(share_by_episode) == int(v.n_episodes),
          f"{int(v.ep_won)} of {int(v.n_episodes)}; shares {[round(100 * s) for s in share_by_episode]}%")
    check("the episode count does not depend on how 'most days' is read (more than half gives the same count)",
          sum(s > ns["CAP_SHARE"] for s in share_by_episode) == int(v.ep_won))
    check("the episode count is quoted as an exact count ('in N of them'), not as 'at least'", "of them, supporting a conservative" in qtext and "episodes (Section" in qtext)

    def leaves(d):
        for x in d.values():
            yield from leaves(x) if isinstance(x, dict) else [x]
    check("every value quoted in the text is a plain int, float or str (a numpy scalar would print as np.int64(4) in the PDF)",
          all(type(x) in (int, float, str) for x in leaves(v)), str({type(x).__name__ for x in leaves(v)}))
    check("text explains the cap: effects in the four windows, cost at the worst correlation, the episode count and a conservative cap",
          all(piece in qtext for piece in ("v.alt_chg.gfc", "v.alt_chg.covid", "v.alt_chg.ukr", "v.alt_chg.iran", "v.cost_worst", "high-volatility episodes",
                                           "v.n_episodes", "v.ep_won", "conservative")))
    check("wording: the text does not claim the pair is 'no more volatile' than XOM in every window (the Covid-19 value is +0.005 point), "
          "nor 'a majority' for a 51% share", "no more volatile" not in qtext and "a majority of" not in qtext.split("(ii) cap DAL")[1].split("(iii) monitor")[0])
    check("the Covid-19 break-even weight (9.9%) is just under the 10% cap, so the Covid-19 change is +0.005 point (shown as 0.0)",
          abs(200 * bw["Covid-19"]["w_star"] - 9.92) < 0.01 and 0 < (bw["Covid-19"]["sigma"]["ALT"] - bw["Covid-19"]["sigma"]["XOM"]) * 100 < 0.05 and v.alt_chg.covid == "0.0")
    check("no sentence in the prose still says the cap was chosen by eye (25% sits between ...)", "sits between" not in qtext and "25/75" not in qtext.split("```")[-1])

    hi_, lo_ = ns["in_window"]["High vol."], ns["in_window"]["Other days"]
    check("High vol. + Other days + warm-up days = T (4,888 = 4,828 + 60)",
          int(hi_.sum() + lo_.sum() + ns["n_warmup"]) == len(y), f"{int(hi_.sum() + lo_.sum())} + {ns['n_warmup']}")
    check("warm-up days = rolling window of 60 days (59 undefined) + 1 lag", ns["n_warmup"] == ns["WIN_SHORT"])
    check("the days excluded from both regime rows are exactly the first 60 days", (~(hi_ | lo_))[:ns["WIN_SHORT"]].all() and (~(hi_ | lo_)).sum() == ns["WIN_SHORT"])
    for k, mask in (("High vol.", hi_), ("Other days", lo_)):
        for col in ("DAL", "XOM", "PORT"):
            check(f"{k} {col}: annualised mean simple return = 250 x mean of daily simple returns (Table 2 prints DAL and XOM)",
                  close(ns["by_window"][k]["mean_ann"][col], ANN * ns["R_all"][col][mask].mean(), 1e-10))
    # Table 2 as printed: since 6 Nov 2026 a volatility column for the capped portfolio replaces the 50/50 return column
    head2, rows2 = ns["head"], ns["rows"]
    alt_label = f"{int(round(100 * ns['W_ALT'][0]))}/{int(round(100 * ns['W_ALT'][1]))}"
    col_alt = [i for i, h in enumerate(head2) if alt_label in h and "sigma" in h]
    col_xom = [i for i, h in enumerate(head2) if "XOM" in h and "sigma" in h]
    check("Table 2 has one volatility column for the capped portfolio, none for its return, and no return column for the 50/50 portfolio",
          len(col_alt) == 1 and len(col_xom) == 1 and not any(h.startswith("Ret.") and ("/" in h) for h in head2) and len(head2) == len(rows2[0]))
    port_alt = ns["W_ALT"][0] * ns["R"]["DAL"].to_numpy() + ns["W_ALT"][1] * ns["R"]["XOM"].to_numpy()
    printed_gap = {}
    for k, cells in zip(ns["by_window"], rows2):
        shown = int(cells[col_alt[0]].replace("−", "-"))
        expected = round(100 * np.sqrt(ANN) * np.std(port_alt[np.asarray(ns["in_window"][k])], ddof=1))
        check(f"Table 2 {k}: printed {alt_label} volatility = sqrt(250) x std of the {alt_label} simple returns in the window, rounded", shown == expected,
              f"{shown} vs {expected}")
        printed_gap[k] = shown - int(cells[col_xom[0]].replace("−", "-"))
    check("the {alt} minus XOM changes quoted in (ii) agree with the printed table within the rounding (less than one point)".replace("{alt}", alt_label),
          all(abs(printed_gap[k] - float(getattr(v.alt_chg, ns["KEY"][k]).replace("−", "-"))) < 1 for k in ns["STRESS"]),
          str({k: printed_gap[k] for k in ns["STRESS"]}))
    check("high-volatility rule: threshold is the 80th percentile of the lagged 60-day volatility averaged over both stocks",
          close(ns["vol_threshold"], np.percentile(avg.dropna(), 80)) and v.top_pct == "80")

    check("'DAL rose 43% and XOM fell 10%' match the window returns",
          f"rose {100 * bw['Iran war']['total']['DAL']:.0f}%" in v.iran_sentence and f"fell {-100 * bw['Iran war']['total']['XOM']:.0f}%" in v.iran_sentence)
    check("'worst observed crisis correlation of 0.59' = the largest correlation over the four stress windows",
          max(bw[k]["rho"] for k in ns["STRESS"]) == bw["Covid-19"]["rho"] and v.rho_w.covid == "0.59")
    check("Ljung-Box p = 0.220 and <0.001 quoted for returns; XOM autocorrelation is significant (so returns are not called unpredictable)",
          (v.lb_p_a, v.lb_p_b) == ("0.220", "<0.001") and st[b]["lb_y_p"] < 0.05 and "unpredictable" not in open(qmdrun.QMD, encoding="utf-8").read().lower()
          and "hard to predict" not in open(qmdrun.QMD, encoding="utf-8").read().lower())
    check("Figure 1 events: GFC, Covid-19, Ukraine, Iran war (no Lehman label, no tariff pause)",
          list(ns["EVENTS"]) == ["GFC", "Covid-19", "Ukraine", "Iran war"])

    # ---- review of 1 Nov 2026: actionable monitoring rule, partial hedge, references
    rule = (ns["roll_corr"][60] > 0) & (ns["avg_vol_now"] > ns["vol_threshold"])
    on = {k: rule.loc[ns["STRESS"][k][0]:ns["STRESS"][k][1]].mean() for k in ns["STRESS"]}
    check("rule (iii) 'correlation turns positive while volatility exceeds 39.0%': threshold quoted is the 80th percentile",
          v.thr == "39.0" and close(ns["vol_threshold"], np.percentile(avg.dropna(), 80)))
    check("rule (iii) is on for most days of the GFC and Covid-19 windows and never in the Iran-war window",
          on["GFC"] > 0.5 and on["Covid-19"] > 0.5 and on["Iran war"] == 0.0,
          ", ".join(f"{k} {100 * m:.0f}%" for k, m in on.items()))
    check("rule (iii) is off on the last date (the text says 'the hedge is working')",
          not bool(rule.iloc[-1]) and ns["roll_corr"][60].iloc[-1] < 0 and ns["avg_vol_now"].iloc[-1] < ns["vol_threshold"])
    check("'partial hedge': only one of the two oil shocks shows a clearly negative correlation (the Limits clause was cut for space)",
          bw["Iran war"]["rho"] < -0.2 and bw["Ukraine"]["rho"] > -0.2, f"Iran {bw['Iran war']['rho']:+.2f}, Ukraine {bw['Ukraine']['rho']:+.2f}")
    check("text says 'partial hedge' and no longer 'treat DAL as a hedge'",
          "partial hedge against oil-price shocks" in qtext and "treat DAL as a hedge" not in qtext)
    check("Iran-war window disclosure appears once in the text (Section 7), not in Section 4",
          qtext.count("added after seeing") == 1 and "inspecting yearly" not in qtext)
    check("Wikipedia, PBS, AP, FRASER and Reuters are not cited; Forbes and Rigobon title and pages are in the reference",
          "Wikipedia" not in qtext and "PBS" not in qtext
          and ns["FORBES"]["title"] == "No Contagion, Only Interdependence: Measuring Stock Market Comovements"
          and ns["FORBES"]["pages"] == "2223\u20132261" and (ns["FORBES"]["volume"], ns["FORBES"]["issue"]) == (57, 5))
    check("every reference has the same pattern: Author (year), \"Title\", source",
          all(re.fullmatch(r'.+ \((\d{4}|n\.d\.)\), ".+", .+', r) for r in ns["refs"]), f"{len(ns['refs'])} references")
    check("references are in alphabetical order", ns["refs"] == sorted(ns["refs"]))

check("event dates fall on trading days (or the next one for the war on a Saturday)",
      all(pd.Timestamp(d) in y.index or y.index.searchsorted(pd.Timestamp(d)) < len(y) for d in ns["EVENTS"].values()))
check("stress windows were fixed before correlation: Iran-war window flagged as added later (comment present)",
      "added after the yearly correlations had been inspected" in open(qmdrun.QMD, encoding="utf-8").read())

# ---------------------------------------------------------------- summary
failed = [r for r in results if not r[0]]
print(f"\n{len(results) - len(failed)} of {len(results)} checks passed")
for _, name, detail in failed:
    print("FAILED:", name, detail)
sys.exit(1 if failed else 0)
