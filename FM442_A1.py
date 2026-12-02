# FM442, Assignment 1
#
# Python code of the note. The qmd file of the same name holds this code, chunk by chunk, together with the text,
# and produces the PDF; here the tables are printed instead of typeset.
# Run it from the folder that contains data.csv:  python FM442_A1.py
# It reads data.csv (and downloads from EODHD only if data.csv is missing, in which case the access key must be put
# in TOKEN), prints the data checks and the tables, shows the two figures and finally prints every number that the
# text of the note quotes.
# Libraries: the four of Seminar 1 (numpy, pandas, matplotlib, eodhd).

# The four libraries of Seminar 1, and nothing else
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from eodhd import APIClient

# ---- Settings -----------------------------------------------------------------
ASSETS = {"DAL": "DAL.US", "XOM": "XOM.US"}   # name -> EODHD symbol
OIL_SYMBOL = "BNO.US"                          # oil ETF, context for one sentence only (not a stock in the analysis)
CONTEXT = {"OIL": OIL_SYMBOL}
OIL_SPIKE = 0.10                               # how far an oil move must reverse to be called a reversal
END_DATE = "2026-09-30"                        # fixed so that results are reproducible
CSV_FILE = "data.csv"
TOKEN = "YOUR_TOKEN"                           # EODHD access key, needed only to rebuild data.csv; put YOUR_TOKEN back before sharing
ANN = 250                                      # trading days per year (lecture slides)
WIN_LONG, WIN_SHORT = 250, 60                  # trailing windows for volatility and correlation
MAX_GAP_DAYS = 5                               # data check: longest tolerated calendar gap
JUMP = 0.20                                    # data check: |daily log return| to inspect
TOP_QUANTILE = 0.8                             # "high volatility" = top quintile
NORMAL_KURTOSIS = 3                            # kurtosis of the normal distribution
SHIFT_DAYS = 21                                # sensitivity: move window edges by a trading month
W_MAIN = np.array([0.5, 0.5])                  # fixed portfolio weights on (DAL, XOM)
CAP_SHARE = 0.5                                # cap rule: the pair must beat XOM alone in at least this share of stressed windows
CAP_STEP = 0.05                                # the cap is the rule's weight rounded down to a multiple of 5 percentage points
CAP_VARIANTS = {"q": (0.7, 0.8, 0.9), "cw": (40, 60, 120), "rw": (40, 60, 120)}   # robustness: other definitions of the rule
EPISODE_GAP = 20                               # trading days without stress that separate two stress episodes

# ---- Facts and event dates taken from outside the data (sources in the final paragraph) ----
FUEL_SHARE, FUEL_YEAR = 17, 2025               # Delta Form 10-K: fuel as % of operating expense
DELTA_EXIT = "2007-04-30"                      # Delta emerges from Chapter 11
EVENTS = {
    "GFC": "2008-09-15",                       # Lehman Brothers files for Chapter 11
    "Covid-19": "2020-02-19",                  # S&P 500 closes at its pre-crash record
    "Ukraine": "2022-02-24",                   # Russia invades Ukraine; Brent above $100
    "Iran war": "2026-02-28",                  # US and Israeli strikes on Iran begin
}
FILING_YEAR = 2026                             # year in which the two Form 10-K filings (fiscal year FUEL_YEAR) were made
FORBES = {"authors": "Forbes, K. J. and Rigobon, R.", "cite": "Forbes and Rigobon", "year": 2002,
          "title": "No Contagion, Only Interdependence: Measuring Stock Market Comovements",
          "journal": "Journal of Finance", "volume": 57, "issue": 5, "pages": "2223\u20132261"}
def day_month(d):                       # 24 Feb
    d = pd.Timestamp(d)
    return f"{d.day} {d:%b}"

# (author, year, title, where); every year and date comes from the page quoted in the text
REFERENCES = [
    ("Congressional Research Service", 2026, "U.S. Conflict with Iran", f"report R48887, updated {day_month('2026-09-18')}"),
    ("Delta Air Lines", FILING_YEAR, f"Form 10-K for fiscal year {FUEL_YEAR}", "US Securities and Exchange Commission (SEC)"),
    ("Exxon Mobil", FILING_YEAR, f"Form 10-K for fiscal year {FUEL_YEAR}", "SEC"),
]
# Stress windows, fixed from the events above before any correlation was computed. The
# Iran-war window was added after the yearly correlations had been inspected; all four are reported.
STRESS = {
    "GFC": (EVENTS["GFC"], "2009-03-31"),
    "Covid-19": (EVENTS["Covid-19"], "2020-04-30"),
    "Ukraine": (EVENTS["Ukraine"], "2022-06-30"),
    "Iran war": (EVENTS["Iran war"], "2026-06-30"),
}

# ---- Data: load data.csv, or download from EODHD if it is missing -------------
def download_prices():
    """Adjusted closes of all assets on the union of their dates (one column each)."""
    if TOKEN == "YOUR_TOKEN":
        raise RuntimeError("data.csv is missing: put your EODHD token in TOKEN to download it.")
    api = APIClient(TOKEN)
    columns = {}
    for name, symbol in {**ASSETS, **CONTEXT}.items():
        raw = api.get_eod_historical_stock_market_data(symbol=symbol, period="d", to_date=END_DATE, order="a")
        if not raw:
            if name in CONTEXT:                       # the oil series is optional context
                continue
            raise RuntimeError(f"EODHD returned no data for {symbol}; check token, symbol and network.")
        frame = pd.DataFrame(raw)
        frame["date"] = pd.to_datetime(frame["date"])
        columns[name] = frame.set_index("date")["adjusted_close"]
    return pd.concat(columns, axis=1).sort_index()

try:
    merged = pd.read_csv(CSV_FILE, parse_dates=["date"], index_col="date")
except FileNotFoundError:
    merged = download_prices()
    merged.to_csv(CSV_FILE, index_label="date")

prices = merged[list(ASSETS)].dropna()                     # inner join of the two stocks: common trading dates
names = list(prices.columns)
asset_a, asset_b = names
n_dropped = {a: int(merged[a].notna().sum() - len(prices)) for a in names}
first_date, last_date = prices.index[0], prices.index[-1]

# ---- Returns (lecture notation): y_t = log P_t - log P_{t-1}, R_t = exp(y_t) - 1 ----
y_all = np.log(prices).diff()          # the first return is undefined (NaN)
y = y_all.iloc[1:]                     # drop it
R = np.exp(y) - 1                      # simple returns
T = len(y)
ya, yb = y[asset_a].to_numpy(), y[asset_b].to_numpy()

# ---- Data checks (printed when the notebook is run; summarised in the text) ----
gap_days = prices.index.to_series().diff().dt.days
gaps = gap_days[gap_days > MAX_GAP_DAYS]
jumps = y.stack()[lambda s: s.abs() > JUMP]
next_day = pd.Series([y[a].shift(-1).loc[d] for d, a in jumps.index], index=jumps.index)
reversal = (-next_day / jumps).clip(lower=0)       # share of each jump undone on the next day
data_checks = {
    "shape": prices.shape,
    "dates sorted and unique": bool(prices.index.is_monotonic_increasing and prices.index.is_unique),
    "missing values": int(prices.isna().sum().sum()),
    "all prices positive": bool((prices > 0).all().all()),
    f"gaps > {MAX_GAP_DAYS} calendar days": len(gaps),
    f"|y| > {JUMP:.0%} (asset-days)": len(jumps),
    "largest next-day reversal of those": float(reversal.max()),
}
for key, value in data_checks.items():
    print(f"{key}: {value}")
print("dates dropped by the inner join:", n_dropped)
print("first/last date:", first_date.date(), last_date.date(), "| T =", T)
print(pd.DataFrame({"y": jumps, "next-day y": next_day}).round(4).to_string())

# ---- Sample estimators, as on the lecture slides (numpy only, no libraries) ----
def mean_hat(x):
    return np.sum(x) / len(x)

def sigma_hat(x):                       # divides by T - 1
    return np.sqrt(np.sum((x - mean_hat(x)) ** 2) / (len(x) - 1))

def skewness(x):                        # divides by T, uses sigma_hat
    return np.sum(((x - mean_hat(x)) / sigma_hat(x)) ** 3) / len(x)

def kurtosis(x):                        # raw kurtosis, normal = 3
    return np.sum(((x - mean_hat(x)) / sigma_hat(x)) ** 4) / len(x)

def jarque_bera(x):
    jb = len(x) / 6 * skewness(x) ** 2 + len(x) / 24 * (kurtosis(x) - NORMAL_KURTOSIS) ** 2
    return jb, np.exp(-jb / 2)          # chi-squared(2) p-value has this closed form

def cov_hat(x, z):
    return np.sum((x - mean_hat(x)) * (z - mean_hat(z))) / (len(x) - 1)

def corr_hat(x, z):
    return cov_hat(x, z) / (sigma_hat(x) * sigma_hat(z))

def autocorr_hat(x, lag=1):             # Corr(x_t, x_{t-lag}) on overlapping pairs
    return corr_hat(x[lag:], x[:-lag])

def erfc_hand(x):
    """Complementary error function: Taylor series below 3, leading asymptotic terms above
    (there the p-value is far below the 0.001 floor used in the text)."""
    if x < 3:
        n = np.arange(60.0)                      # floats: 59! overflows integer arithmetic
        terms = (-1.0) ** n * x ** (2 * n + 1) / (np.cumprod(np.maximum(n, 1.0)) * (2 * n + 1))
        return 1 - 2 / np.sqrt(np.pi) * np.sum(terms)
    return np.exp(-x * x) / (x * np.sqrt(np.pi)) * (1 - 1 / (2 * x * x) + 3 / (4 * x ** 4))

def ljung_box_1(x):
    """Ljung-Box statistic for one lag, T(T+2) rho_1^2 / (T-1); chi-squared(1) under no autocorrelation."""
    n = len(x)
    q = n * (n + 2) * autocorr_hat(x) ** 2 / (n - 1)
    return q, erfc_hand(np.sqrt(q / 2))          # chi-squared(1) survival function

def min_variance_weight(r_a, r_b):
    """Weight on asset a that minimises the variance of w r_a + (1 - w) r_b."""
    var_a, var_b, cov = sigma_hat(r_a) ** 2, sigma_hat(r_b) ** 2, cov_hat(r_a, r_b)
    return (var_b - cov) / (var_a + var_b - 2 * cov)

def describe(x, dates):
    jb, jb_p = jarque_bera(x)
    return {
        "T": len(x), "mean_ann": ANN * mean_hat(x),
        "sigma_d": sigma_hat(x), "sigma_ann": np.sqrt(ANN) * sigma_hat(x),
        "skew": skewness(x), "kurt": kurtosis(x),
        "min": x.min(), "min_date": dates[x.argmin()],
        "max": x.max(), "max_date": dates[x.argmax()],
        "jb": jb, "jb_p": jb_p,
        "acf_y": autocorr_hat(x), "acf_y2": autocorr_hat(x ** 2),
        "lb_y": ljung_box_1(x)[0], "lb_y_p": ljung_box_1(x)[1],
        "lb_y2": ljung_box_1(x ** 2)[0], "lb_y2_p": ljung_box_1(x ** 2)[1],
    }

stats = {a: describe(y[a].to_numpy(), y.index) for a in names}
rho_full = corr_hat(ya, yb)

# ---- Rolling statistics (trailing windows, T - 1 in the denominator) ----------
def rolling_sigma(x, win):
    """Annualised trailing volatility; the value at t uses returns t-win+1, ..., t."""
    w = np.lib.stride_tricks.sliding_window_view(x, win)
    m = w.sum(axis=1) / win
    return np.sqrt(ANN) * np.sqrt(((w - m[:, None]) ** 2).sum(axis=1) / (win - 1))

def rolling_corr(x, z, win):
    wx = np.lib.stride_tricks.sliding_window_view(x, win)
    wz = np.lib.stride_tricks.sliding_window_view(z, win)
    dx = wx - (wx.sum(axis=1) / win)[:, None]
    dz = wz - (wz.sum(axis=1) / win)[:, None]
    return (dx * dz).sum(axis=1) / np.sqrt((dx ** 2).sum(axis=1) * (dz ** 2).sum(axis=1))

def on_dates(values, win):
    """Place rolling values on their dates; the first win - 1 days are undefined."""
    return pd.Series(np.concatenate([np.full(win - 1, np.nan), values]), index=y.index)

roll_sigma = {(a, win): on_dates(rolling_sigma(y[a].to_numpy(), win), win)
              for a in names for win in (WIN_LONG, WIN_SHORT)}
roll_corr = {win: on_dates(rolling_corr(ya, yb, win), win) for win in (WIN_LONG, WIN_SHORT)}

# ---- Stress windows, data-driven regime and portfolio (simple returns only) ----
in_window = {k: (y.index >= s) & (y.index <= e) for k, (s, e) in STRESS.items()}

# Data-driven complement: the day after the average of the two stocks' own short-window
# volatilities was in its top quintile. It uses neither the correlation nor the return of
# the day itself (lagged one day), so it cannot be tuned to the correlation result.
avg_vol_now = (roll_sigma[(asset_a, WIN_SHORT)] + roll_sigma[(asset_b, WIN_SHORT)]) / 2
avg_vol = avg_vol_now.shift(1)
vol_threshold = np.quantile(avg_vol.dropna(), TOP_QUANTILE)
in_window["High vol."] = (avg_vol > vol_threshold).to_numpy()
in_window["Other days"] = (avg_vol <= vol_threshold).to_numpy()

# ---- Cap on the DAL weight: the largest weight at which the pair has a lower volatility than XOM alone in at least ----
# ---- CAP_SHARE of all rw-day windows that end on a high-volatility day (same definition of "high volatility") -------
Ra, Rb = R[asset_a].to_numpy(), R[asset_b].to_numpy()
CAP_GRID = np.arange(0, 61) / 100                              # candidate DAL weights, 1 percentage point apart

def cap_rule(q=TOP_QUANTILE, cw=WIN_SHORT, rw=WIN_SHORT):
    """Share of stressed windows in which the pair beats XOM alone, for every weight on the grid, and the largest
    weight at which that share is still at least CAP_SHARE. Stressed day: volatility of the previous day, averaged over
    both stocks and measured over cw days, above its q-quantile; the comparison uses the rw-day volatility."""
    avg = ((on_dates(rolling_sigma(Ra, cw), cw) + on_dates(rolling_sigma(Rb, cw), cw)) / 2).shift(1)
    xom = on_dates(rolling_sigma(Rb, rw), rw).to_numpy()
    stressed = (avg > np.quantile(avg.dropna(), q)).to_numpy() & ~np.isnan(xom)
    shares = np.array([np.mean(on_dates(rolling_sigma(w * Ra + (1 - w) * Rb, rw), rw).to_numpy()[stressed] < xom[stressed])
                       for w in CAP_GRID])
    return CAP_GRID[np.where(shares >= CAP_SHARE)[0].max()], shares, int(stressed.sum())

cap_raw, cap_shares, n_stressed = cap_rule()
cap_variants = [cap_rule(q, cw, rw)[0] for q in CAP_VARIANTS["q"] for cw in CAP_VARIANTS["cw"] for rw in CAP_VARIANTS["rw"]]
stress_days = np.flatnonzero(in_window["High vol."])
n_episodes = 1 + int(np.sum(np.diff(stress_days) > EPISODE_GAP))   # the stressed 60-day windows overlap; they come from this many episodes
CAP = np.floor(round(cap_raw / CAP_STEP, 6)) * CAP_STEP        # rounded down: the estimate is imprecise
W_ALT = np.array([CAP, 1 - CAP])                               # weights on (DAL, XOM) of the capped portfolio

# Episode view of the same comparison (the stressed windows overlap, so the episodes are the independent units): the capped
# portfolio wins an episode if its 60-day volatility is below XOM's on at least CAP_SHARE of the episode's stressed days.
episode_of = np.concatenate([[0], np.cumsum(np.diff(stress_days) > EPISODE_GAP)])      # episode number of each stressed day
capped_vol = on_dates(rolling_sigma(W_ALT[0] * Ra + W_ALT[1] * Rb, WIN_SHORT), WIN_SHORT).to_numpy()
xom_vol = on_dates(rolling_sigma(Rb, WIN_SHORT), WIN_SHORT).to_numpy()
episode_won = [np.mean(capped_vol[stress_days[episode_of == e]] < xom_vol[stress_days[episode_of == e]]) >= CAP_SHARE
               for e in range(n_episodes)]
n_episodes_won = int(sum(episode_won))                       # a plain int, so that the text prints 4 and not np.int64(4)

def portfolio_return(weights):
    """R_{t,pi} = w'R_t: simple returns aggregate linearly, log returns do not."""
    return pd.Series(R.to_numpy() @ weights, index=R.index)

def max_drawdown(simple_returns):
    wealth = np.cumprod(1 + simple_returns)
    return np.min(wealth / np.maximum.accumulate(wealth) - 1)

R_all = R.assign(PORT=portfolio_return(W_MAIN), ALT=portfolio_return(W_ALT))

def summarise(mask):
    sub = R_all[mask]
    return {
        "n": int(mask.sum()),
        "rho": corr_hat(ya[mask], yb[mask]),
        "sigma": {c: np.sqrt(ANN) * sigma_hat(sub[c].to_numpy()) for c in sub.columns},
        "worst": {c: sub[c].min() for c in sub.columns},
        "total": {c: np.prod(1 + sub[c].to_numpy()) - 1 for c in sub.columns},
        "mean_ann": {c: ANN * mean_hat(sub[c].to_numpy()) for c in sub.columns},
        "w_star": min_variance_weight(sub[asset_a].to_numpy(), sub[asset_b].to_numpy()),
        "mdd": {c: max_drawdown(sub[c].to_numpy()) for c in sub.columns},
    }

full = summarise(np.ones(len(y), dtype=bool))
by_window = {k: summarise(m) for k, m in in_window.items()}
REGIMES = ("High vol.", "Other days")                       # non-contiguous sets of days
n_warmup = len(y) - sum(by_window[k]["n"] for k in REGIMES)  # days without a lagged 60-day volatility

# ---- Oil context for one sentence: return of an oil ETF over the Iran-war window ----
oil_stats = None
if "OIL" in merged.columns and merged["OIL"].notna().any():
    r_oil = merged["OIL"].reindex(prices.index).pct_change().iloc[1:][in_window["Iran war"]]
    if r_oil.notna().all():
        cum_oil = (1 + r_oil).cumprod() - 1
        oil_stats = {"end": cum_oil.iloc[-1], "peak": cum_oil.max(), "peak_date": cum_oil.idxmax()}

# ---- Sensitivity of the window correlations to the window edges ---------------
MIN_OBS = 10
def edge_range(start, end):
    i0 = y.index.searchsorted(pd.Timestamp(start))
    i1 = y.index.searchsorted(pd.Timestamp(end), side="right")
    shifts = (-SHIFT_DAYS, 0, SHIFT_DAYS)
    values = [corr_hat(ya[i0 + d0:i1 + d1], yb[i0 + d0:i1 + d1])
              for d0 in shifts for d1 in shifts if i1 + d1 - i0 - d0 >= MIN_OBS]
    return min(values), max(values)

edge_ranges = {k: edge_range(*STRESS[k]) for k in STRESS}

# ---- Sizing arithmetic: when does weight w in asset a lower volatility below asset b alone? ----
def breakeven_rho(w_a, s_a, s_b):
    """sigma_pi < s_b if and only if rho < this value (fixed weights, simple returns)."""
    return ((2 - w_a) * s_b ** 2 - w_a * s_a ** 2) / (2 * (1 - w_a) * s_a * s_b)

s_a, s_b = full["sigma"][asset_a], full["sigma"][asset_b]

def pair_volatility(w, rho, vol_a, vol_b):
    """Annualised volatility of the w / (1 - w) portfolio for given volatilities and correlation."""
    return np.sqrt(w ** 2 * vol_a ** 2 + (1 - w) ** 2 * vol_b ** 2 + 2 * w * (1 - w) * rho * vol_a * vol_b)

rho_worst = max(by_window[k]["rho"] for k in STRESS)           # highest observed crisis correlation
cost_worst = pair_volatility(CAP, rho_worst, s_a, s_b) - s_b   # extra volatility of the capped pair at that correlation

# ---- Formatting helpers (one style throughout) ----------------------------------
MINUS = "−"
P_FLOOR = 0.001

def num(x, d=2):
    return f"{x:.{d}f}".replace("-", MINUS)

def pct(x, d=2):                        # decimal return -> per cent string
    return num(100 * x, d)

def day(d):                             # 18 Mar 2020
    d = pd.Timestamp(d)
    return f"{d.day} {d:%b %Y}"

def pval(p):
    return f"<{P_FLOOR}" if p < P_FLOOR else num(p, 3)

def join_and(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]

def md_table(header, rows, widths):
    """Pipe table; the dash counts set the relative column widths."""
    align = [":" + "-" * (widths[0] - 1)] + ["-" * (w - 1) + ":" for w in widths[1:]]
    return "\n".join("| " + " | ".join(r) + " |" for r in [header, align] + rows)

def pts(d):                              # change in volatility, in points; a value that rounds to zero is shown as 0.0
    return num(0.0 if round(d, 1) == 0 else d, 1)

def signed(x, d=0):                     # +25 or -2, in per cent
    return ("+" if x >= 0 else "") + pct(x, d)

# One clause about oil, worded according to what the oil series did (empty if no oil series).
oil_name = OIL_SYMBOL.split(".")[0]
if oil_stats is None:
    oil_clause = ""
elif oil_stats["peak"] >= OIL_SPIKE and oil_stats["end"] <= oil_stats["peak"] - OIL_SPIKE:
    oil_clause = (f", consistent with oil prices reversing after an initial spike (the oil ETF {oil_name} peaked at "
                  f"{signed(oil_stats['peak'])}% on {day(oil_stats['peak_date'])} and ended the window at {signed(oil_stats['end'])}%)")
elif oil_stats["end"] < 0:
    oil_clause = f", consistent with falling oil prices (the oil ETF {oil_name} returned {signed(oil_stats['end'])}% over the window)"
else:
    oil_clause = f" although the oil ETF {oil_name} returned {signed(oil_stats['end'])}% over the window"

iran_sentence = (f"In the Iran-war window DAL rose {pct(by_window['Iran war']['total']['DAL'], 0)}% and XOM fell "
                 f"{pct(-by_window['Iran war']['total']['XOM'], 0)}%{oil_clause}: opposite exposures to oil, whatever its direction.")

# ---- Every number quoted in the text, formatted once ----------------------------
class Results(dict):
    """dict with attribute access, so that the text can say v.rho or v.vol_w.gfc.PORT."""
    __getattr__ = dict.__getitem__

def res(d):
    return Results({k: res(x) if isinstance(x, dict) else x for k, x in d.items()})

KEY = {"GFC": "gfc", "Covid-19": "covid", "Ukraine": "ukr", "Iran war": "iran",
       "High vol.": "hi", "Other days": "other"}
EVENT_KEY = {"GFC": "lehman", "Covid-19": "covid", "Ukraine": "ukraine", "Iran war": "iran"}

sa, sb = stats[asset_a], stats[asset_b]
rc60, rc250 = roll_corr[WIN_SHORT], roll_corr[WIN_LONG]
peak = {a: roll_sigma[(a, WIN_LONG)].idxmax() for a in names}
jump_years = jumps.groupby(jumps.index.get_level_values(0).year).size()
fade_date = f"{pd.Timestamp(STRESS['Ukraine'][1]).year}-12-31"
alt_minus_b = {k: 100 * (by_window[k]["sigma"]["ALT"] - by_window[k]["sigma"][asset_b]) for k in STRESS}

v = res(dict(
    # data
    fuel_share=FUEL_SHARE, fuel_year=FUEL_YEAR, delta_exit=day(DELTA_EXIT),
    first=day(first_date), last=day(last_date), T=f"{T:,}",
    drop_a=f"{n_dropped[asset_a]:,}", drop_b=f"{n_dropped[asset_b]:,}",
    max_gap=MAX_GAP_DAYS, jump=f"{JUMP:.0%}", n_jumps=len(jumps),
    jump_years=join_and([f"{n} in {yr}" for yr, n in jump_years.items()]),
    reversal=f"{100 * reversal.max():.0f}%",
    ann=ANN, win_long=WIN_LONG, win_short=WIN_SHORT, normal_kurt=NORMAL_KURTOSIS,
    # returns and Table 1
    vol_a=pct(sa["sigma_ann"], 1), vol_b=pct(sb["sigma_ann"], 1),
    mean_a=pct(sa["mean_ann"], 1), mean_b=pct(sb["mean_ann"], 1),
    kurt_a=num(sa["kurt"], 1), kurt_b=num(sb["kurt"], 1),
    acf_a=num(sa["acf_y"]), acf_b=num(sb["acf_y"]),
    lb_p_a=pval(sa["lb_y_p"]), lb_p_b=pval(sb["lb_y_p"]),
    acf2_a=num(sa["acf_y2"]), acf2_b=num(sb["acf_y2"]),
    min_a=pct(sa["min"], 1), min_a_date=day(sa["min_date"]),
    max_a=pct(sa["max"], 1), max_a_date=day(sa["max_date"]),
    b_extreme_month=f"{sb['min_date']:%B %Y}" if sb["min_date"].month == sb["max_date"].month else "",
    ev={EVENT_KEY[k]: day(d) for k, d in EVENTS.items()},
    # volatility and correlation
    vol_peak_a=f"{100 * roll_sigma[(asset_a, WIN_LONG)].max():.0f}", peak_a=f"{peak[asset_a]:%b %Y}",
    vol_peak_b=f"{100 * roll_sigma[(asset_b, WIN_LONG)].max():.0f}", peak_b=f"{peak[asset_b]:%b %Y}",
    rho=num(rho_full), rc_min=num(rc60.min()), rc_max=num(rc60.max()),
    rho_w={KEY[k]: num(by_window[k]["rho"]) for k in by_window},
    n_min=min(by_window[k]["n"] for k in STRESS), n_max=max(by_window[k]["n"] for k in STRESS),
    edge={KEY[k]: {"lo": num(lo), "hi": num(hi)} for k, (lo, hi) in edge_ranges.items()},
    shift=SHIFT_DAYS, top_pct=f"{100 * TOP_QUANTILE:.0f}", top_share=f"{100 * (1 - TOP_QUANTILE):.0f}", thr=num(100 * vol_threshold, 1),
    rc250_ukr=num(rc250[in_window["Ukraine"]].mean()), rc60_ukr=num(rc60[in_window["Ukraine"]].mean()),
    # portfolio
    vol_w={KEY[k]: {c: pct(s["sigma"][c], 0) for c in s["sigma"]} for k, s in by_window.items()},
    tot_w={KEY[k]: {c: pct(s["total"][c], 0) for c in s["total"]} for k, s in by_window.items()},
    # recommendation
    w_alt=int(round(100 * W_ALT[0])), w_alt_b=int(round(100 * W_ALT[1])), w_main=int(round(100 * W_MAIN[0])),
    rho_star_alt=num(breakeven_rho(W_ALT[0], s_a, s_b)),
    rho_star_main=num(breakeven_rho(W_MAIN[0], s_a, s_b)),
    alt_chg={KEY[k]: pts(d) for k, d in alt_minus_b.items()},
    cap_raw=int(round(100 * cap_raw)), cap_share=f"{100 * cap_shares[int(round(100 * CAP))]:.0f}",
    cap_lo=int(round(100 * min(cap_variants))), cap_hi=int(round(100 * max(cap_variants))), cap_n=len(cap_variants),
    cap_half=f"{100 * CAP_SHARE:.0f}",
    cost_worst=pct(cost_worst, 1), rho_worst=num(rho_worst), n_episodes=n_episodes, ep_won=n_episodes_won,
    var_q_lo=int(round(100 * min(CAP_VARIANTS["q"]))), var_q_hi=int(round(100 * max(CAP_VARIANTS["q"]))),
    var_w_lo=min(CAP_VARIANTS["cw"] + CAP_VARIANTS["rw"]), var_w_hi=max(CAP_VARIANTS["cw"] + CAP_VARIANTS["rw"]),
    alt_cost={KEY[k]: num(d, 1) for k, d in alt_minus_b.items()},
    alt_gain={KEY[k]: num(-d, 1) for k, d in alt_minus_b.items()},
    alt_full=pct(full["sigma"]["ALT"], 1), b_full=pct(full["sigma"][asset_b], 1),
    rc60_end=num(rc60.iloc[-1]), vol_end=num(100 * avg_vol_now.iloc[-1], 1),
    rc60_fade=num(rc60.loc[:fade_date].iloc[-1]), fade=day(fade_date),
    se_lo=num(1 / np.sqrt(max(by_window[k]["n"] for k in STRESS)), 2), se_hi=num(1 / np.sqrt(min(by_window[k]["n"] for k in STRESS)), 2),
    wstar_covid=pct(by_window["Covid-19"]["w_star"], 0), wstar_iran=pct(by_window["Iran war"]["w_star"], 0),
    iran_dal=pct(by_window["Iran war"]["total"]["DAL"], 0), iran_xom_fall=pct(-by_window["Iran war"]["total"]["XOM"], 0),
    n_warm=n_warmup, iran_sentence=iran_sentence,
    cite_forbes=f"{FORBES['cite']}, {FORBES['year']}",
    win_end=join_and([day(e) for _, e in STRESS.values()]),
    fragile=join_and([k for k, (lo, hi) in edge_ranges.items() if lo < 0 < hi]),
    fragile_lo=num(min(lo for lo, hi in edge_ranges.values() if lo < 0 < hi)),
    fragile_hi=num(max(hi for lo, hi in edge_ranges.values() if lo < 0 < hi)),
))

# ---- Figure style: colour-blind-safe palette, sizes legible at print scale -----
COLOURS = {"DAL": "#D55E00", "XOM": "#0072B2"}     # Okabe-Ito vermillion and blue
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "lines.linewidth": 0.9,
})

def format_dates(ax):
    """A tick on 1 January of every second year, labelled with the year."""
    years = range(prices.index[0].year + prices.index[0].year % 2, prices.index[-1].year + 1, 2)
    ax.set_xticks([pd.Timestamp(year=yr, month=1, day=1) for yr in years])
    ax.set_xticklabels([str(yr) for yr in years])

rows = [[a, pct(s["mean_ann"], 1), pct(s["sigma_d"]), pct(s["sigma_ann"], 1), num(s["skew"]),
         num(s["kurt"]), pct(s["min"], 1), pct(s["max"], 1), pval(s["jb_p"]),
         num(s["acf_y"]), num(s["acf_y2"])]
        for a, s in stats.items()]
head = ["", rf"${ANN}\,\hat\mu$", r"$\hat\sigma$", rf"$\sqrt{{{ANN}}}\,\hat\sigma$", "Skew.", "Kurt.",
        "Min", "Max", "JB $p$", r"$\hat\rho_1(y_t)$", r"$\hat\rho_1(y_t^2)$"]
caption = f"Daily log returns $y_t$ (%); ${ANN}\\hat\\mu$ and $\\sqrt{{{ANN}}}\\hat\\sigma$ are annualised."
print(md_table(head, rows, [4, 5, 5, 6, 5, 5, 5, 5, 6, 6, 7]) + f"\n\n: {caption} {{#tbl-stats}}")

# fig-prices: Normalised prices (log scale), log returns and events (dotted lines).
fig, (ax_p, ax_r) = plt.subplots(2, 1, figsize=(6.15, 1.75), sharex=True,
                                 gridspec_kw={"height_ratios": [1.2, 1]})
for a in names:
    ax_p.plot(prices.index, prices[a] / prices[a].iloc[0], color=COLOURS[a], linewidth=1.1, label=a)
ax_p.set_yscale("log")
ax_p.set_ylim(0.2, 22)                            # head-room above the prices for the event labels
ax_p.set_yticks([0.25, 1, 4])
ax_p.set_yticklabels(["0.25", "1", "4"])
ax_p.minorticks_off()
ax_p.set_ylabel("Price")
ax_p.legend(loc="lower right", ncol=2, frameon=False, borderaxespad=0.1, handlelength=1.5, columnspacing=1.2)
LABEL_SIDE = {"GFC": "right", "Covid-19": "right", "Ukraine": "left", "Iran war": "right"}   # which side of its line
LABEL_ROW = {"GFC": 6, "Covid-19": 6, "Ukraine": 6, "Iran war": 15}                           # staggered so that none touch
for label, d in EVENTS.items():
    for ax in (ax_p, ax_r):
        ax.axvline(pd.Timestamp(d), color="0.35", linestyle=":", linewidth=0.7)
    side = LABEL_SIDE[label]
    ax_p.text(pd.Timestamp(d) + pd.Timedelta(days=60 if side == "left" else -60), LABEL_ROW[label], label,
              va="center", ha=side, fontsize=8)
for a in reversed(names):                         # XOM first, DAL on top but semi-transparent, so neither hides the other
    ax_r.plot(y.index, 100 * y[a], color=COLOURS[a], linewidth=0.6, alpha=0.7 if a == asset_a else 1.0, label=a)
ax_r.set_ylabel("$y_t$ (%)")
format_dates(ax_r)
fig.tight_layout()
fig.align_ylabels([ax_p, ax_r])
plt.show()

# fig-rolling: Rolling volatility and correlation; shaded: stress windows, dashed: full sample.
fig, (ax_v, ax_c) = plt.subplots(2, 1, figsize=(6.15, 1.65), sharex=True)
for a in names:
    ax_v.plot(y.index, 100 * roll_sigma[(a, WIN_LONG)], color=COLOURS[a], linewidth=1.3, label=a)
    ax_v.plot(y.index, 100 * roll_sigma[(a, WIN_SHORT)], color=COLOURS[a], linewidth=0.5, alpha=0.7)
ax_v.set_ylabel("Vol. (%)")
ax_c.plot(y.index, roll_corr[WIN_LONG], color="black", linewidth=1.3, label=f"{WIN_LONG} days")
ax_c.plot(y.index, roll_corr[WIN_SHORT], color="0.45", linewidth=0.5, label=f"{WIN_SHORT} days")
ax_c.axhline(rho_full, color="black", linestyle="--", linewidth=0.7)
ax_c.annotate(f"{rho_full:.2f}", xy=(1.0, rho_full), xycoords=("axes fraction", "data"), xytext=(3, 0),
              textcoords="offset points", va="center", ha="left", fontsize=8, annotation_clip=False)
ax_c.axhline(0, color="0.6", linewidth=0.4)
ax_c.set_ylabel("Corr.")
ax_c.set_ylim(-0.9, 0.9)
for ax in (ax_v, ax_c):
    for start, end in STRESS.values():
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color="0.85", alpha=0.7, linewidth=0)
for name, (start, end) in STRESS.items():          # labels beside each window; Ukraine on top so that it does not touch Iran war
    top = name == "Ukraine"
    ax_c.text(pd.Timestamp(end if top else start), 0.62 if top else -0.87, name, fontsize=8,
              va="bottom", ha="left" if top else "right")
format_dates(ax_c)
fig.tight_layout(rect=(0, 0, 0.85, 1))             # the right-hand margin holds the legend and the 0.27 label
handles = ax_v.get_legend_handles_labels()[0] + ax_c.get_legend_handles_labels()[0]
labels = ax_v.get_legend_handles_labels()[1] + ax_c.get_legend_handles_labels()[1]
fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(1.0, 0.99), frameon=False, handlelength=1.4, labelspacing=0.3)
plt.show()

rows = []
for label, s in by_window.items():
    first_regime = label == REGIMES[0]               # thin rule above the first of the two regime rows
    rows.append([("`\\midrule{}`{=latex}" if first_regime else "") + label, f"{s['n']:,}", num(s["rho"]),
                 *[pct(s["sigma"][c], 0) for c in ("DAL", "XOM", "PORT", "ALT")],
                 *[pct(s["mean_ann" if label in REGIMES else "total"][c], 0) for c in ("DAL", "XOM")]])
port = f"{int(round(100 * W_MAIN[0]))}/{int(round(100 * W_MAIN[1]))}"
alt = f"{int(round(100 * W_ALT[0]))}/{int(round(100 * W_ALT[1]))}"
head = ["", "Days", "Corr.", r"$\hat\sigma_{\mathrm{DAL}}$", r"$\hat\sigma_{\mathrm{XOM}}$", f"$\\hat\\sigma_{{{port}}}$", f"$\\hat\\sigma_{{{alt}}}$",
        "Ret. DAL", "Ret. XOM"]
caption = (f"Correlation, volatility $\\hat\\sigma$ (% p.a.) and cumulative simple return (%) by window; High vol. and "
           f"Other days (first {n_warmup} days excluded) show annualised mean return ${ANN}\\hat\\mu$ (%).")
print(md_table(head, rows, [24, 12, 12, 14, 14, 19, 19, 25, 26]) + f"\n\n: {caption} {{#tbl-windows}}")

def reference(author, year, title, where):
    return f'{author} ({year or "n.d."}), "{title}", {where}'

forbes_ref = (f'{FORBES["authors"]} ({FORBES["year"]}), "{FORBES["title"]}", '
              f'*{FORBES["journal"]}* {FORBES["volume"]}({FORBES["issue"]}): {FORBES["pages"]}')
refs = sorted([forbes_ref] + [reference(*r) for r in REFERENCES])
print("`\\notepart[\\partgap]{References}`{=latex} " + "; ".join(refs) + ".")

# ---- Numbers quoted in the text of the note (its inline expressions, in order of appearance) -----
for expression in [
    'v.rho_w.iran',
    'v.rho_w.ukr',
    'v.rho_w.gfc',
    'v.rho_w.covid',
    'v.w_alt',
    'v.rho',
    'v.fuel_share',
    'v.fuel_year',
    'v.first',
    'v.last',
    'v.drop_b',
    'v.T',
    'v.max_gap',
    'v.n_jumps',
    'v.jump',
    'v.reversal',
    'v.vol_a',
    'v.vol_b',
    'v.mean_a',
    'v.mean_b',
    'v.kurt_a',
    'v.kurt_b',
    'v.normal_kurt',
    'v.acf_a',
    'v.acf_b',
    'v.lb_p_a',
    'v.lb_p_b',
    'v.acf2_a',
    'v.acf2_b',
    'v.ev.lehman',
    'v.ev.covid',
    'v.ev.ukraine',
    'v.ev.iran',
    'v.win_long',
    'v.vol_peak_a',
    'v.peak_a',
    'v.vol_peak_b',
    'v.peak_b',
    'v.win_end',
    'v.iran_sentence',
    'v.win_short',
    'v.thr',
    'v.top_pct',
    'v.rho_w.hi',
    'v.rho_w.other',
    'v.cite_forbes',
    'v.w_main',
    'v.w_alt_b',
    'v.alt_chg.gfc',
    'v.alt_chg.covid',
    'v.alt_chg.ukr',
    'v.alt_chg.iran',
    'v.cost_worst',
    'v.rho_worst',
    'v.n_episodes',
    'v.ep_won',
    'v.rc60_end',
    'v.vol_end',
    'v.rc60_fade',
    'v.fade',
    'len(STRESS)',
]:
    print(f"{expression:<26} {eval(expression)}")
