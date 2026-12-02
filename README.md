# Delta and Exxon: a natural hedge in crises?

Is an airline stock a natural hedge for an oil major? Delta Air Lines (DAL) burns fuel and Exxon Mobil (XOM) sells it, so the two stocks should move in opposite directions when oil prices jump. This two-page note tests that idea on daily data from April 2007 to September 2026 and turns the result into a position limit.

📄 **Read the note: [`FM442_A1.pdf`](FM442_A1.pdf)**: code and text in [`FM442_A1.qmd`](FM442_A1.qmd), plain Python in [`FM442_A1.py`](FM442_A1.py).

## Findings

| | |
|---|---|
| Sample | 4,888 daily log returns, 26 Apr 2007 to 30 Sep 2026 (EODHD adjusted closes) |
| Volatility | DAL 50.6% a year against XOM 27.0%, similar mean returns; both fat-tailed with clustered volatility |
| Full-sample correlation | 0.27: the pair diversifies but is not a hedge |
| Correlation in stress windows | GFC 0.38, Covid-19 0.59, Ukraine 0.04, Iran war −0.54 |

The hedge works only in **oil-supply shocks** (Iran war, partly Ukraine). In **market-wide crises** (GFC, Covid-19) demand falls for both stocks and the correlation rises. The note recommends:

1. treating DAL as a partial hedge against oil shocks, not against crashes, and measuring crisis risk with the **highest observed crisis correlation (0.59)** rather than the full-sample 0.27;
2. capping DAL at **10%** of the pair. A 10/90 split changes volatility relative to XOM alone by −1.1, 0.0, −3.5 and −4.9 points in the four stress windows, and adds only 0.6 points at a 0.59 correlation;
3. watching the 60-day correlation and volatility, and cutting DAL back towards XOM alone if the correlation turns positive while volatility is above 39.0%.

## How it is built

* **Every number in the PDF is computed by the code.** The text uses inline expressions, so nothing is typed by hand.
* The code uses only four libraries: `numpy`, `pandas`, `matplotlib` and `eodhd`.
* `dev/` holds independent checks that are not part of the note:
  * `checks.py` recomputes every estimator with `scipy`/`statsmodels` (183 checks);
  * `audit.py` matches every number in the PDF to the code (`number_audit.md` is its report);
  * `sensitivity.py` tests how the conclusions depend on window lengths and thresholds;
  * `margins.py` and the two Swift scripts check the page layout;
  * `qmd_to_py.py` and `check_py_export.py` produce and test the `.py` version.

## Running it

The price data come from [EODHD](https://eodhd.com) and are not included here, because the data licence doesn't allow redistribution. Put your own EODHD API key in `TOKEN` near the top of the code and run it once to build `data.csv`.

```bash
pip install numpy pandas matplotlib eodhd
python FM442_A1.py                 # prints the tables and every number quoted in the note
quarto render FM442_A1.qmd         # rebuilds the PDF (needs Quarto)
```

The checks in `dev/` also need `scipy` and `statsmodels`; run them from the repository root, for example `python dev/checks.py`.

*Coursework for FM442 at the London School of Economics (Assignment 1, autumn 2026).*
