# 02 · How GARCH predicts volatility: the Nifty 50 experiment

This folder holds the code for The Indic Quant, video 02. The link to the video comes after publication.

**Education only. This is not investment advice.** The model forecasts the size of a move, not its direction. It
gives no trading signal.

## How the numbers flow
```
NSE closes ──> nifty_data.py (checks every row) ──> replay.py (the GARCH replay) ──> teaching.py (the worked examples)
                                                      ├──> garch.ipynb (step by step, for you to read)
                                                      └──> results/published_replay.json, results/published_teaching.json
                                                           (the numbers in the video)
```
- `replay.py` and `teaching.py` hold every calculation. The notebook and the video's animations call the same
  functions. `garch_tools.py` holds five helpers from the video 01 module, without change, so this folder runs alone.
- `results/published_replay.json` and `results/published_teaching.json` hold the results that the video uses.
  `results/episode01_published.json` is a copy of the video 01 results file. The replay reads the SHA-256 of the
  video 01 closes from it, and it checks its breach dates against the video 01 backtest.
- The notebook is stored with its outputs, so you can read the results without running it.
- `charts.py` holds the chart style (the channel colours) and the slider helper. It draws only; it computes no
  result. Every number on a chart comes from `replay.py` and `teaching.py` or from a formula in the notebook.

## What the notebook shows
Each chapter starts with the theory in equations (LaTeX), then the code that computes the result, then a chart.
Some charts have sliders (ipywidgets). GitHub cannot run them, so it shows each of these charts with its default
values. To move the sliders, open the notebook in Jupyter, or use the "Open in Colab" badge at the top of the
notebook. The sliders only draw a chart again, from data that the notebook already computed or from a formula.

- **The replay:** for each session from 3 Jan 2000 to 30 Jun 2026 (6,586 sessions), the model uses only earlier data.
  Each January it fits GARCH(1,1) again on all earlier returns, with normal shocks and with Student's t shocks. After
  each close it updates the variance forecast.
- **Ch 1:** a 21-day rolling standard deviation around 14 May 2004. It reacts little to one extreme day, and it falls
  like a cliff 21 sessions later, when the extreme days leave the window. A 250-day window barely moves.
- **Ch 2:** the 2004 fit with the `arch` library, on the 2,040 returns before 2004. The variance update after Friday 14
  May in its three terms: ω + α·ε² + β·h. The half-life of a shock, for 2004 and for each January refit.
- **Ch 3:** the shape of the shocks. The chance of a 10% fall on Monday 17 May under a normal distribution and under a
  Student's t distribution with the same variance. The quantiles at 5%, 1% and 0.1%, and Monday's two loss thresholds.
- **Ch 4:** Thursday 13 to Tuesday 18 May 2004: the returns, σ, the t threshold, z and the breaches. The same return as
  Friday, measured against Monday's larger σ.
- **Ch 5:** the full test. At the 0.1% level a calibrated model expects 6.6 breaches. GARCH with normal shocks has 34,
  the t model's σ with normal quantiles (the distribution swap) has 35, and GARCH with t shocks has 8. The binomial
  chance of each count. The chance of a pair on neighbouring sessions if the breaches fell on random sessions (0.85% at
  0.1%), exact and by simulation. The expected shortfall of the t model against the real breaches.
- **Results:** the last cell builds all results again and compares them with the published files.

## Data
- **Nifty 50:** daily closes of the NIFTY 50 price index, from 3 Nov 1995 to 30 Jun 2026 (7,624 closes). This is the
  window of video 01. The channel's copy of the official closes is not in this repository. Its SHA-256, computed on the
  dates and closes only (not on the file layout), is in `results/episode01_published.json`:
  `226392d21c55151203fc036a824a1338109eb033b489819a4694c042d4f1b195`. To get the same numbers as the video, do these
  steps:
  1. Go to niftyindices.com > Reports > Historical Data > NIFTY 50.
  2. Download the CSV file.
  3. Save it as `nifty50.csv` in this folder. You can also set `NIFTY_CSV` to the path of the file.
  4. Run the notebook. The data cell prints whether your closes have the same SHA-256 as the video. The last cell
     compares every result with the published files.
- **If you do not download the data**, the notebook uses Yahoo Finance (`^NSEI`). That data starts in September 2007,
  so it does not include May 2004. The notebook then skips the May 2004 cells, starts the test three years after the
  first close, and does not compare the results with the video.
- The loader stops on a bad date, a close that is not a number, a duplicate date or a close that is zero or negative.
  It never drops a row, because a dropped close joins two days into one return.
- The data ends at least three months before publication. This is an editorial choice of the channel.

## Results files
| File | Written by | In git |
|---|---|---|
| `results/published_replay.json` | the channel: the replay results in the video | yes |
| `results/published_teaching.json` | the channel: the worked examples in the video | yes |
| `results/episode01_published.json` | the channel: a copy of the video 01 results | yes |
| `results/replay_run.json`, `results/teaching_run.json` | your run (the notebook, or `python replay.py` and `python teaching.py`) | no |

The notebook never writes the published files. The comparison needs the same text, counts, dates and True/False
values. A float can differ by a relative 1e-4, because a fit can move in the last digits with other library versions.
With the versions in `requirements-lock.txt`, the numbers agree to the last digits.

## Run the notebook and the tests
```sh
python -m venv .venv && .venv/bin/pip install -r requirements-lock.txt   # or requirements.txt for newer versions
.venv/bin/jupyter lab garch.ipynb
.venv/bin/python -m pytest tests
```
Most tests need no market data. They check the expected shortfall formula against numerical integration, the
random-placement formula against a full count, that a forecast never uses later days, the variance update and the
thresholds of the replay, and the comparison of results files. One test needs `nifty50.csv` and checks the published
counts and dates; it is skipped without the file.

## References
- Engle (1982), "Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom
  inflation", *Econometrica* 50(4).
- Bollerslev (1986), "Generalized autoregressive conditional heteroskedasticity", *Journal of Econometrics* 31,
  307–327.
- Bollerslev (1987), "A conditionally heteroskedastic time series model for speculative prices and rates of return",
  *Review of Economics and Statistics* 69, 542–547.
- Christoffersen (1998), "Evaluating interval forecasts", *International Economic Review* 39, 841–862. The
  random-placement check in this notebook takes the breach count as given. It is not Christoffersen's likelihood
  ratio test.
- McNeil and Frey (2000), "Estimation of tail-related risk measures for heteroscedastic financial time series",
  *Journal of Empirical Finance* 7, 271–300. A next step: model the tail beyond a high threshold (extreme value theory).
- Sheppard, *arch*: ARCH models in Python (github.com/bashtage/arch).
