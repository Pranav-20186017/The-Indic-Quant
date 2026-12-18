# 01 · Fat tails in the Nifty 50

This folder holds the code for The Indic Quant, video 01. The link to the video comes after publication.

**Education only. This is not investment advice.**

## How the numbers flow
```
NSE and S&P 500 closes ──> nifty_data.py (checks every row) ──> fat_tails.py (all the statistics)
                                                                   ├──> fat_tails.ipynb (step by step, for you to read)
                                                                   └──> results/published_nse.json (the numbers in the video)
```
- `fat_tails.py` holds every calculation. The notebook and the video's animations call the same functions.
- `results/published_nse.json` holds the computed statistics that the video uses, with the data source, the SHA-256 of
  the closes and the conventions. The video's build checks its animation data against this file. Cited figures (for
  example from papers) are not in this file; the video names their sources.
- The notebook is stored with its outputs, so you can read the results without running it.
- `charts.py` holds the chart style (the channel colours) and the slider helper. It draws only; it computes no
  result. Every number on a chart comes from `fat_tails.py` or from a formula in the notebook.

## What the notebook shows
Each chapter starts with the theory in equations (LaTeX), then the code that computes the result, then a chart.
Some charts have sliders (ipywidgets). GitHub cannot run them, so it shows each of these charts with its default
values. To move the sliders, open the notebook in Jupyter, or use the "Open in Colab" badge at the top of the
notebook. The sliders only draw a chart again, from data that the notebook already computed or from a formula.

- **Ch 1:** 30 calendar years of the Nifty 50, the compounded rate, the plain average and σ. The σ levels of a normal
  distribution and their waiting times.
- **Ch 2:** daily log returns compared with a normal distribution. Since 1995, 18 days are beyond 5σ. A normal
  distribution expects 0.004. The middle is also too full: 78.5% of days are inside ±1σ, against 68.3%.
- **Ch 3:** volatility comes in clusters: big moves follow big moves. Divide each day by the σ of the month before it,
  and most of the excess kurtosis goes. The same days in 1,000 random orders keep their fat tails.
- **Ch 4:** a mix of a calm and a stormy normal distribution has fat tails, because the variance changes
  (excess kurtosis = 3·Var(σ²)/E[σ²]²). This does not need clusters: the same days in random order give the same mix.
  Clusters say *when* the variance changes. The mix explains about half of the excess kurtosis.
- **Ch 5:** GARCH gives each day its own σ. Over all 7,623 days, 18 days are beyond ±5σ with one σ and 9 with each
  day's GARCH σ: 6 stay beyond, 12 move back inside, and 3 days that looked ordinary cross the line. The Student-t
  innovations (ν about 6.7) expect about 5 days beyond 5σ. Selected events also get a σ from a fit on the days before
  the event only, because a fit on all days uses the future.
- **Ch 6:** kurtosis falls when days add up to weeks and months. Calendar months hold 17 to 23 trading days, so the
  notebook also uses fixed blocks of trading days, and shows the range over all start days (a block total depends on
  the start day). Lower kurtosis does not mean normal tails: about 1.5% of days, weeks and months are beyond ±3σ,
  against 0.27% for a normal distribution.
- **Ch 7:** the tail exponent (Hill), with block-bootstrap intervals; the S&P 500 over all its data and over the same
  window; Taleb's maximum-to-sum test against 5,000 normal samples.
- **Ch 8:** a normal 99.9% Value at Risk with one σ for all days fails 7.6 times as often as it promises (an in-sample
  check), and the Expected Shortfall of the data is about twice the normal one. Then an out-of-sample backtest from 2000
  (6,586 sessions) of four models, with the Kupiec and Christoffersen tests. At 99.9% each model has only about 7
  expected breaches, so these tests have little power. The historical VaR depends on the quantile rule (9 to 12
  breaches), and the cell shows all three.

## Data
- **Nifty 50:** daily closes of the NIFTY 50 price index, from 3 Nov 1995 to 30 Jun 2026 (7,624 closes). The channel's
  copy of the official closes is not in this repository. `results/inputs.json` records its SHA-256, computed on the
  dates and closes only (not on the file layout):
  `226392d21c55151203fc036a824a1338109eb033b489819a4694c042d4f1b195`. To get the same numbers as the video, do these
  steps:
  1. Go to niftyindices.com > Reports > Historical Data > NIFTY 50.
  2. Download the CSV file.
  3. Save it as `nifty50.csv` in this folder.
  4. Run the notebook. The last cell prints whether your closes have the same SHA-256 as the published results. If one
     close differs, the hash differs, and the cell says so.
- **If you do not download the data**, the notebook uses Yahoo Finance (`^NSEI`). That data starts in September 2007,
  so most numbers are different, and the run goes to `results/yahoo_run.json`. Fat tails and volatility clustering show
  clearly in that window (excess kurtosis about 15). The daily-to-monthly drop shows too (about 15 to 5), but weekly
  and monthly returns have about the same kurtosis, because 2008 and 2020 have a large effect on 19 years of data.
- **S&P 500:** Yahoo Finance (`^GSPC`), 1950 to 30 Jun 2026, or the CSV file in the `SPX_CSV` environment variable.
- The loader stops on a bad date, a close that is not a number, a duplicate date or a close that is zero or
  negative. It never drops a row, because a dropped close joins two days into one return.
- The data ends at least three months before publication. This is an editorial choice of the channel.

## Results files
| File | Written by | In git |
|---|---|---|
| `results/published_nse.json` | the channel, with `python fat_tails.py publish` (see below) | yes |
| `results/inputs.json` | the channel, by hand: the approved inputs (hashes, dates, counts) | yes |
| `results/nse_run.json` | your run on `nifty50.csv`. The last cell compares it with the published file | no |
| `results/yahoo_run.json` | your run on Yahoo data | no |
| `results/candidate_nse.json` | the publish step, before it replaces the published file | no |

The notebook never writes `published_nse.json`. `python fat_tails.py publish` runs every calculation in full mode,
writes `candidate_nse.json`, and stops if the inputs do not match `results/inputs.json`, a fit did not converge, a
section is empty or a value is not finite. It prints every difference from the published file. Only
`python fat_tails.py publish --yes` replaces the published file, in one atomic step.

## Run the notebook and the tests
```sh
python -m venv .venv && .venv/bin/pip install -r requirements-lock.txt   # or requirements.txt for newer versions
.venv/bin/jupyter lab fat_tails.ipynb
.venv/bin/python -m pytest tests
```
Most tests need no market data. They check the loader on bad files, the EM fit on a known mixture, the Hill estimate on
a known tail, the VaR tests, the Expected Shortfall formula against numerical integration, that a forecast never uses
later days, the publish guard, and that a results file never contains NaN. One test needs `nifty50.csv` and checks the
published counts and dates (18 / 9 / 6 / 3); it is skipped without the file.

## References
- Taleb (2020; 3rd ed. 2025), *Statistical Consequences of Fat Tails*, arXiv 2001.10488.
- Cont (2001), "Empirical properties of asset returns: stylized facts and statistical issues", *Quantitative Finance* 1(2).
- Pan and Sinha (2008), "Inverse cubic law of index fluctuation distribution in Indian markets", *Physica A* 387.
- Gopikrishnan, Meyer, Amaral and Stanley (1998), "Inverse cubic law for the distribution of stock price variations", *EPJ B* 3.
- Engle (1982), ARCH, *Econometrica* 50(4). Bollerslev (1986), GARCH, *Journal of Econometrics* 31(3).
- Hill (1975), "A simple general approach to inference about the tail of a distribution", *Annals of Statistics* 3(5).
- Kupiec (1995), "Techniques for verifying the accuracy of risk measurement models", *Journal of Derivatives* 3(2).
- Christoffersen (1998), "Evaluating interval forecasts", *International Economic Review* 39(4).
