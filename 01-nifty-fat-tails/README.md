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
- `results/published_nse.json` holds every number that the video uses, with the data source, the SHA-256 of the data
  file and the conventions. The video's build checks its animation data against this file.
- The notebook is stored with its outputs, so you can read the results without running it.

## What the notebook shows
- **Ch 1:** 30 calendar years of the Nifty 50, the compounded rate, the plain average and σ. The σ levels of a normal
  distribution and their waiting times.
- **Ch 2:** daily log returns compared with a normal distribution. Since 1995, 18 days are beyond 5σ. A normal
  distribution expects 0.004.
- **Ch 3:** volatility comes in clusters: big moves follow big moves. Divide each day by the σ of the month before it,
  and most of the excess kurtosis goes. The same days in 1,000 random orders keep their fat tails.
- **Ch 4:** a mix of a calm and a stormy normal distribution has fat tails, because the variance changes
  (excess kurtosis = 3·Var(σ²)/E[σ²]²). This does not need clusters: the same days in random order give the same mix.
  Clusters say *when* the variance changes. The mix explains about half of the excess kurtosis.
- **Ch 5:** GARCH gives each day its own σ. Some jumps remain, and two of them are election-result days. Each event
  has two GARCH σs: one from a fit on all days, and one from a fit on the days before the event only.
- **Ch 6:** tails get thinner when days add up to months, but slowly. The notebook shows calendar months and fixed blocks
  of trading days. A block total depends on the start day, so it shows the range over all start days.
- **Ch 7:** the tail exponent (Hill), with block-bootstrap intervals; the S&P 500 over all its data and over the same
  window; Taleb's maximum-to-sum test against 5,000 normal samples.
- **Ch 8:** a normal 99.9% Value at Risk with one σ for all days fails 7.6 times as often as it promises (an in-sample
  check). Then an out-of-sample backtest from 2000 of four models, with the Kupiec and Christoffersen tests.

## Data
- **Nifty 50:** official daily closes from NSE Indices, from 3 Nov 1995 (the index base date) to 30 Jun 2026.
  This repository does not include NSE data. To get the same numbers as the video, do these steps:
  1. Go to niftyindices.com > Reports > Historical Data > NIFTY 50.
  2. Download the CSV file.
  3. Save it as `nifty50.csv` in this folder.
- **If you do not download the data**, the notebook uses Yahoo Finance (`^NSEI`). That data starts in September 2007,
  so most numbers are different, and the run goes to `results/yahoo_run.json`. Fat tails and volatility clustering show
  clearly in that window (excess kurtosis about 15). The daily-to-monthly drop shows too (about 15 to 5), but weekly
  and monthly returns have about the same kurtosis, because 2008 and 2020 have a large effect on 19 years of data.
- **S&P 500:** Yahoo Finance (`^GSPC`), 1950 to 30 Jun 2026, or the CSV file in the `SPX_CSV` environment variable.
- The loader stops on a bad date, a close that is not a number, a duplicate date or a close that is zero or
  negative. It never drops a row, because a dropped close joins two days into one return.
- The data ends at least three months before publication. This is the channel's own rule. It is at least as strict as
  the SEBI rules for educational content.

## Results files
| File | Written by | In git |
|---|---|---|
| `results/published_nse.json` | the channel, from the official NSE file (`PUBLISH = True` in the last cell) | yes |
| `results/nse_run.json` | your run on the NSE file. The last cell compares it with the published file | no |
| `results/yahoo_run.json` | your run on Yahoo data | no |

## Run the notebook and the tests
```sh
python -m venv .venv && .venv/bin/pip install -r requirements-lock.txt   # or requirements.txt for newer versions
.venv/bin/jupyter lab fat_tails.ipynb
.venv/bin/python -m pytest tests
```
The tests need no market data. They check the loader on bad files, the EM fit on a known mixture, the Hill estimate on
a known tail, the VaR tests, and that a results file never contains NaN.

## References
- Taleb (2020; 3rd ed. 2025), *Statistical Consequences of Fat Tails*, arXiv 2001.10488.
- Cont (2001), "Empirical properties of asset returns: stylized facts and statistical issues", *Quantitative Finance* 1(2).
- Pan and Sinha (2008), "Inverse cubic law of index fluctuation distribution in Indian markets", *Physica A* 387.
- Gopikrishnan, Meyer, Amaral and Stanley (1998), "Inverse cubic law for the distribution of stock price variations", *EPJ B* 3.
- Engle (1982), ARCH, *Econometrica* 50(4). Bollerslev (1986), GARCH, *Journal of Econometrics* 31(3).
- Hill (1975), "A simple general approach to inference about the tail of a distribution", *Annals of Statistics* 3(5).
- Kupiec (1995), "Techniques for verifying the accuracy of risk measurement models", *Journal of Derivatives* 3(2).
- Christoffersen (1998), "Evaluating interval forecasts", *International Economic Review* 39(4).
