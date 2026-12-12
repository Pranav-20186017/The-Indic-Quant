"""Statistics for the fat-tails notebook (The Indic Quant, video 01).

The notebook, the results file and the video's animation data all call these functions. So each number has one source.

Conventions (every results file records them in "meta"):
- Daily returns are log returns: r_t = ln(P_t / P_t-1). A weekly or monthly return is the sum of its daily log returns.
- σ uses ddof = 1 (the pandas default). z = (r − mean) / σ.
- Skewness and kurtosis use population moments (the scipy default). "Average z⁴" is excess kurtosis + 3 with the same
  population moments, so the two numbers always agree.
- One year has 252 trading days. A normal tail is two-sided, unless a function says otherwise.
"""
from __future__ import annotations

import hashlib
import json
import math
import numbers
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp

DAYS = 252
CONVENTIONS = {"return_type": "log", "ddof_sigma": 1, "moments": "population (scipy default)", "annualisation": DAYS,
               "normal_tail": "two-sided"}


# ---- returns and z ---------------------------------------------------------------------------------------------------
def log_returns(px: pd.Series) -> pd.Series:
    return np.log(px).diff().dropna().rename("r")


def zscores(r: pd.Series) -> pd.Series:
    return (r - r.mean()) / r.std()


def moments(r: pd.Series) -> dict:
    k = float(stats.kurtosis(r))
    return {"n": len(r), "mean_daily_pct": float(r.mean() * 100), "sd_daily_pct": float(r.std() * 100),
            "sd_annual_pct": float(r.std() * math.sqrt(DAYS) * 100), "skew": float(stats.skew(r)), "excess_kurtosis": k,
            "average_z4": k + 3}


def normal_tail(k: float) -> float:
    """P(|Z| > k) for a standard normal Z."""
    return float(2 * stats.norm.sf(k))


def waiting_years(p_daily: float) -> float:
    """Expected wait, in years, for an event with this probability on each trading day."""
    return 1 / p_daily / DAYS


def sigma_odds(ks=(1, 2, 3, 4, 5, 6)) -> list[dict]:
    out = []
    for k in ks:
        p = normal_tail(k)
        out.append({"k": k, "p_two_sided": p, "once_every_days": 1 / p, "once_every_years": waiting_years(p),
                    "inside_pct": (1 - p) * 100})
    return out


def tail_counts(z: pd.Series, ks=(3, 4, 5, 6)) -> list[dict]:
    n = len(z)
    return [{"k": k, "observed": int((z.abs() > k).sum()), "losses": int((z < -k).sum()), "gains": int((z > k).sum()),
             "expected": n * normal_tail(k)} for k in ks]


def extreme_days(r: pd.Series, z: pd.Series, top: int = 18) -> list[dict]:
    return [{"date": f"{d.date()}", "ret_pct": float(np.expm1(r[d]) * 100), "log_ret_pct": float(r[d] * 100),
             "z": float(z[d]), "once_every_years": waiting_years(normal_tail(abs(z[d])))}
            for d in z.abs().nlargest(top).index]


# ---- Ch 1: calendar years ----------------------------------------------------------------------------------------
def cagr(px: pd.Series) -> float:
    yrs = (px.index[-1] - px.index[0]).days / 365.25
    return float((px.iloc[-1] / px.iloc[0]) ** (1 / yrs) - 1)


def calendar_years(px: pd.Series, first: int = 1996, last: int = 2025, band=(0.08, 0.14)) -> dict:
    """Simple return of each calendar year (year-end close to year-end close), and what the video says about them."""
    cal = px.resample("YE").last().pct_change().dropna()[str(first):str(last)]
    yrs = len(cal)
    return {"years": [int(d.year) for d in cal.index], "ret_pct": [float(x * 100) for x in cal],
            "band_pct": [band[0] * 100, band[1] * 100], "in_band": int(((cal > band[0]) & (cal < band[1])).sum()),
            "negative": int((cal < 0).sum()),
            "plain_average_pct": float(cal.mean() * 100), "sd_pct": float(cal.std() * 100),
            "compounded_same_years_pct": float(((1 + cal).prod() ** (1 / yrs) - 1) * 100),
            "cagr_pct": cagr(px) * 100, "cagr_from": f"{px.index[0]:%b %Y}", "cagr_to": f"{px.index[-1]:%b %Y}"}


# ---- Ch 3: volatility clustering ---------------------------------------------------------------------------------
def autocorrelations(r: pd.Series, lag: int = 1) -> dict:
    """returns: linear autocorrelation. signs: direction only (up or down). abs: size only."""
    return {"returns": float(r.autocorr(lag)), "signs": float(np.sign(r).autocorr(lag)),
            "abs": float(r.abs().autocorr(lag))}


def acf_curve(r: pd.Series, lags=range(1, 101)) -> dict:
    """Autocorrelation of the returns and of their sizes at each lag (Ch 3 chart)."""
    return {"lags": list(lags), "returns": [float(r.autocorr(k)) for k in lags],
            "abs": [float(r.abs().autocorr(k)) for k in lags]}


def one_day(r: pd.Series) -> dict:
    """The day with the largest (r − mean)⁴: its share of the sum, the top-10 share, and the excess kurtosis without
    that day. Used for the Nifty (Ch 2, 7) and the S&P 500 (Ch 7)."""
    d4 = (r - r.mean()) ** 4
    top = d4.sort_values(ascending=False)
    i = top.index[0]
    return {"date": f"{i:%Y-%m-%d}", "ret_pct": float(np.expm1(r[i]) * 100), "share_pct": float(top.iloc[0] / d4.sum() * 100),
            "top10_share_pct": float(top.iloc[:10].sum() / d4.sum() * 100),
            "kurt_without": float(stats.kurtosis(r.drop(i)))}


def rolling_vol(r: pd.Series, window: int = 21) -> pd.Series:
    """σ of the last `window` days, annualised, in percent."""
    return r.rolling(window).std() * math.sqrt(DAYS) * 100


def rescaled(r, window: int = 21) -> pd.Series:
    """Each day divided by the σ of the `window` days before it. The shift(1) keeps a day out of its own σ.
    A Series keeps its dates; an array gets a plain 0, 1, 2 ... index."""
    x = r.astype(float) if isinstance(r, pd.Series) else pd.Series(np.asarray(r, dtype=float))
    return (x / x.rolling(window).std().shift(1)).dropna()


def rescaled_kurtosis(r, window: int = 21) -> float:
    return float(stats.kurtosis(rescaled(r, window)))


def shuffle_test(r, stat=rescaled_kurtosis, n_perm: int = 1000, seed: int = 1) -> dict:
    """Compare a statistic of the real day order with the same days in random orders.

    Null hypothesis: the order of the days does not matter (the returns are exchangeable). p_lower (p_upper) is the
    share of random orders with a value at or below (at or above) the real one, with the usual +1 correction.
    """
    a = np.asarray(r, dtype=float)
    rng = np.random.default_rng(seed)
    real = float(stat(a))
    sims = np.array([stat(rng.permutation(a)) for _ in range(n_perm)])
    return {"real": real, "n_perm": n_perm, "seed": seed, "median": float(np.median(sims)),
            "p05": float(np.quantile(sims, 0.05)), "p95": float(np.quantile(sims, 0.95)), "min": float(sims.min()),
            "max": float(sims.max()), "p_lower": float((1 + (sims <= real).sum()) / (n_perm + 1)),
            "p_upper": float((1 + (sims >= real).sum()) / (n_perm + 1))}


def calendar_kurtosis(index: pd.DatetimeIndex, rule: str = "ME"):
    """A statistic for shuffle_test: the excess kurtosis of calendar sums (weeks: "W-FRI", months: "ME") of daily
    returns put on these dates. The dates stay fixed; only the order of the returns changes."""
    grp = pd.Series(0.0, index=index).resample(rule).sum(min_count=1)
    codes = np.searchsorted(grp.index.values, index.values)        # the period of each day
    def stat(values):
        sums = np.bincount(codes, weights=np.asarray(values, dtype=float), minlength=len(grp))
        return float(stats.kurtosis(sums[np.bincount(codes, minlength=len(grp)) > 0]))
    return stat


# ---- Ch 4: a mix of two normal distributions -----------------------------------------------------------------------
def fit_two_normals(r, tol: float = 1e-12, max_iter: int = 10_000) -> dict:
    """Fit a zero-mean mixture of two normal distributions with EM (after removing the mean).

    The E-step works with log densities (logsumexp), so far-out days do not underflow. EM stops when the
    log-likelihood gains less than `tol` in one step. A floor stops a component from collapsing onto one day.
    """
    x = np.asarray(r, dtype=float)
    x = x - x.mean()
    sd = x.std()
    floor = (1e-3 * sd) ** 2
    w, v1, v2 = 0.7, (0.6 * sd) ** 2, (1.8 * sd) ** 2
    ll_old, converged = -np.inf, False
    for it in range(1, max_iter + 1):
        la = math.log(w) + stats.norm.logpdf(x, 0, math.sqrt(v1))
        lb = math.log(1 - w) + stats.norm.logpdf(x, 0, math.sqrt(v2))
        ll_i = np.logaddexp(la, lb)
        ll = float(ll_i.sum())
        t = np.exp(la - ll_i)                       # P(calm | day)
        w = float(t.mean())
        v1 = max(float((t * x**2).sum() / t.sum()), floor)
        v2 = max(float(((1 - t) * x**2).sum() / (1 - t).sum()), floor)
        if ll - ll_old < tol:
            converged = True
            break
        ll_old = ll
    if not 0.01 < w < 0.99:
        raise RuntimeError(f"degenerate mixture: weight {w:.4f}")
    if v1 > v2:                                     # keep the calm part first
        w, v1, v2 = 1 - w, v2, v1
    return {"w_calm": w, "sd_calm": math.sqrt(v1), "sd_storm": math.sqrt(v2), "loglik": ll, "iterations": it,
            "converged": converged}


def mixture_stats(w: float, s1: float, s2: float, k: float = 5.0) -> dict:
    """σ, excess kurtosis and the tail beyond kσ of a zero-mean mixture of two normal distributions.

    For r = σ·ε with ε ~ N(0, 1), independent of σ: excess kurtosis = 3 · Var(σ²) / E[σ²]². A spread in the variance
    alone gives fat tails. A finite mix of normal distributions still has finite moments of every order, so its tails
    are fatter than normal but are not a power law.
    """
    e2 = w * s1**2 + (1 - w) * s2**2
    e4 = w * s1**4 + (1 - w) * s2**4
    sd = math.sqrt(e2)
    p_k = 2 * (w * stats.norm.sf(k * sd / s1) + (1 - w) * stats.norm.sf(k * sd / s2))
    return {"sd_mix": sd, "excess_kurtosis": 3 * (e4 - e2**2) / e2**2, f"p_beyond_{k:g}sd": float(p_k),
            f"p_beyond_{k:g}sd_normal": normal_tail(k)}


# ---- Ch 5: GARCH -----------------------------------------------------------------------------------------------------
def fit_garch(r: pd.Series, dist: str = "t"):
    """GARCH(1, 1) with a constant mean, on returns in percent. Raises if the optimiser did not converge."""
    from arch import arch_model
    res = arch_model(100 * r, vol="GARCH", p=1, q=1, dist=dist).fit(disp="off")
    if res.convergence_flag != 0:
        raise RuntimeError(f"GARCH did not converge (flag {res.convergence_flag})")
    return res


def garch_params(res) -> dict:
    p = res.params
    pers = float(p["alpha[1]"] + p["beta[1]"])
    out = {"mu": float(p["mu"]), "omega": float(p["omega"]), "alpha": float(p["alpha[1]"]), "beta": float(p["beta[1]"]),
           "persistence": pers, "half_life_days": math.log(0.5) / math.log(pers) if 0 < pers < 1 else None}
    if "nu" in p:
        out["nu"] = float(p["nu"])
    return out


def garch_z_past_only(r: pd.Series, date, dist: str = "t") -> dict:
    """z of one day against a GARCH σ that uses only the days before it: refit, then a one-step forecast."""
    d = pd.Timestamp(date)
    res = fit_garch(r[r.index < d], dist)
    f = res.forecast(horizon=1, reindex=False)
    mu, s = float(f.mean.iloc[-1, 0]), math.sqrt(float(f.residual_variance.iloc[-1, 0]))
    return {"z": (100 * float(r[d]) - mu) / s, "sigma_pct": s, **{f"param_{k}": v for k, v in garch_params(res).items()}}


def t_tail(k: float, nu: float) -> float:
    """P(|ε| > k) for a Student t with ν degrees of freedom, scaled to variance 1 (the GARCH-t innovation)."""
    return float(2 * stats.t.sf(k * math.sqrt(nu / (nu - 2)), nu))


def reclassify(z: pd.Series, u: pd.Series, k: float = 5.0) -> dict:
    """Days beyond ±k with one σ for all days (z), and with each day's own GARCH σ (u), over every day.

    Both masks use the unrounded values. "retained" are beyond k both times, "dropped" only with one σ, "new" only
    with GARCH σ.
    """
    if not u.index.equals(z.index) or not np.isfinite(u.to_numpy()).all():
        raise ValueError("the GARCH residuals must cover the same days as z, with finite values")
    fixed, adjusted = z.abs() > k, u.abs() > k
    dates = lambda m: [f"{d:%Y-%m-%d}" for d in z.index[m.to_numpy()]]
    return {"k": k, "n": len(z), "fixed": int(fixed.sum()), "adjusted": int(adjusted.sum()),
            "retained": int((fixed & adjusted).sum()), "dropped": int((fixed & ~adjusted).sum()),
            "new": int((~fixed & adjusted).sum()), "retained_dates": dates(fixed & adjusted),
            "dropped_dates": dates(fixed & ~adjusted), "new_dates": dates(~fixed & adjusted),
            "days": [{"date": f"{d:%Y-%m-%d}", "z_one_sigma": float(z[d]), "z_garch": float(u[d])}
                     for d in z.index[(fixed | adjusted).to_numpy()]]}


def ljung_box(x, lags=(5, 10, 20)) -> list[dict]:
    """Ljung-Box Q test for autocorrelation up to each lag. A small p means that dependence is left."""
    a = np.asarray(x, dtype=float)
    a = a - a.mean()
    n = len(a)
    den = (a**2).sum()
    rho = np.array([(a[k:] * a[:-k]).sum() / den for k in range(1, max(lags) + 1)])
    out = []
    for m in lags:
        q = n * (n + 2) * np.sum(rho[:m] ** 2 / (n - np.arange(1, m + 1)))
        out.append({"lag": m, "Q": float(q), "p": float(stats.chi2.sf(q, m))})
    return out


# ---- Ch 6: days, weeks, months -------------------------------------------------------------------------------------
def calendar_sums(r: pd.Series, rule: str) -> pd.Series:
    return r.resample(rule).sum(min_count=1).dropna()


def block_sums(r: pd.Series, k: int) -> np.ndarray:
    """Sums of non-overlapping blocks of k trading days, from the first day. The last incomplete block is dropped."""
    a = np.asarray(r, dtype=float)
    m = len(a) // k
    return a[: m * k].reshape(m, k).sum(axis=1)


def aggregation(r: pd.Series) -> dict:
    """Excess kurtosis of daily, calendar-week and calendar-month returns, and of fixed blocks of 5, 21, 63 and 252
    trading days. Calendar months hold different numbers of trading days (horizon_tails reports the range), so they
    mix two things: time and the number of days."""
    out = {"calendar": {}, "blocks": {}}
    for name, rule in (("daily", None), ("weekly", "W-FRI"), ("monthly", "ME")):
        x = r if rule is None else calendar_sums(r, rule)
        out["calendar"][name] = {"n": len(x), "excess_kurtosis": float(stats.kurtosis(x))}
    # A block total depends on the day the blocks start: one block can hold a whole crash, or split it in two.
    # So report every start day (0 to k − 1), not one.
    a = np.asarray(r, dtype=float)
    for k in (5, 21, 63, 252):
        ks = np.array([stats.kurtosis(block_sums(a[o:], k)) for o in range(k)])
        out["blocks"][str(k)] = {"n": len(a) // k, "median": float(np.median(ks)), "min": float(ks.min()),
                                 "max": float(ks.max()), "start_0": float(ks[0])}
    return out


def horizon_tails(r: pd.Series, k: float = 3.0) -> dict:
    """At each calendar horizon: the share of periods beyond ±kσ (each horizon's own mean and σ), the largest |z|, and
    for months the fewest and most trading days in one month. Lower kurtosis does not mean a normal tail."""
    out = {"normal_share_pct": normal_tail(k) * 100}
    for name, rule in (("daily", None), ("weekly", "W-FRI"), ("monthly", "ME")):
        x = r if rule is None else calendar_sums(r, rule)
        zz = (x - x.mean()) / x.std()
        out[name] = {"n": len(x), "beyond": int((zz.abs() > k).sum()), "share_pct": float((zz.abs() > k).mean() * 100),
                     "expected": len(x) * normal_tail(k), "max_abs_z": float(zz.abs().max())}
    days = r.resample("ME").count()
    days = days[days > 0]
    out["monthly"]["days_min"], out["monthly"]["days_max"] = int(days.min()), int(days.max())
    return out


def hill_curve(r: pd.Series, ks=range(20, 801, 10)) -> dict:
    """Hill α against k for losses and gains (the Ch 7 chart)."""
    return {side: {"k": list(ks), "alpha": [hill(v, k) for k in ks]}
            for side, v in (("losses", -r.values), ("gains", r.values))}


# ---- Ch 7: tail exponents and Taleb's maximum-to-sum test ----------------------------------------------------------
def hill(x, k: int) -> float:
    """Hill estimate of the tail exponent α from the k largest positive values of x."""
    a = np.sort(np.asarray(x, dtype=float)[np.asarray(x) > 0])[::-1]
    return float(1 / np.mean(np.log(a[:k] / a[k])))


def hill_bootstrap(r, k: int, side: str = "losses", block: int = 63, n_boot: int = 1000, seed: int = 1) -> dict:
    """Moving-block bootstrap interval for the Hill α. Blocks of `block` days keep most of the volatility clusters."""
    a = np.asarray(r, dtype=float)
    a = -a if side == "losses" else a
    n = len(a)
    rng = np.random.default_rng(seed)
    starts_max = n - block
    nb = math.ceil(n / block)
    sims = np.empty(n_boot)
    for i in range(n_boot):
        idx = (rng.integers(0, starts_max + 1, nb)[:, None] + np.arange(block)).ravel()[:n]
        sims[i] = hill(a[idx], k)
    return {"k": k, "alpha": hill(a, k), "lo95": float(np.quantile(sims, 0.025)), "hi95": float(np.quantile(sims, 0.975)),
            "block": block, "n_boot": n_boot}


def max_to_sum(x, p: int = 4) -> np.ndarray:
    """Running share of the biggest |x − mean|^p in the running sum. It goes to 0 if the p-th moment is finite (i.i.d.)."""
    a = np.asarray(x, dtype=float)
    d = np.abs(a - a.mean()) ** p
    return np.maximum.accumulate(d) / np.cumsum(d)


def max_to_sum_normal(n: int, p: int = 4, sims: int = 5000, seed: int = 1, chunk: int = 250) -> dict:
    """Final maximum-to-sum share for `sims` normal samples of length n: the range that thin tails give."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(0, sims, chunk):
        a = rng.standard_normal((min(chunk, sims - i), n))
        d = np.abs(a - a.mean(axis=1, keepdims=True)) ** p
        out.append(d.max(axis=1) / d.sum(axis=1))
    s = np.concatenate(out)
    return {"sims": sims, "seed": seed, "p05": float(np.quantile(s, 0.05)), "median": float(np.median(s)),
            "p95": float(np.quantile(s, 0.95)), "max": float(s.max())}


# ---- Ch 8: Value at Risk -------------------------------------------------------------------------------------------
def kupiec(hits, q: float) -> float:
    """Kupiec unconditional coverage test: p-value for 'the breach rate is 1 − q'."""
    h = np.asarray(hits, dtype=bool)
    n, x, pi = len(h), int(h.sum()), 1 - q
    if x in (0, n):
        ll1 = 0.0
    else:
        ph = x / n
        ll1 = x * math.log(ph) + (n - x) * math.log(1 - ph)
    ll0 = x * math.log(pi) + (n - x) * math.log(1 - pi)
    return float(stats.chi2.sf(-2 * (ll0 - ll1), 1))


def christoffersen(hits) -> float:
    """Christoffersen independence test: p-value for 'a breach today does not change the odds of one tomorrow'."""
    h = np.asarray(hits, dtype=int)
    a, b = h[:-1], h[1:]
    n00, n01 = int(((a == 0) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n10, n11 = int(((a == 1) & (b == 0)).sum()), int(((a == 1) & (b == 1)).sum())

    def ll(k, n):  # log-likelihood of k breaches in n days at the fitted rate
        if n == 0 or k in (0, n):
            return 0.0
        p = k / n
        return k * math.log(p) + (n - k) * math.log(1 - p)
    lr = -2 * (ll(n01 + n11, n00 + n01 + n10 + n11) - ll(n01, n00 + n01) - ll(n11, n10 + n11))
    return float(stats.chi2.sf(max(lr, 0.0), 1))


def normal_simple_es_pct(mu: float, sigma: float, q: float) -> float:
    """Expected Shortfall as a simple loss in percent, when the log return is normal(mu, sigma) (decimals).

    ES = E[1 − e^R | R < VaR quantile]. The truncated lognormal mean gives
    E[e^R | R < mu + sigma·a] = e^(mu + sigma²/2) · Φ(a − sigma) / p, with p = 1 − q and a = Φ⁻¹(p).
    Note: 1 − e^E[R | tail] is a different, slightly larger number (Jensen); do not use it.
    """
    p = 1.0 - q
    a = stats.norm.ppf(p)
    return float(100 * (1 - math.exp(mu + 0.5 * sigma**2) * stats.norm.cdf(a - sigma) / p))


def var_in_sample(r: pd.Series, q: float) -> dict:
    """Normal VaR with one mean and one σ for all days. This is an in-sample coverage check, not a forecast:
    the mean and σ use days that come after each breach. Losses are simple returns, in percent.

    es_normal_pct: the normal model's Expected Shortfall at q. es_empirical_pct: the average simple loss of the worst
    (1 − q) share of days (the days at or below the empirical quantile), not of the days past the normal VaR.
    """
    mu, sd = r.mean(), r.std()
    v = -(mu + sd * stats.norm.ppf(1 - q))                  # VaR as a positive log loss
    hits = r < -v
    n = len(r)
    loss = -np.expm1(r) * 100
    eq = r.quantile(1 - q)
    return {"q": q, "var_pct": float(-np.expm1(-v) * 100), "breaches": int(hits.sum()), "expected": n * (1 - q),
            "ratio": float(hits.sum() / (n * (1 - q))), "kupiec_p": kupiec(hits, q),
            "empirical_var_pct": float(-np.expm1(eq) * 100), "es_normal_pct": normal_simple_es_pct(mu, sd, q),
            "es_empirical_pct": float(loss[r <= eq].mean())}


def adjacent_pairs(hits) -> dict:
    """Breaches on two sessions in a row, and the chance of at least one such pair if the same number of breaches
    fell on random sessions (1 − C(n − h + 1, h) / C(n, h)). A small-sample check next to Christoffersen."""
    h = np.asarray(hits, dtype=bool)
    n, x = len(h), int(h.sum())
    pairs = int((h[1:] & h[:-1]).sum())
    p_any = 1 - math.comb(n - x + 1, x) / math.comb(n, x) if x > 1 else 0.0
    return {"pairs": pairs, "p_at_least_one_pair_random": float(p_any)}


def var_backtest(r: pd.Series, q: float, start: str = "2000-01-01", window: int = 1000) -> dict:
    """Out-of-sample VaR: each day's VaR uses only the days before it.

    The test starts on `start`, or later: on the first 1 January after the first day that has `window` days before it.

    rolling_normal: mean and σ of the last `window` days. historical: the (1 − q) quantile of the last `window` days.
    garch_normal / garch_t: GARCH(1, 1) refitted at the start of each calendar year on the days before it, then run
    forward with those fixed parameters (each σ_t uses returns up to t − 1).
    """
    from arch import arch_model
    first_full = r.index[min(window, len(r) - 1)]            # the first day with `window` days before it
    begin = max(pd.Timestamp(start), pd.Timestamp(f"{first_full.year + 1}-01-01"))
    test = r[begin:]
    if len(test) == 0:
        raise ValueError(f"no test days: the data ends before {begin:%Y-%m-%d}")
    lo = 1 - q
    out = {}
    roll = r.rolling(window)
    var = {"rolling_normal": -(roll.mean() + roll.std() * stats.norm.ppf(lo)).shift(1)[test.index],
           "historical": -roll.quantile(lo).shift(1)[test.index]}
    for dist in ("normal", "t"):
        parts = []
        for yr in sorted(set(test.index.year)):
            y0 = pd.Timestamp(f"{yr}-01-01")
            res = fit_garch(r[r.index < y0], dist)
            upto = r[: f"{yr}-12-31"]
            fixed = arch_model(100 * upto, vol="GARCH", p=1, q=1, dist=dist).fix(res.params)
            s = fixed.conditional_volatility[upto.index >= y0] / 100
            mu = res.params["mu"] / 100
            if dist == "t":
                nu = res.params["nu"]
                qq = stats.t.ppf(lo, nu) * math.sqrt((nu - 2) / nu)
            else:
                qq = stats.norm.ppf(lo)
            parts.append(-(mu + s * qq))
        var[f"garch_{dist}"] = pd.concat(parts)[test.index]
    n = len(test)
    for name, v in var.items():
        if not np.isfinite(v.to_numpy()).all():
            raise ValueError(f"{name}: a VaR forecast is missing or not finite")
        hits = (test < -v).values
        out[name] = {"breaches": int(hits.sum()), "expected": n * lo, "ratio": float(hits.sum() / (n * lo)),
                     "kupiec_p": kupiec(hits, q), "christoffersen_p": christoffersen(hits), **adjacent_pairs(hits),
                     "dates": [f"{d:%Y-%m-%d}" for d in test.index[hits]]}
    # The historical VaR at a far quantile depends on the interpolation rule (1,000 days: 0.1% is near the worst day).
    conv = {}
    for method in ("linear", "lower", "midpoint"):
        hv = -roll.quantile(lo, interpolation=method).shift(1)[test.index]
        conv[method] = int((test < -hv).sum())
    return {"q": q, "start": f"{test.index[0].date()}", "end": f"{test.index[-1].date()}", "n": n, "window": window,
            "models": out, "historical_by_interpolation": conv}


def mean_beyond(z: pd.Series, k: float) -> dict:
    """Average size of the days beyond kσ (in σ): both sides, losses only and gains only. Normal value for comparison."""
    both, losses, gains = z.abs()[z.abs() > k], -z[z < -k], z[z > k]
    return {"k": k, "n": len(both), "mean": float(both.mean()) if len(both) else None,
            "n_losses": len(losses), "mean_losses": float(losses.mean()) if len(losses) else None,
            "n_gains": len(gains), "mean_gains": float(gains.mean()) if len(gains) else None,
            "normal": float(stats.norm.pdf(k) / stats.norm.sf(k))}


# ---- all results, and saving them -------------------------------------------------------------------------------------
EVENT_DAYS = ["2004-05-17", "2009-05-18", "2020-03-23", "2024-06-04"]


def compute_results(px: pd.Series, spx: pd.Series | None = None, quick: bool = False) -> dict:
    """Every number that the video uses, from the same functions that the notebook shows step by step.

    quick=True skips the slow parts (the VaR backtest, the bootstrap and the large simulations). Use it for tests.
    """
    r = log_returns(px)
    z = zscores(r)
    days = [d for d in EVENT_DAYS if pd.Timestamp(d) in r.index]
    span = (r.index[-1] - r.index[0]).days / 365.25
    res = {"meta": {**source_meta(px), "span_years": span, **CONVENTIONS, "garch": "GARCH(1,1), constant mean, Student t",
                    "mode": "quick" if quick else "full"}}
    res["moments"] = moments(r)
    res["calendar_years"] = calendar_years(px) if px.index[0].year <= 1995 else None
    res["sigma_odds"] = sigma_odds()
    res["tail_counts"] = tail_counts(z)
    res["extreme_days"] = extreme_days(r, z, top=int((z.abs() > 5).sum()))      # every day beyond ±5σ
    res["inside_1sigma_pct"] = float((z.abs() < 1).mean() * 100)
    res["autocorrelation_lag1"] = autocorrelations(r)
    res["acf_curve"] = acf_curve(r)
    res["one_day"] = one_day(r)
    vol = rolling_vol(r)
    res["rolling_vol_21d"] = {"min_pct": float(vol.min()), "max_pct": float(vol.max()), "median_pct": float(vol.median())}
    res["rescaled_kurtosis_21d"] = rescaled_kurtosis(r)
    res["shuffle_rescaled_kurtosis"] = shuffle_test(r, n_perm=100 if quick else 1000)
    mix = fit_two_normals(r)
    ms = mixture_stats(mix["w_calm"], mix["sd_calm"], mix["sd_storm"])
    res["mixture"] = {**mix, **ms, "share_of_excess_kurtosis": ms["excess_kurtosis"] / res["moments"]["excess_kurtosis"]}
    g = fit_garch(r, "t")
    resid = g.std_resid.dropna()
    res["garch_t"] = {"params": garch_params(g), "resid_excess_kurtosis": float(stats.kurtosis(resid)),
                      "ljung_box_resid": ljung_box(resid), "ljung_box_resid_sq": ljung_box(resid**2),
                      "resid_hill_top2.5pct": {"losses": hill(-resid.values, int(0.025 * len(resid))),
                                               "gains": hill(resid.values, int(0.025 * len(resid)))}}
    res["reclassify_5sigma"] = reclassify(z, g.std_resid, 5.0)
    nu = garch_params(g)["nu"]
    res["t_benchmark"] = {"nu": nu, "p_beyond_5": t_tail(5, nu), "expected_beyond_5": len(r) * t_tail(5, nu),
                          "p_beyond_7.5": t_tail(7.5, nu), "p_beyond_7.5_normal": normal_tail(7.5)}
    res["events"] = [{"date": d, "ret_pct": float(np.expm1(r[d]) * 100), "z_one_sigma": float(z[d]),
                      "z_garch_full_sample": float(g.std_resid[d]),
                      "z_garch_past_only": garch_z_past_only(r, d)["z"],
                      "cond_vol_pct": float(g.conditional_volatility[d])} for d in days]
    res["hill_curve"] = hill_curve(r)
    res["aggregation"] = aggregation(r)
    res["horizon_tails_3sigma"] = horizon_tails(r)
    res["shuffle_monthly_kurtosis"] = shuffle_test(r, stat=calendar_kurtosis(r.index, "ME"), n_perm=100 if quick else 1000)
    res["shuffle_weekly_kurtosis"] = shuffle_test(r, stat=calendar_kurtosis(r.index, "W-FRI"), n_perm=100 if quick else 1000)
    ks = (50, 100, 200, 400)
    res["hill"] = {side: {str(k): (hill(-r.values if side == "losses" else r.values, k) if quick
                                   else hill_bootstrap(r, k, side)) for k in ks} for side in ("losses", "gains")}
    res["hill_range_k100_400"] = {side: {"min": min(v), "max": max(v)} for side, v in
                                  (("losses", [hill(-r.values, k) for k in range(100, 401)]),
                                   ("gains", [hill(r.values, k) for k in range(100, 401)]))}
    sh = max_to_sum(r.values)
    res["max_to_sum_p4"] = {"nifty": float(sh[-1]), "normal": max_to_sum_normal(len(r), sims=200 if quick else 5000)}
    res["mean_beyond"] = [mean_beyond(z, k) for k in (2, 3, 4, 5)]
    res["var_in_sample"] = [var_in_sample(r, q) for q in (0.99, 0.999)]
    res["var_backtest"] = None if quick else [var_backtest(r, q) for q in (0.99, 0.999)]
    if spx is not None:
        rs = log_returns(spx)
        same = rs[r.index[0]: r.index[-1]]
        res["spx"] = {"meta": source_meta(spx), "moments": moments(rs), "max_to_sum_p4": float(max_to_sum(rs.values)[-1]),
                      "one_day": one_day(rs),
                      "hill": {side: {str(k): hill(-rs.values if side == "losses" else rs.values, k) for k in ks}
                               for side in ("losses", "gains")},
                      "same_window": {"start": f"{same.index[0].date()}", "end": f"{same.index[-1].date()}",
                                      "excess_kurtosis": float(stats.kurtosis(same)),
                                      "hill": {side: {str(k): hill(-same.values if side == "losses" else same.values, k)
                                                      for k in ks} for side in ("losses", "gains")}}}
    return res


def closes_sha256(px: pd.Series) -> str:
    """SHA-256 of the closes themselves (one "YYYY-MM-DD,close" line per day, 4 decimals). Two files with the same
    closes in the window give the same hash, whatever their layout."""
    text = "".join(f"{d:%Y-%m-%d},{v:.4f}\n" for d, v in px.items())
    return hashlib.sha256(text.encode()).hexdigest()


def source_meta(px: pd.Series) -> dict:
    a = dict(px.attrs)
    # A file named by an environment variable is a local file: record the variable, not the local name.
    file = {"csv": "the file in NIFTY_CSV or SPX_CSV"}.get(a.get("source"), a.get("file"))
    return {"index": a.get("index", px.name), "source": a.get("source", "unknown"), "file": file,
            "sha256": closes_sha256(px), "file_sha256": a.get("file_sha256"), "start": f"{px.index[0].date()}",
            "end": f"{px.index[-1].date()}", "closes": len(px), "returns": len(px) - 1,
            "first_return": f"{px.index[1].date()}"}


def clean(o):
    """numpy numbers to Python numbers; NaN and ±inf to None. Strict JSON has no NaN."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(o) else None
    return o


def save_results(results: dict, folder: str | Path = "results") -> Path:
    """Write a routine run: results/<source>_run.json (or <source>_quick.json). It never writes the published file."""
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    src = results["meta"]["source"]
    tag = "quick" if results["meta"].get("mode") == "quick" else "run"
    path = folder / f"{src}_{tag}.json"
    path.write_text(json.dumps(clean(results), indent=1, allow_nan=False) + "\n")
    return path


# ---- comparing two results files --------------------------------------------------------------------------------------
# Fitted values (optimiser output) can move in the last digits between library versions. They get a looser relative
# tolerance. Counts, dates, seeds and identifiers must agree exactly. Iteration counts are diagnostics only.
FITTED = ("garch", "mixture", "ljung", "z_garch", "events", "kupiec", "christoffersen", "t_benchmark", "half_life",
          "persistence", "loglik", "hill", "reclassify")
DIAGNOSTIC = ("iterations",)


def _tol(path: str) -> float | None:
    if any(path.endswith(d) for d in DIAGNOSTIC):
        return None
    return 1e-4 if any(f in path for f in FITTED) else 1e-9


def compare(a, b, path: str = "") -> list[str]:
    """Every difference between two results trees: missing keys, list lengths, and values (field-specific tolerance)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'new' if k in a else 'reference'}")
            else:
                out += compare(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: {len(a)} items vs {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in compare(x, y, f"{path}[{i}]")]
    tol = _tol(path)
    if tol is None:
        return []
    if isinstance(a, bool) or isinstance(b, bool) or isinstance(a, int) and isinstance(b, int):
        return [] if a == b else [f"{path}: {a!r} vs {b!r}"]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return [] if math.isclose(a, b, rel_tol=tol, abs_tol=tol) else [f"{path}: {a!r} vs {b!r}"]
    return [] if a == b else [f"{path}: {a!r} vs {b!r}"]


# ---- publishing (the channel only) ----------------------------------------------------------------------------------
REQUIRED = ("acf_curve", "one_day", "hill_curve", "calendar_years", "tail_counts", "extreme_days", "shuffle_rescaled_kurtosis", "mixture", "garch_t",
            "reclassify_5sigma", "events", "aggregation", "horizon_tails_3sigma", "shuffle_monthly_kurtosis", "hill",
            "max_to_sum_p4", "var_in_sample", "var_backtest", "spx")


def check_candidate(res: dict, manifest: dict) -> list[str]:
    """Reasons why a results tree must not be published. An empty list means it can be published."""
    bad = []
    m = res["meta"]
    if m.get("mode") != "full":
        bad.append("not a full run")
    if m.get("source") != "nse":
        bad.append(f"Nifty source is {m.get('source')!r}, not the NSE file")
    want = manifest["nifty"]
    for key in ("sha256", "start", "end", "closes"):
        if m.get(key) != want[key]:
            bad.append(f"Nifty {key}: {m.get(key)!r}, manifest {want[key]!r}")
    spx = (res.get("spx") or {}).get("meta", {})
    for key in ("sha256", "start", "end", "closes"):
        if spx.get(key) != manifest["spx"][key]:
            bad.append(f"S&P 500 {key}: {spx.get(key)!r}, manifest {manifest['spx'][key]!r}")
    for key in REQUIRED:
        if res.get(key) in (None, [], {}):
            bad.append(f"section {key} is empty")
    if not res.get("mixture", {}).get("converged"):
        bad.append("the EM fit did not converge")

    # clean() turns NaN and ±inf into None, so a None is a missing or non-finite value. No published field is None.
    def nonfinite(o, path=""):
        if isinstance(o, dict):
            return [x for k, v in o.items() for x in nonfinite(v, f"{path}/{k}")]
        if isinstance(o, (list, tuple)):
            return [x for i, v in enumerate(o) for x in nonfinite(v, f"{path}[{i}]")]
        if o is None:
            return [path]
        if isinstance(o, numbers.Real) and not isinstance(o, bool) and not math.isfinite(float(o)):
            return [path]
        return []
    bad += [f"missing or not finite: {p}" for p in nonfinite(res)]
    return bad


def publish(folder: str | Path = "results", yes: bool = False) -> int:
    """Compute a full run on the approved inputs, write results/candidate_nse.json, show every difference from the
    published file, and replace the published file (in one atomic step) only with yes=True and no problems.

    results/inputs.json is the manifest of approved inputs (hashes, dates, counts). Change it by hand, on purpose,
    when the channel approves new data.
    """
    import os
    from nifty_data import load_nifty_closes, load_spx_closes
    folder = Path(folder)
    manifest = json.loads((folder / "inputs.json").read_text())
    pub = folder / "published_nse.json"
    reference = json.loads(pub.read_text()) if pub.exists() else None      # read before anything is written
    raw = compute_results(load_nifty_closes(), load_spx_closes())
    res = clean(raw)
    cand = folder / "candidate_nse.json"
    cand.write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    print("wrote", cand)
    bad = check_candidate(res, manifest)
    bad += [b for b in check_candidate(raw, manifest) if b not in bad]       # the raw tree, before clean()
    for b in bad:
        print("BLOCKED:", b)
    diff = compare(res, reference) if reference else ["no published file yet"]
    print(f"{len(diff)} differences from {pub.name}:")
    for d in diff:
        print("  ", d)
    if bad:
        return 1
    if not yes:
        print("Not published. Read the differences, then run again with --yes.")
        return 0
    tmp = folder / ".published_nse.json.tmp"
    tmp.write_text(cand.read_text())
    os.replace(tmp, pub)
    print("published", pub)
    return 0


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] != ["publish"]:
        sys.exit("usage: python fat_tails.py publish [--yes]")
    sys.exit(publish(yes="--yes" in sys.argv))
