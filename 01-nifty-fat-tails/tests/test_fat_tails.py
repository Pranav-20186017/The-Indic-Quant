"""Tests for the loader and the statistics. They need no market data:  python -m pytest tests"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fat_tails as ft  # noqa: E402
from nifty_data import read_closes  # noqa: E402


def write(tmp_path, text):
    p = tmp_path / "x.csv"
    p.write_text(text)
    return p


# ---- loader -----------------------------------------------------------------------------------------------------------
def test_thousands_separator_is_read_not_dropped(tmp_path):
    # A dropped "1,100" would join two 10% days into one 21% day.
    s = read_closes(write(tmp_path, 'Date,Close\n2020-03-20,1000\n2020-03-23,"1,100"\n2020-03-24,1210\n'))
    assert list(s) == [1000, 1100, 1210]
    assert np.allclose(np.expm1(ft.log_returns(s)), [0.1, 0.1])


@pytest.mark.parametrize("rows, msg", [
    ("2020-03-20,1000\n2020-03-23,abc\n", "not numbers"),
    ("2020-03-20,1000\n2020-03-23,\n", "not numbers"),
    ("2020-03-20,1000\n2020-03-20,1001\n", "duplicate"),
    ("2020-03-20,1000\n2020-03-23,0\n", "zero or negative"),
    ("2020-03-20,1000\n2020-03-23,-5\n", "zero or negative"),
    ("2020-03-20,1000\nnot a date,1001\n", "not valid"),
])
def test_bad_rows_raise(tmp_path, rows, msg):
    with pytest.raises(ValueError, match=msg):
        read_closes(write(tmp_path, "Date,Close\n" + rows))


def test_nse_style_dates_and_columns(tmp_path):
    s = read_closes(write(tmp_path, 'Date ,Open,Close \n03-Nov-1995,,"1,000.50"\n06 Nov 1995,,1001\n'))
    assert s.index[0] == pd.Timestamp("1995-11-03") and s.iloc[0] == 1000.5
    assert len(s.attrs["file_sha256"]) == 64


def test_closes_hash_ignores_the_file_layout(tmp_path):
    a = read_closes(write(tmp_path, "Date,Close\n2020-03-20,1000\n2020-03-23,1100.5\n"))
    p = tmp_path / "y.csv"
    p.write_text('Date,Open,Close\n20-Mar-2020,,"1,000.00"\n23-Mar-2020,,"1,100.50"\n')
    b = read_closes(p)
    assert a.attrs["file_sha256"] != b.attrs["file_sha256"]
    assert ft.closes_sha256(a) == ft.closes_sha256(b)


def test_rows_are_sorted(tmp_path):
    s = read_closes(write(tmp_path, "Date,Close\n2020-03-24,3\n2020-03-20,1\n2020-03-23,2\n"))
    assert list(s) == [1, 2, 3]


# ---- statistics -------------------------------------------------------------------------------------------------------
def test_average_z4_agrees_with_kurtosis():
    r = pd.Series(np.random.default_rng(0).standard_t(4, 5000))
    m = ft.moments(r)
    pop = (r - r.mean()) / r.std(ddof=0)
    assert math.isclose(m["average_z4"], float((pop**4).mean()), rel_tol=1e-9)


def test_em_recovers_a_known_mixture():
    rng = np.random.default_rng(2)
    n = 7623
    calm = rng.random(n) < 0.82
    x = np.where(calm, 0.0092, 0.0269) * rng.standard_normal(n)
    fit = ft.fit_two_normals(x)
    assert fit["converged"]
    assert abs(fit["w_calm"] - 0.82) < 0.03
    assert abs(fit["sd_calm"] - 0.0092) < 0.0005 and abs(fit["sd_storm"] - 0.0269) < 0.0015


def test_mixture_kurtosis_formula():
    w, s1, s2 = 0.8, 1.0, 3.0
    rng = np.random.default_rng(3)
    x = np.where(rng.random(2_000_000) < w, s1, s2) * rng.standard_normal(2_000_000)
    assert abs(ft.mixture_stats(w, s1, s2)["excess_kurtosis"] - stats.kurtosis(x)) < 0.1


def test_hill_on_a_pareto_tail():
    x = np.random.default_rng(4).pareto(3.0, 200_000) + 1      # tail exponent 3
    assert abs(ft.hill(x, 2000) - 3.0) < 0.15


def test_block_sums_drop_the_last_incomplete_block():
    assert list(ft.block_sums(np.arange(10.0), 3)) == [3.0, 12.0, 21.0]


def test_kupiec_and_christoffersen():
    even = np.zeros(10_000, bool)
    even[::100] = True                                          # exactly 1%
    assert ft.kupiec(even, 0.99) > 0.99
    iid = np.random.default_rng(8).random(10_000) < 0.01        # 1%, independent days
    assert ft.christoffersen(iid) > 0.05
    clustered = np.zeros(10_000, bool)
    clustered[:100] = True                                      # 1%, all in one run
    assert ft.christoffersen(clustered) < 1e-6


def test_ljung_box_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.stats.diagnostic")
    x = np.random.default_rng(5).standard_normal(3000)
    ours = [t["Q"] for t in ft.ljung_box(x, (5, 10))]
    theirs = sm.acorr_ljungbox(x, lags=[5, 10], return_df=True)["lb_stat"].tolist()
    assert np.allclose(ours, theirs)


def test_shuffle_test_p_value_floor():
    r = np.random.default_rng(6).standard_normal(500)
    out = ft.shuffle_test(r, stat=lambda a: -1e9 if a is r else 0.0, n_perm=99)   # real is below every shuffle
    assert out["p_lower"] == pytest.approx(1 / 100)


# ---- results files ----------------------------------------------------------------------------------------------------
def test_results_json_has_no_nan(tmp_path):
    z = pd.Series(np.random.default_rng(7).standard_normal(1000))
    empty = ft.mean_beyond(z, 6)                                # no day beyond 6σ
    assert empty["mean"] is None
    res = {"meta": {"source": "yahoo"}, "x": float("nan"), "y": np.float64(np.inf), "t": empty}
    path = ft.save_results(res, tmp_path)
    assert path.name == "yahoo_run.json"
    back = json.loads(path.read_text())
    assert back["x"] is None and back["y"] is None


def test_a_routine_run_never_writes_the_published_file(tmp_path):
    (tmp_path / "published_nse.json").write_text("{}")
    for mode, name in (("full", "nse_run.json"), ("quick", "nse_quick.json")):
        assert ft.save_results({"meta": {"source": "nse", "mode": mode}}, tmp_path).name == name
    assert (tmp_path / "published_nse.json").read_text() == "{}"


def test_publish_guard_blocks_bad_candidates():
    manifest = {"nifty": {"sha256": "a", "start": "s", "end": "e", "closes": 3},
                "spx": {"sha256": "b", "start": "s", "end": "e", "closes": 3}}
    good_meta = {"mode": "full", "source": "nse", "sha256": "a", "start": "s", "end": "e", "closes": 3}
    res = {k: {"x": 1} for k in ft.REQUIRED}
    res["mixture"] = {"converged": True}
    res["spx"] = {"meta": {"sha256": "b", "start": "s", "end": "e", "closes": 3}}
    assert ft.check_candidate({**res, "meta": good_meta}, manifest) == []
    for change, why in [({"mode": "quick"}, "full"), ({"source": "nse_local_copy"}, "source"),
                        ({"sha256": "other"}, "sha256"), ({"closes": 2}, "closes")]:
        bad = ft.check_candidate({**res, "meta": {**good_meta, **change}}, manifest)
        assert any(why in b for b in bad), (change, bad)
    assert ft.check_candidate({**res, "meta": good_meta, "var_backtest": None}, manifest)
    assert ft.check_candidate({**res, "meta": good_meta, "x": float("nan")}, manifest)
    # review of 2026-12-12 (second pass): clean() turns NaN into None; that must still block publishing
    cleaned = ft.clean({**res, "meta": good_meta, "moments": {"sd_daily_pct": float("nan")}})
    assert cleaned["moments"]["sd_daily_pct"] is None
    assert any("sd_daily_pct" in b for b in ft.check_candidate(cleaned, manifest))
    assert ft.check_candidate({**res, "meta": good_meta, "x": np.float64("inf")}, manifest)


# ---- review of 2026-12-12: corrected ES, forecasts that use only the past, guards -------------------------------
@pytest.mark.parametrize("mu, sigma, q", [(0.0004, 0.0142, 0.99), (0.0004, 0.0142, 0.999), (0.001, 0.08, 0.99)])
def test_normal_simple_es_matches_numerical_integration(mu, sigma, q):
    from scipy import integrate
    p = 1 - q
    cut = mu + sigma * stats.norm.ppf(p)
    val, _ = integrate.quad(lambda x: (1 - math.exp(x)) * stats.norm.pdf(x, mu, sigma), mu - 40 * sigma, cut)
    assert ft.normal_simple_es_pct(mu, sigma, q) == pytest.approx(100 * val / p, rel=1e-7)
    # the old formula (1 − e^(conditional mean log return)) is visibly wrong at high volatility
    old = -math.expm1(mu - sigma * stats.norm.pdf(stats.norm.ppf(p)) / p) * 100
    if sigma > 0.05:
        assert abs(old - 100 * val / p) > 0.01                # visible at two decimals


def _toy_returns(n=2600, seed=9):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2000-01-03", periods=n)
    h, out = 1e-4, []
    for e in rng.standard_t(6, n) * math.sqrt(4 / 6):
        x = math.sqrt(h) * e
        out.append(x)
        h = 2e-6 + 0.08 * x**2 + 0.9 * h
    return pd.Series(out, index=idx)


def test_var_backtest_uses_only_the_past():
    r = _toy_returns()
    a = ft.var_backtest(r, 0.99, start="2004-01-01", window=500)
    changed = r.copy()
    changed.iloc[-50:] *= 5                                     # change the future only
    b = ft.var_backtest(changed, 0.99, start="2004-01-01", window=500)
    cut = changed.index[-50]
    for m in a["models"]:
        early_a = [d for d in a["models"][m]["dates"] if pd.Timestamp(d) < cut]
        early_b = [d for d in b["models"][m]["dates"] if pd.Timestamp(d) < cut]
        assert early_a == early_b, m


def test_past_only_z_ignores_later_days():
    r = _toy_returns()
    d = r.index[2000]
    later = r.copy()
    later.iloc[2001:] = later.iloc[2001:] * 3
    assert ft.garch_z_past_only(r, d)["z"] == pytest.approx(ft.garch_z_past_only(later, d)["z"], rel=1e-9)


def test_fixed_parameter_garch_matches_an_explicit_recursion():
    from arch import arch_model
    r = _toy_returns(800) * 100
    params = pd.Series({"mu": 0.01, "omega": 0.02, "alpha[1]": 0.08, "beta[1]": 0.9, "nu": 6.0})
    fixed = arch_model(r, vol="GARCH", p=1, q=1, dist="t").fix(params)
    e = (r - 0.01).to_numpy()
    h = np.empty(len(e))
    h[0] = fixed.conditional_volatility.iloc[0] ** 2                 # same start value
    for t in range(1, len(e)):
        h[t] = 0.02 + 0.08 * e[t - 1] ** 2 + 0.9 * h[t - 1]
    assert np.allclose(np.sqrt(h), fixed.conditional_volatility.to_numpy(), rtol=1e-10)


def test_var_backtest_raises_on_an_empty_test_window():
    with pytest.raises(ValueError, match="no test days"):
        ft.var_backtest(_toy_returns(300), 0.99, start="2030-01-01", window=100)


def test_short_history_is_rejected(tmp_path):
    from nifty_data import _cut
    s = read_closes(write(tmp_path, "Date,Close\n2020-03-20,1000\n2020-03-23,1100\n"))
    with pytest.raises(ValueError, match="fewer than 2"):
        _cut(s, "2020-03-21", "2020-03-25")


def test_adjacent_pairs():
    h = np.zeros(6586, bool)
    h[[10, 11, 500, 900, 1500, 2500, 4000, 6000]] = True       # 8 breaches, one adjacent pair
    out = ft.adjacent_pairs(h)
    assert out["pairs"] == 1
    assert out["p_at_least_one_pair_random"] == pytest.approx(1 - math.comb(6579, 8) / math.comb(6586, 8))


def test_reclassify_counts_and_dates():
    idx = pd.bdate_range("2020-01-01", periods=5)
    z = pd.Series([6.0, -5.5, 1.0, 0.0, 2.0], index=idx)
    u = pd.Series([5.2, -3.0, 5.1, 0.0, 2.0], index=idx)
    out = ft.reclassify(z, u)
    assert (out["fixed"], out["adjusted"], out["retained"], out["dropped"], out["new"]) == (2, 2, 1, 1, 1)
    assert out["new_dates"] == [f"{idx[2]:%Y-%m-%d}"]
    with pytest.raises(ValueError):
        ft.reclassify(z, u.iloc[:4])


def test_calendar_kurtosis_matches_resample():
    r = _toy_returns(1000)
    stat = ft.calendar_kurtosis(r.index, "ME")
    assert stat(r.values) == pytest.approx(stats.kurtosis(ft.calendar_sums(r, "ME")), rel=1e-12)


# ---- the reviewed NSE series (skipped when nifty50.csv is not in this folder) -----------------------------------
NSE = Path(__file__).resolve().parents[1] / "nifty50.csv"


@pytest.mark.skipif(not NSE.exists(), reason="needs nifty50.csv from NSE Indices")
def test_reviewed_nse_series():
    from nifty_data import load_nifty_closes
    px = load_nifty_closes()
    assert ft.closes_sha256(px) == "226392d21c55151203fc036a824a1338109eb033b489819a4694c042d4f1b195"
    r = ft.log_returns(px)
    z = ft.zscores(r)
    out = ft.reclassify(z, ft.fit_garch(r, "t").std_resid)
    assert (out["n"], out["fixed"], out["adjusted"], out["retained"]) == (7623, 18, 9, 6)
    assert out["new_dates"] == ["2001-09-12", "2015-08-24", "2024-06-04"]
    assert [t["observed"] for t in ft.tail_counts(z)] == [116, 45, 18, 8]


def test_compare_finds_differences():
    assert ft.compare({"a": 1.0, "b": [1, 2]}, {"a": 1.0, "b": [1, 2]}) == []
    assert ft.compare({"a": 1.0}, {"a": 1.1}) == ["/a: 1.0 vs 1.1"]
