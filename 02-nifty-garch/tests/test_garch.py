"""Tests for the replay. Most need no market data:  python -m pytest tests"""
import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import garch_tools as ft  # noqa: E402
import replay as rp  # noqa: E402


def synthetic_returns(n=1800, seed=7):
    """Percent returns from a known GARCH(1,1) with t shocks, on business days from 2000."""
    rng = np.random.default_rng(seed)
    mu, w, a, b, nu = 0.05, 0.05, 0.08, 0.9, 6.0
    z = rng.standard_t(nu, n) * math.sqrt((nu - 2) / nu)
    h, out = w / (1 - a - b), []
    for x in z:
        e = math.sqrt(h) * x
        out.append(mu + e)
        h = w + a * e * e + b * h
    return pd.Series(out, index=pd.bdate_range("2000-01-03", periods=n), name="r")


@pytest.mark.parametrize("nu", [4.5, 6.67, 30.0])
@pytest.mark.parametrize("p", [0.01, 0.001])
def test_expected_shortfall_matches_numerical_integration(nu, p):
    k = math.sqrt((nu - 2) / nu)
    d = stats.t(nu, scale=k)                       # unit-variance t
    q = d.ppf(p)
    es = integrate.quad(lambda z: z * d.pdf(z), -math.inf, q)[0] / p
    assert math.isclose(-rp.es_mult(nu, p), es, rel_tol=1e-7)


def test_adjacent_pairs_matches_a_full_count():
    n, k = 12, 3
    with_pair = sum(any(b - a == 1 for a, b in zip(c, c[1:])) for c in combinations(range(n), k))
    hits = np.zeros(n, bool)
    hits[[0, 1, 5]] = True
    res = ft.adjacent_pairs(hits)
    assert res["pairs"] == 1
    assert math.isclose(res["p_at_least_one_pair_random"], with_pair / math.comb(n, k))


def test_replay_uses_only_the_past():
    r = synthetic_returns()
    first = rp.replay(r, "t", first_year=2006)
    later = r.copy()
    later[later.index >= "2006-06-01"] *= 3       # change the future only
    second = rp.replay(later, "t", first_year=2006)
    before = first.index < "2006-06-01"
    pd.testing.assert_frame_equal(first[before], second[before])
    # the forecast for 1 June uses the returns up to 31 May, so it is the same too
    assert first.loc["2006-06-01", "sigma"] == second.loc["2006-06-01", "sigma"]
    assert first.loc["2006-06-02", "sigma"] != second.loc["2006-06-02", "sigma"]


def test_replay_variance_update_is_the_garch_recursion():
    t = rp.replay(synthetic_returns(), "t", first_year=2006)
    a, b = t.iloc[0], t.iloc[1]
    assert math.isclose(b.sigma ** 2, a.omega + a.alpha * (a.log_return - a.mu) ** 2 + a.beta * a.sigma ** 2)
    k = math.sqrt((a.nu - 2) / a.nu)
    assert math.isclose(stats.t.cdf((a["0.001"] - a.mu) / a.sigma / k, a.nu), 0.001)
    assert math.isclose(stats.norm.cdf((a["swap0.001"] - a.mu) / a.sigma), 0.001)


def test_compare_finds_differences():
    a = {"x": 1.0, "n": 8, "dates": ["2004-05-14"], "ok": True}
    assert rp.compare(a, json.loads(json.dumps(a))) == []
    assert rp.compare(a, {**a, "x": 1.0 + 1e-6}) == []
    assert rp.compare(a, {**a, "x": 1.0 + 1e-6}, rel=0)
    assert rp.compare(a, {**a, "n": 9}) and rp.compare(a, {**a, "dates": []}) and rp.compare(a, {**a, "ok": False})
    assert rp.compare(a, {"x": 1.0}) == ["/dates: only in one file", "/n: only in one file", "/ok: only in one file"]


def test_a_run_outside_the_video_folder_writes_a_run_file(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "video_data", lambda: None)
    monkeypatch.setattr(rp, "HERE", tmp_path)
    (tmp_path / "results").mkdir()
    path = rp.write({"a": 1.0}, "replay")
    assert path == tmp_path / "results" / "replay_run.json"


@pytest.mark.skipif(not (HERE / "nifty50.csv").exists(), reason="needs nifty50.csv (see README)")
def test_video_numbers_on_the_nse_closes():
    r, old = rp.inputs(strict=True)
    sc = rp.scores(rp.replay(r, "normal"), rp.replay(r, "t"), old)   # also checks the dates against video 01
    s = sc["0.001"]
    assert (s["sessions"], s["garch_normal"]["misses"], s["normal_on_t_path"]["misses"], s["garch_t"]["misses"]) == (6586, 34, 35, 8)
    assert s["garch_t"]["dates"][1:3] == ["2004-05-14", "2004-05-17"] and s["garch_t"]["pairs"] == 1
