"""The extra numbers for the episode 02 narration: the rolling-window example, the counterfactual Monday, the
long-run level of the 2004 fit and the size of its history.

    python teaching.py

It uses the same frozen Nifty 50 window and the same GARCH replay as replay.py (annual refit, daily update). In the
channel's video folder it writes the video's data file; in any other place it writes results/teaching_run.json.
All returns are daily percent log returns.
"""
from pathlib import Path
import math
import sys

from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import replay as rp  # noqa: E402

WINDOW = 21          # one trading month, the window of Episode 01, Chapter 3
LONG = 250           # about one trading year
FRI, MON, TUE = "2004-05-14", "2004-05-17", "2004-05-18"


def rolling_forecast(r, window):
    """The sample standard deviation (ddof 1) of the `window` returns before each day: a forecast for that day."""
    return r.rolling(window).std().shift(1)


def build(r, old, path=None):
    """Every teaching number, as one dictionary. path is the GARCH-t replay (computed if not given)."""
    path = rp.replay(r, "t") if path is None else path   # the GARCH-t path: sigma for each day from earlier data only
    days = list(r.index.strftime("%Y-%m-%d"))
    i_fri = days.index(FRI)
    roll = rolling_forecast(r, WINDOW)
    roll_long = rolling_forecast(r, LONG)

    # Friday's return is in the 21-day window for the 21 sessions after Friday; it drops out on the 22nd.
    last_in, first_out = days[i_fri + WINDOW], days[i_fri + WINDOW + 1]
    seq = days[i_fri - 1: i_fri + WINDOW + 4]      # Thursday to a few days after the drop
    path_rows = [{"date": d, "rolling21": float(roll.loc[d]), "garch_t": float(path.loc[d, "sigma"]),
                  "log_return": float(r.loc[d])} for d in seq]

    fit = path.loc[FRI]
    mu, w, a, b, nu = (float(fit[k]) for k in ("mu", "omega", "alpha", "beta", "nu"))
    k = math.sqrt((nu - 2) / nu)                   # unit-variance t = standard t times k
    mon_sigma = float(path.loc[MON, "sigma"])
    # Counterfactual: Monday falls exactly as much as Friday did (the same log return).
    z_cf = (float(r.loc[FRI]) - mu) / mon_sigma
    p_cf = float(stats.t.cdf(z_cf / k, nu))
    # The chance of a 10 percent fall on Monday (simple change), from Monday's sigma: normal shape against t shape.
    ten = 100 * math.log(0.9)
    z10 = (ten - mu) / mon_sigma
    fall10 = {"log_line": ten, "z": z10, "p_normal": float(stats.norm.cdf(z10)), "p_t": float(stats.t.cdf(z10 / k, nu))}
    # The 2004 fit: the returns it used, and its long-run (unconditional) variance.
    n_fit = int((r.index.year < 2004).sum())
    long_var = w / (1 - a - b)

    out = {
        "input_hash": old["meta"]["sha256"],
        "units": "daily percent log returns; sigma in percent",
        "window": WINDOW,
        "rolling21": {d: float(roll.loc[d]) for d in (FRI, MON, TUE)},
        "rolling250": {d: float(roll_long.loc[d]) for d in (FRI, MON, TUE)},
        "garch_t": {d: float(path.loc[d, "sigma"]) for d in (FRI, MON, TUE)},
        "drop": {"friday": FRI, "last_day_in_window": last_in, "first_day_out": first_out,
                 "rolling21_last_in": float(roll.loc[last_in]), "rolling21_first_out": float(roll.loc[first_out]),
                 "garch_t_last_in": float(path.loc[last_in, "sigma"]),
                 "garch_t_first_out": float(path.loc[first_out, "sigma"])},
        # Friday, Monday and Tuesday leave the window on three ordinary sessions in a row: the cliff.
        "cliff": [{"date": d, "rolling21": float(roll.loc[d]), "garch_t": float(path.loc[d, "sigma"]),
                   "log_return": float(r.loc[d]), "leaves_window": days[days.index(d) - WINDOW - 1]}
                  for d in days[i_fri + WINDOW: i_fri + WINDOW + 4]],
        "path": path_rows,
        "counterfactual_monday": {"log_return": float(r.loc[FRI]), "sigma": mon_sigma, "z": z_cf,
                                  "p_below": p_cf, "one_in": 1 / p_cf, "line": float(path.loc[MON, "0.001"]),
                                  "breach": float(r.loc[FRI]) < float(path.loc[MON, "0.001"])},
        "monday_fall10": fall10,
        "fit_2004": {"returns_used": n_fit, "first": str(r.index[0].date()),
                     "last": str(r.index[r.index.year < 2004][-1].date()), "mu": mu, "omega": w, "alpha": a,
                     "beta": b, "nu": nu, "persistence": a + b, "long_run_variance": long_var,
                     "long_run_sigma": math.sqrt(long_var)},
        "episode01": {"excess_kurtosis": old["moments"]["excess_kurtosis"],
                      "rescaled_21d": old["rescaled_kurtosis_21d"],
                      "garch_resid": old["garch_t"]["resid_excess_kurtosis"],
                      "acf1_returns": old["autocorrelation_lag1"]["returns"],
                      "acf1_abs": old["autocorrelation_lag1"]["abs"],
                      "may17": next(e for e in old["events"] if e["date"] == MON)},
    }
    return out


def main():
    r, old = rp.inputs(strict=rp.video_data() is not None)
    out = build(r, old)
    print("wrote", rp.write(out, "teaching"))
    for key in ("rolling21", "rolling250", "garch_t", "drop", "counterfactual_monday", "monday_fall10", "fit_2004"):
        print(key, out[key])
    for row in out["path"]:
        print(row)


if __name__ == "__main__":
    main()
