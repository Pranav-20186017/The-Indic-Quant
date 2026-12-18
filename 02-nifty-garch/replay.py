"""Forecast each close using only earlier data. Use the frozen episode 01 window.

    python replay.py

Each January, the GARCH(1,1) model is fitted again on all earlier returns. The settings stay fixed for that year. The
variance forecast is updated after each close. All returns are daily percent log returns.

In the channel's video folder, the script writes the video's data file. In any other place, it writes
results/replay_run.json, and it never changes results/published_replay.json (the numbers in the video).
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats

import garch_tools as ft
from nifty_data import load_nifty_closes

HERE = Path(__file__).resolve().parent
START, END = '1995-11-03', '2026-06-30'          # the frozen window of episode 01
LEVELS = (0.01, 0.001)
EP01 = HERE / 'results/episode01_published.json'  # the published results of episode 01: the hash of its closes and more


def video_data():
    """The video's data folder, if this folder is in the channel's video folder; else None."""
    v = HERE.parent
    return v / 'data' if (v / 'video.yaml').exists() and (v / 'data').is_dir() else None


def write(out, name):
    """Write a results dictionary as strict JSON (no NaN): to the video's data folder, or to results/<name>_run.json."""
    data = video_data()
    path = data / f'{name}.json' if data else HERE / 'results' / f'{name}_run.json'
    path.write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    return path


def inputs(strict=True):
    """Percent log returns of the frozen window, and the episode 01 results.

    strict: stop if the closes are not the closes that made the video. With strict=False, the returns carry
    attrs['same_as_video'] (True or False), and attrs['source'] from the loader."""
    old = json.loads(EP01.read_text())
    px = load_nifty_closes(START, END)
    assert px.index.is_unique and px.index.is_monotonic_increasing
    same = ft.closes_sha256(px) == old['meta']['sha256']
    if strict:
        assert same, 'these closes are not the closes of the video'
    r = ft.log_returns(px) * 100
    r.attrs = {'source': px.attrs.get('source'), 'sha256': ft.closes_sha256(px), 'same_as_video': same}
    return r, old


def replay(r, dist, first_year=2000):
    rows = []
    for year in range(first_year, r.index[-1].year + 1):
        fit = ft.fit_garch(r[r.index.year < year]/100, dist)
        p = fit.params
        mu, a, b, w = map(float, (p['mu'],p['alpha[1]'],p['beta[1]'],p['omega']))
        nu = float(p.get('nu',np.inf))
        h = float(fit.forecast(horizon=1).variance.iloc[-1,0])
        for d, actual in r[r.index.year == year].items():
            s = np.sqrt(h)
            row = dict(date=str(d.date()),mu=mu,sigma=s,log_return=actual,z=(actual-mu)/s,
                       alpha=a,beta=b,omega=w,nu=nu)
            for level in LEVELS:
                normal = stats.norm.ppf(level)
                tail = normal if dist=='normal' else stats.t.ppf(level,nu)*np.sqrt((nu-2)/nu)
                row[str(level)] = mu+s*tail
                row['swap'+str(level)] = mu+s*normal
            rows.append(row)
            h = w + a*(actual-mu)**2 + b*h
    return pd.DataFrame(rows).set_index('date')


def es_mult(nu, p):
    """Expected shortfall of a unit-variance Student t step at level p, in sigmas (positive): the mean of z below the line."""
    q = stats.t.ppf(p, nu)
    return float(stats.t.pdf(q, nu) / p * (nu + q*q) / (nu - 1) * np.sqrt((nu - 2) / nu))


def scores(n, t, old=None):
    """Misses (breaches) of three lines at each level: the normal model, the normal quantile on the t model's path
    (the swap) and the t model. With old (the episode 01 results), check the dates against its published backtest."""
    table={}
    for p in LEVELS:
        published=next(v for v in old['var_backtest'] if np.isclose(1-v['q'],p)) if old else None
        if published:
            assert len(t)==published['n']
        table[str(p)]={'sessions':len(t),'expected':len(t)*p}
        for name,line in [('garch_normal',n[str(p)]),('normal_on_t_path',t['swap'+str(p)]),('garch_t',t[str(p)])]:
            diff=t.log_return-line
            hits=diff<0
            dates=hits.index[hits].tolist()
            if published and name in published['models']:
                assert dates==published['models'][name]['dates'], (p,name,dates)
            table[str(p)][name]={'misses':len(dates),'mean_quantile_loss_pct_points':float((diff*(p-hits.astype(float))).mean()),
                                 **ft.adjacent_pairs(hits),'dates':dates}
    return table


def yearly(t):
    """Each January refit: the t model's settings and the half-life of a variance shock (in trading days)."""
    first=t.groupby(t.index.str[:4]).first()
    return {y:{'alpha':float(r_.alpha),'beta':float(r_.beta),'nu':float(r_.nu),
               'half_life_days':float(np.log(.5)/np.log(r_.alpha+r_.beta))} for y,r_ in first.iterrows()}


def beyond(t):
    """Size beyond the line: the t model's expected shortfall (mean z below its line) against the z of its real misses."""
    out={}
    for p in LEVELS:
        m=t[t.log_return<t[str(p)]]
        es=np.array([es_mult(v,p) for v in m.nu])
        out[str(p)]={'misses':len(m),'mean_miss_z':float(m.z.mean()),'mean_model_es_z':float(-es.mean()),
                     'es_line':dict(zip(m.index,map(float,m.mu-m.sigma*es)))}
    return out


def may_2004(n, t):
    """Thursday 13 to Tuesday 18 May 2004 on the t path: the variance update after each close, in its three terms."""
    events=t.loc['2004-05-13':'2004-05-18'].copy()
    events['simple_pct']=100*np.expm1(events.log_return/100)
    events['shock_term']=events.alpha*(events.log_return-events.mu)**2
    events['memory_term']=events.beta*events.sigma**2
    events['next_sigma']=np.sqrt(events.omega+events.shock_term+events.memory_term)
    events['normal_refit_0.001']=n['0.001']
    may=events.loc['2004-05-14']
    assert np.isclose(may.next_sigma,events.loc['2004-05-17','sigma'])
    for d in events.index:
        events.loc[d,'es0.001']=events.loc[d,'mu']-events.loc[d,'sigma']*es_mult(events.loc[d,'nu'],0.001)
    return events


def build(r, old, n=None, t=None, check=True):
    """Every result of the replay, as one dictionary. n and t are the normal and t paths (computed if not given).
    check: compare the breach dates with the episode 01 backtest (only valid on the video's closes)."""
    n = replay(r,'normal') if n is None else n
    t = replay(r,'t') if t is None else t
    table=scores(n,t,old if check else None)
    events=may_2004(n,t)
    may=events.loc['2004-05-14']
    return {'input_hash':old['meta']['sha256'],'first':t.index[0],'last':t.index[-1],
            'units':'Daily percent log returns unless marked simple. Signed lower cutoffs. swap uses a normal quantile on the t fit.',
            'scores':table,'replay':events.to_dict('index'),'yearly':yearly(t),'beyond':beyond(t),
            'may_quantiles':{str(p):{'normal':float(stats.norm.ppf(p)),'standard_t':float(stats.t.ppf(p,may.nu)*np.sqrt((may.nu-2)/may.nu))} for p in (0.05,0.01,0.001)}}


def compare(a, b, path='', rel=1e-4):
    """Differences between two results dictionaries (after a JSON round trip). Text, counts, dates and True/False must
    agree exactly. A float can differ by `rel` (relative), because a fit can move in the last digits between library
    versions (for example, a different scipy moves the fitted ν by about 1e-6). rel=0 asks for the same numbers to
    about 12 digits. Returns one line for each difference."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f'{path}/{k}: only in one file' for k in sorted(set(a) ^ set(b))]
        return out + [line for k in a if k in b for line in compare(a[k], b[k], f'{path}/{k}', rel)]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f'{path}: {len(a)} items against {len(b)}']
        return [line for i, (x, y) in enumerate(zip(a, b)) for line in compare(x, y, f'{path}[{i}]', rel)]
    if isinstance(a, float) and isinstance(b, float):
        return [] if np.isclose(a, b, rtol=rel, atol=1e-12) else [f'{path}: {a!r} against {b!r}']
    return [] if a == b and type(a) is type(b) else [f'{path}: {a!r} against {b!r}']


def main():
    r,old=inputs(strict=video_data() is not None)
    out=build(r,old,check=r.attrs['same_as_video'])
    print('wrote', write(out,'replay'))
    events=pd.DataFrame(out['replay'])
    print(events, out['may_quantiles'])
    table=out['scores']
    for v in table.values():
        print(v['sessions'],v['expected'])
        for k,m in v.items():
            if isinstance(m,dict):print(k,{a:b for a,b in m.items() if a!='dates'})
    print(table['0.001']['garch_t']['dates'])


if __name__=='__main__':
    main()
