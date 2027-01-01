"""Measurements from after the training data of the foundation model (Chronos-3 has seen nothing later than 15 January 2025): July 2025 to December 2026.

    python recent.py get  FOLDER [--data river ..]                    downloads
    python recent.py call chronos-3-mini FOLDER ../calls --context 8192 [--count 600]
    python compare.py ../calls chronos-3-mini_8192 ../updater.npz --data river airport river2 airport2

river, airport      stages in the Potomac basin (USGS, every 15 minutes); temperature, dew point, wind and pressure at 16 US airports (IEM, hourly)
river2, airport2    the same for the Willamette basin and for 16 airports outside the US: first evaluated when the method was final
Every series is standardized with January to June 2025.
"""
import argparse
import csv
import glob
import gzip
import io
import os
import time
import urllib.request

import numpy as np

from updater import W

H, AGES, FROM = 96, (1, 8, 24, 48, 72, 95), np.datetime64('2025-01-01T00:00')
STEPS = dict(river=(96, 728), airport=(24, 729), river2=(96, 728), airport2=(24, 729))                 # readings per day, days
ZONES = dict(EST=5, EDT=4, PST=8, PDT=7)
BASINS = dict(river='0207', river2='1709')
AIRPORTS = dict(airport='DSM ORD DEN ATL SEA BOS MIA PHX MSP DFW SLC IAH JFK SFO MCI BNA'.split(),
                airport2='EGLL LFPG EDDF LEMD EHAM LIRF ESSA EFHK RJTT VHHH WSSS YSSY NZAA SBGR FACT CYYZ'.split())
USGS = 'https://waterservices.usgs.gov/nwis/'
IEM = 'https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station={}&data=tmpf&data=dwpf&data=sknt&data=alti&year1=2025&month1=1&day1=1&year2=2026&month2=12&day2=31&tz=Etc/UTC&format=onlycomma&latlon=no&report_type=3'


def get(url, tries=4):
    for k in range(tries):
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'research-client/1.0', 'Accept-Encoding': 'gzip'}), timeout=150).read()
            return gzip.decompress(r) if r[:2] == b'\x1f\x8b' else r
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(5 * 3 ** k)


def save(url, path):
    if not os.path.exists(path):
        r = get(url)
        with open(path, 'wb') as out:
            out.write(r)


def table(text):
    L = [line.split('\t') for line in text.splitlines() if not line.startswith('#')]
    return [dict(zip(L[0], line)) for line in L[2:]]


def download(folder, name):
    os.makedirs(folder, exist_ok=True)
    if name in AIRPORTS:
        for s in AIRPORTS[name]:
            save(IEM.format(s), f'{folder}/{name}_{s}.csv')
            time.sleep(2)
        return
    basins = ','.join(f'{BASINS[name]}{i:04d}' for i in range(1, 11))
    sites = table(get(USGS + f'site/?format=rdb&huc={basins}&parameterCd=00065&hasDataTypeCd=iv&siteStatus=active&siteType=ST&seriesCatalogOutput=true&outputDataTypeCd=iv').decode())
    for s in sorted({r['site_no'] for r in sites if r.get('parm_cd') == '00065' and r['end_date'] >= '2026-12-25' and r['begin_date'] < '2024-10-01'}):
        save(USGS + f'iv/?format=rdb&sites={s}&parameterCd=00065&startDT=2025-01-01&endDT=2026-12-30', f'{folder}/{name}_{s}.rdb')


def regular(stamps, values, per_day, days):
    """one value per step, UTC; NaN where nothing was measured"""
    x = np.full(per_day * days, np.nan, 'float32')
    i = (np.array(stamps, 'datetime64[m]') - FROM).astype(int) // (1440 // per_day)
    ok = (i >= 0) & (i < len(x))
    x[i[ok]] = np.array(values, 'float32')[ok]
    return x


def number(v):
    try:
        return float(v)
    except ValueError:
        return None


def read(folder, name):
    X = []
    for path in sorted(glob.glob(f'{folder}/{name}_*')):
        if name in BASINS:
            rows = table(open(path, errors='replace').read())
            column = [c for c in rows[0] if c.endswith('_00065')] if rows else []
            if len(rows) < 50000 or not column:
                continue
            pairs = [(np.datetime64(r['datetime'].replace(' ', 'T')) + np.timedelta64(ZONES[r['tz_cd']], 'h'), number(r[column[0]])) for r in rows if r['tz_cd'] in ZONES]
            X.append(regular(*zip(*[p for p in pairs if p[1] is not None]), *STEPS[name]))
        else:
            rows = list(csv.DictReader(io.StringIO(open(path).read())))
            for v in ('tmpf', 'dwpf', 'sknt', 'alti'):
                known = [r for r in rows if number(r[v]) is not None]
                X.append(regular([r['valid'].replace(' ', 'T') for r in known], [float(r[v]) for r in known], *STEPS[name]))
    return np.stack(X, 1)


def standardized(x, per_day):
    """series with at least 95 % of the readings, gaps filled with straight lines;  first reading of July 2025"""
    x, first, i = x[:, np.isfinite(x).mean(0) > .95].copy(), 181 * per_day, np.arange(len(x))
    for c in x.T:
        c[:] = np.interp(i, i[np.isfinite(c)], c[np.isfinite(c)])
    return (x - x[:first].mean(0)) / (x[:first].std(0) + 1e-6), first


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('what', choices=('get', 'call'))
    a.add_argument('args', nargs='+')
    a.add_argument('--context', type=int, default=8192)
    a.add_argument('--count', type=int, default=600)
    a.add_argument('--data', nargs='*', default=list(STEPS))
    a = a.parse_args()
    if a.what == 'get':
        for name in a.data:
            download(a.args[0], name)
    else:
        from calls import rows_of
        from models import Model
        model, folder, out = a.args
        fm = Model(model)
        for name in a.data:
            saved = f'{folder}/{name}.npz'
            x = np.load(saved)['x'] if os.path.exists(saved) else read(folder, name)
            (x, first), rng, t = standardized(x, STEPS[name][0]), np.random.default_rng(0), time.time()
            P = np.stack([rng.integers(first, len(x) - W - H, a.count), rng.integers(0, x.shape[1], a.count)], 1)
            P = P[[x[o - 96:o + W + H, c].std() > 1e-4 for o, c in P]]              # gauges that stand still tell nothing
            rows = rows_of(fm, [x[max(0, o - max(a.context, 1024)):o, c] for o, c in P], np.stack([x[o:o + W + H, c] for o, c in P]), np.tile(AGES, (len(P), 1)), a.context)
            np.savez_compressed(f'{out}/{model}_{a.context}_{name}_test.npz', pairs=P, **rows)
            print(name, len(P), 'calls,', x.shape[1], 'series', round(time.time() - t), 's', flush=True)
