"""Data loading and the usual splits.  Set TS_DATA to the folder that holds ETT-small/, weather/, electricity/, traffic/, exchange_rate/, Solar/, PEMS/."""
import os
import numpy as np
import pandas as pd

D = os.environ.get('TS_DATA', './dataset/')
PERIOD = dict(ETTh1=24, ETTh2=24, ETTm1=96, ETTm2=96, Weather=144, ECL=168, Traffic=168, Solar=144, PEMS03=288, PEMS04=288, PEMS07=288, PEMS08=288)


def load(name):
    """Raw array (time x channels) and the borders (end of training, end of validation, end of test)."""
    if name.startswith('ETT'):
        a = pd.read_csv(os.path.join(D, f'ETT-small/{name}.csv')).iloc[:, 1:].values.astype(np.float64)
        k = 4 if name.startswith('ETTm') else 1
        return a, (8640 * k, 11520 * k, 14400 * k)
    if name.startswith('PEMS'):
        a = np.load(os.path.join(D, f'PEMS/{name}.npz'), allow_pickle=False)['data'][:, :, 0].astype(np.float64)
        n = len(a)
        return a, (int(0.6 * n), int(0.8 * n), n)
    f = dict(Weather='weather/weather.csv', Exchange='exchange_rate/exchange_rate.csv', ECL='electricity/electricity.csv', Traffic='traffic/traffic.csv')
    if name == 'Solar':
        a = np.loadtxt(os.path.join(D, 'Solar/solar_AL.txt'), delimiter=',').astype(np.float64)
    else:
        a = pd.read_csv(os.path.join(D, f[name])).iloc[:, 1:].values.astype(np.float64)
    n = len(a)
    return a, (int(n * 0.7), n - int(n * 0.2), n)


def scaled(name, cycle=False):
    """Channel-wise z-scores with training statistics; cycle=True first removes the mean profile of the training period."""
    a, (t1, t2, t3) = load(name)
    mu, sd = a[:t1].mean(0), a[:t1].std(0)
    sd[sd == 0] = 1
    z = ((a - mu) / sd).astype(np.float32)
    if cycle:
        w = PERIOD[name]
        ph = np.arange(len(z)) % w
        z = (z - np.stack([z[:t1][ph[:t1] == k].mean(0) for k in range(w)])[ph]).astype(np.float32)
    return z, (t1, t2, t3)


def level_scale(z, t1, L):
    """Standard deviation of the window mean over the training period, per channel (tau in the report)."""
    cs = np.concatenate([np.zeros((1, z.shape[1])), np.cumsum(z[:t1].astype(np.float64), 0)])
    return np.maximum(((cs[L:] - cs[:-L]) / L).std(0), 1e-3).astype(np.float32)
