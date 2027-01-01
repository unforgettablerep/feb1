"""Frozen foundation models behind one small interface; only the median and the quantiles .1 and .9 are used.

    Model('chronos-3-mini').quantiles([context, context, ..], H)  ->  [n, 3, H]

Chronos needs chronos-forecasting 3.0; TimesFM 2.5 comes with transformers; Toto 2 needs toto-2, TiRex needs tirex-ts.  Everything runs on a CPU.
"""
import numpy as np
import torch

CHRONOS = {'chronos-3-tiny': 'amazon/chronos-3-tiny', 'chronos-3-mini': 'amazon/chronos-3-mini', 'chronos-3-small': 'amazon/chronos-3-small',
           'chronos-2': 'amazon/chronos-2', 'chronos-2-small': 'autogluon/chronos-2-small'}
OTHERS = {'timesfm-2.5': 'google/timesfm-2.5-200m-transformers', 'toto-2': 'Datadog/Toto-2.0-22m', 'tirex': 'NX-AI/TiRex'}
LEVELS = (.1, .5, .9)


class Model:
    def __init__(self, name):
        self.name = name
        if name in CHRONOS:
            from chronos import Chronos2Pipeline, Chronos3Pipeline
            self.net = (Chronos3Pipeline if '-3-' in name else Chronos2Pipeline).from_pretrained(CHRONOS[name], device_map='cpu', dtype=torch.bfloat16)
            self.levels = [float(v) for v in self.net.quantiles]
            self.run = self.chronos
        elif name == 'timesfm-2.5':
            from transformers import TimesFm2_5ModelForPrediction
            self.net, self.run = TimesFm2_5ModelForPrediction.from_pretrained(OTHERS[name], dtype=torch.bfloat16).eval(), self.timesfm
        elif name == 'toto-2':
            from toto2 import Toto2Model
            self.net = Toto2Model.from_pretrained(OTHERS[name]).eval()
            self.levels, self.run = [float(v) for v in self.net.output_head.knots], self.toto
        else:
            from tirex import load_model
            self.net = load_model(OTHERS[name], device='cpu', backend='torch').eval()
            self.levels, self.run = [float(v) for v in self.net.config.quantiles], self.tirex

    @torch.no_grad()
    def quantiles(self, contexts, H, batch=None):
        L = max(map(len, contexts))
        batch = batch or max(4, 2 ** 15 // L)                                    # small batches are fastest on a CPU: they fit into its cache
        return torch.cat([self.run(contexts[i:i + batch], H).float() for i in range(0, len(contexts), batch)]).numpy()

    def pick(self, q, dim):
        return q.index_select(dim, torch.tensor([int(np.argmin(np.abs(np.array(self.levels) - v))) for v in LEVELS]))

    def chronos(self, X, H):
        plain = dict(symmetric_averaging=False, context_upsampling=False, clip_nonnegative=False, snap_integers=False) if '-3-' in self.name else {}
        out = self.net.predict([dict(target=np.asarray(x, 'float32')) for x in X], prediction_length=H, batch_size=len(X), cross_learning=False, **plain)
        return torch.stack([self.pick(o[0].float(), 0) for o in out])

    @staticmethod
    def table(X, multiple):
        """contexts as one matrix, NaN in front of the short ones, length a multiple of the patch"""
        L = max(map(len, X)) // multiple * multiple
        m = np.full((len(X), L), np.nan, 'float32')
        for i, x in enumerate(X):
            m[i, max(0, L - len(x)):] = x[-L:]
        return torch.from_numpy(m)

    def toto(self, X, H):
        x = self.table(X, self.net.config.patch_size)
        q = self.net.forecast(dict(target=torch.nan_to_num(x)[:, None], target_mask=torch.isfinite(x)[:, None], series_ids=torch.zeros(len(x), 1, dtype=torch.long)), H)
        return self.pick(q[:, :, 0], 0).transpose(0, 1)

    def tirex(self, X, H):
        q, _ = self.net._forecast_quantiles(self.table(X, 1), H, max_accelerated_rollout_steps=-(-H // 32))
        return self.pick(q, 2).transpose(1, 2)

    def timesfm(self, X, H):
        """without the optional second pass over the mirrored series; beyond 128 steps the medians are fed back, the widths come from the head for long horizons"""
        x = self.table(X, 32)
        L, median, width = x.shape[1], [], None
        for _ in range(0, H, 128):
            seen = torch.isfinite(x)
            mean, std = torch.nan_to_num(x).sum(1, keepdim=True) / seen.sum(1, keepdim=True), torch.from_numpy(np.nanstd(x.numpy(), 1, keepdims=True)) + 1e-6
            z, missing = torch.nan_to_num((x - mean) / std), torch.cat([(~seen).float(), torch.zeros(len(x), 128)], 1)
            point, long, _ = self.net._decode_and_project(z.to(torch.bfloat16), missing.to(torch.bfloat16))
            median.append(point.float()[:, :, 5] * std + mean)
            if width is None:
                width = (long.float() - long.float()[:, :, 5:6]) * std[:, :, None]
            x = torch.cat([x, median[-1]], 1)[:, -L:]
        m = torch.cat(median, 1)[:, :H]
        return torch.stack([m + width[:, :H, 1], m, m + width[:, :H, 9]], 1)
