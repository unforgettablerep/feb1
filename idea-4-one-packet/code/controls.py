"""Other ways to spend the same number of bits per sensor, with the same header and the same cells (except for the codebooks and pmc).  All but the last two see
the 96 readings of the window only and give a surrogate window to the same frozen forecaster.

    python controls.py ETTm1 96 --weights .../weights --out ../results/controls.jsonl

mean         segment means (PAA), as many segments as latents
dct          the first coefficients of a cosine transform
pca          principal directions of the windows: the best linear code for the reconstruction
codebook     vector quantization: patches of the window are replaced by the nearest of 2^b typical patches (k-means), a network-free version of discrete tokens
learned      the code of this folder, trained with the error of the reconstructed window instead of the error of the forecast, no correction
forecast     the code of this folder, trained with the error of the forecast, without states that reach back before the window
pmc          piecewise constant with an error bound (PMC-mean): as few pieces as the bound allows, the smallest bound whose pieces fit into the packet
direct       no network in the cloud: the sensor forecasts for itself, as well as a linear function of ALL that it knows can do it (the running states
             included), and sends the coefficients of this forecast.  Same training, same bits
everything   no packets: the cloud has the complete windows and the running states and nothing is rounded.  The same parts are trained in the same way (adjustment
             of the window, correction).  What the packets could reach at best (only with --codes everything)
mean, dct, pca: every latent that the cloud does not get is filled with its best linear estimate; bits go where they help the reconstruction most
"""
import argparse
import copy

import numpy as np
import torch

from benchmark import Task, options, write
from packet import HEADER, WIDTHS, Cloud, Packet, Sensors, begin, step_back, train


def linear(task, B, rng, k=40):
    """code with the readouts B [L, m] of the window.  Kept are the k latents that matter most for the reconstruction"""
    s, L = task.sensors, task.L
    some = rng.choice(task.starts, min(len(task.starts), max(40, 60000 // s.C)), replace=False)
    level, state = s.read(some)
    f = state[..., :L]
    X = f.reshape(-1, L).double()
    X = X.T @ X / len(X)
    B = B.double()
    inside = B.T @ X @ B
    D = torch.linalg.solve(inside + 1e-6 * inside.diagonal().mean() * torch.eye(len(inside)).double(), B.T @ X)        # window from all latents
    worth = inside.diagonal() * D.square().sum(1)
    keep = worth.argsort(descending=True)[: k - 1].sort().values
    B, D, worth = B[:, keep], D[keep], worth[keep]
    E = torch.cat([torch.zeros(L + s.S, 1).double(), torch.cat([B, torch.zeros(s.S, B.shape[1]).double()])], 1).float()
    v = state @ E
    v[..., :1] += level
    scale = (v.std(0) ** 2 + (.3 * v.std((0, 1))) ** 2).sqrt()
    worth = torch.cat([(L * level.double().var())[None], worth])
    return Packet(E, torch.cat([torch.zeros(1, L).double(), D]).float(), scale, (.5 * torch.log2(worth.clamp(min=1e-12))).float(), s.time.shape[1])


def segments(n, L):
    edge = torch.linspace(0, L, n + 1).round().long()
    return torch.stack([((torch.arange(L) >= a) & (torch.arange(L) < b)).float() / (b - a) for a, b in zip(edge, edge[1:])], 1)


def cosine(n, L):
    return torch.stack([torch.cos(np.pi * (torch.arange(L) + .5) * j / L) * (2 / L) ** .5 for j in range(1, n + 1)], 1)


class Codebook:
    """level, width and the numbers of the nearest typical patches"""

    def __init__(self, task, budget, rng, rounds=25):
        s, L = task.sensors, task.L
        self.task, self.L = task, L
        n, each, self.level_bits = {16: (1, 8, 5), 32: (3, 8, 5), 64: (6, 9, 7), 88: (8, 9, 8), 128: (13, 9, 8)}[budget]       # patches, bits per patch, bits of the level
        assert n * each + self.level_bits + HEADER <= budget
        self.edge = torch.linspace(0, L, n + 1).round().long().tolist()
        some = rng.choice(task.starts, min(len(task.starts), max(40, 60000 // s.C)), replace=False)
        level, state = s.read(some)
        f = state[..., :L]
        self.size = (f.square().mean((0, 2)) + .09 * f.square().mean()).sqrt()[:, None]                     # of every sensor
        self.spread = (level.std(0) ** 2 + .09 * level.std() ** 2).sqrt()
        f = (f / self.size).reshape(-1, L)
        f = f / self.nearest_width(f)[:, None]
        f = f[torch.from_numpy(rng.permutation(len(f))[:60000])]
        self.books = []
        for a, b in zip(self.edge, self.edge[1:]):
            x = f[:, a:b]
            book = x[: 2 ** each].clone()
            for _ in range(rounds):
                near = torch.cat([torch.cdist(p, book).argmin(1) for p in x.split(8000)])
                count = torch.bincount(near, minlength=len(book)).float()
                book = torch.where(count[:, None] > 0, torch.zeros_like(book).index_add_(0, near, x) / count[:, None].clamp(min=1), x[torch.randint(len(x), (len(book),))])
            self.books.append(book)

    @staticmethod
    def nearest_width(f):
        rms = f.square().mean(-1, keepdim=True).sqrt().clamp(min=1e-6)
        return torch.tensor(WIDTHS)[(torch.tensor(WIDTHS).log() - rms.log()).abs().argmin(-1)]

    def forecast(self, first):
        k = self.task.sensors
        level, state = k.read(first)
        f = state[..., : self.L] / self.size
        width = self.nearest_width(f)[..., None]
        u, out = (f / width).flatten(0, 1), []
        for a, b, book in zip(self.edge, self.edge[1:], self.books):
            out.append(torch.cat([book[torch.cdist(p, book).argmin(1)] for p in u[:, a:b].split(8000)]))
        f = torch.cat(out, 1).view_as(f) * width * self.size
        n, v = 2. ** self.level_bits, level / self.spread
        p = (2 * torch.floor((v / (1.7 ** 2 + v ** 2).sqrt() + 1) / 2 * n).clamp(0, n - 1) + 1) / n - 1
        level = (1 - 1 / n ** 2) * 1.7 * p / (1 - p ** 2).sqrt() * self.spread
        past = k.window(first)
        return self.task.cloud.forecaster(k.usual[past] + level.transpose(1, 2) + f.transpose(1, 2) * k.ease[past], self.task.cloud.clock[torch.as_tensor(first)])


def pieces(f, bound):
    """PMC-mean: a piece goes on as long as half the range of its values stays within the bound.  f [N, L], bound [N] -> number of the piece of every value"""
    low = high = f[:, 0]
    number, out = torch.zeros(len(f), dtype=torch.long), [torch.zeros(len(f), dtype=torch.long)]
    for t in range(1, f.shape[1]):
        a, b = torch.minimum(low, f[:, t]), torch.maximum(high, f[:, t])
        new = b - a > 2 * bound
        low, high, number = torch.where(new, f[:, t], a), torch.where(new, f[:, t], b), number + new
        out.append(number)
    return torch.stack(out, 1)


def pmc(task, first, budget, each=5):
    """every piece: its mean with `each` bits on a grid over the range of the window, and 6.6 bits for its end.  Level and width as in the codebook"""
    k = task.sensors
    level, state = k.read(first)
    f = state[..., : task.L].flatten(0, 1)
    most = max(1, int((budget - HEADER - 7) // (each + np.log2(task.L))))
    low, high = torch.zeros(len(f)), (f.amax(1) - f.amin(1)) / 2 + 1e-6
    for _ in range(12):                                                   # the smallest bound that leaves few enough pieces
        middle = (low + high) / 2
        fits = pieces(f, middle)[:, -1] < most
        low, high = torch.where(fits, low, middle), torch.where(fits, middle, high)
    number = pieces(f, high)
    total = torch.zeros(len(f), most).scatter_add_(1, number, f)
    mean = total / torch.zeros(len(f), most).scatter_add_(1, number, torch.ones_like(f)).clamp(min=1)
    unit = f.abs().amax(1, keepdim=True).clamp(min=1e-6) / 2 ** (each - 1)
    f = ((mean / unit).round() * unit).gather(1, number).view(len(first), k.C, task.L)
    spread = 4 * k.level[task.starts].std(0)[:, None]
    level = ((level / spread * 64).round() / 64).clamp(-4, 4) * spread
    past = k.window(first)
    return task.cloud.forecaster(k.usual[past] + level.transpose(1, 2) + f.transpose(1, 2) * k.ease[past], task.cloud.clock[torch.as_tensor(first)])


class Direct(Packet):
    """E [1 + L + S, k] readouts of the level and the states, D [k, H] the forecast that belongs to a latent"""

    def latents(self, level, state):
        return torch.cat([level, state], -1) @ self.E / self.scale


class DirectCloud:
    def __init__(self, task):
        self.sensors, self.H = task.sensors, task.H

    def forecast(self, packet, first, budget):
        k, future = self.sensors, torch.as_tensor(first)[:, None] + self.sensors.L + torch.arange(self.H)
        q = packet.send(packet.latents(*k.read(first)), budget)
        return k.usual[future] + ((q * packet.scale) @ packet.D).transpose(1, 2) * k.ease[future]


def direct(task, seed, k=48, steps=1000, back=(32, 88)):
    """reduced rank regression as the start, then the training of this folder"""
    s, rng, cloud = task.sensors, np.random.default_rng(seed), DirectCloud(task)
    xx, xy, n = 0, 0, 0
    for first in np.array_split(rng.choice(task.starts, min(len(task.starts), max(300, 400000 // s.C)), replace=False), 20):
        future = torch.as_tensor(first)[:, None] + s.L + torch.arange(task.H)
        x = torch.cat(s.read(first), -1).flatten(0, 1).double()
        y = ((task.targets(first) - s.usual[future]) / s.ease[future]).transpose(1, 2).flatten(0, 1).double()
        xx, xy, n = xx + x.T @ x, xy + x.T @ y, n + len(x)
    B = torch.linalg.solve(xx / n + 1e-3 * (xx / n).diagonal().mean() * torch.eye(len(xx)).double(), xy / n)
    worth, V = torch.linalg.eigh(B.T @ (xx / n) @ B)
    worth, V = worth.flip(0)[:k], V.flip(1)[:, :k]
    E = (B @ V).float()
    some = rng.choice(task.starts, min(len(task.starts), max(40, 60000 // s.C)), replace=False)
    v = torch.cat(s.read(some), -1) @ E
    scale = (v.std(0) ** 2 + (.3 * v.std((0, 1))) ** 2).sqrt()
    packet = Direct(E, V.T.float(), scale, (.5 * torch.log2(worth.clamp(min=1e-12))).float(), s.time.shape[1])
    start = {n: p.detach().clone() for n, p in packet.named_parameters()}
    train(packet, cloud, task.targets, task.starts, steps, batch=task.batch, seed=seed)
    last = {n: p.detach().clone() for n, p in packet.named_parameters()}
    step_back(packet, start, last, lambda: np.mean([task.score(lambda f: cloud.forecast(packet, f, B), 'val') / task.complete['val'] - 1 for B in back]))
    return packet, cloud


class WholeCloud(Cloud):
    """Nothing is rounded, and the part of the window that the latents leave out is there as well: before the training the forecaster gets the complete window.
    Readouts, adjustment of the window and correction are trained in the same way as for the packets"""
    start = None

    def forecast(self, packet, first, budget):
        k, first = self.sensors, torch.as_tensor(first)
        past, future = k.window(first), first[:, None] + k.L + torch.arange(self.H)
        if self.start is None:
            self.start = copy.deepcopy(packet).requires_grad_(False)
        made = lambda p: p.decode(p.latents(*k.read(first)), k.ease[past], k.time[future])
        window, correction = made(packet)
        window = k.usual[past] + k.z[past] + window - made(self.start)[0]
        if window.requires_grad:
            window.register_hook(torch.nan_to_num)
        return self.forecaster(window, self.clock[first]) + correction * k.aim[future]


def main():
    parser = options(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument('--budgets', type=int, nargs='+', default=[16, 32, 64, 88, 128])
    parser.add_argument('--codes', nargs='+', default=['mean', 'dct', 'pca', 'codebook', 'pmc', 'learned', 'forecast', 'direct'])
    a = parser.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_flush_denormal(True)
    task = Task(a.data, a.H, a.forecaster, a.weights, window_only=True, whole_test=a.whole_test)
    one, complete = torch.eye(task.L).double(), {p: e.round(5).tolist() for p, e in task.complete.items()}

    def reconstruction(packet, first, budget):
        k = task.sensors
        past = k.window(first)
        window, _ = packet.decode(packet.send(packet.latents(*k.read(first)), budget), k.ease[past], k.time[past])
        return (window - k.z[past]).abs().mean()
    for code in a.codes:
        rng = np.random.default_rng(a.seed)
        torch.manual_seed(a.seed)
        if code == 'codebook':
            results = []
            for B in a.budgets:
                books = Codebook(task, B, rng)
                results.append({p: task.score(books.forecast, p).round(5).tolist() for p in task.parts})
        elif code == 'pmc':
            results = [{p: task.score(lambda s: pmc(task, s, B), p).round(5).tolist() for p in task.parts} for B in a.budgets]
        elif code == 'direct':
            task.sensors.state = Sensors(task.series.x.numpy(), task.series.clock.numpy(), task.day, task.series.n_train).state
            packet, cloud = direct(task, a.seed)
            results = [{p: task.score(lambda s: cloud.forecast(packet, s, B), p).round(5).tolist() for p in task.parts} for B in a.budgets]
            task.sensors.state.zero_()
        elif code == 'everything':
            task.sensors.state = Sensors(task.series.x.numpy(), task.series.clock.numpy(), task.day, task.series.n_train).state
            packets, task.cloud = task.cloud, WholeCloud(task.cloud.forecaster, task.sensors, task.cloud.clock, task.H)
            packet, _ = task.code(a.seed, back=(0,))
            write(a.out, data=a.data, H=a.H, forecaster=a.forecaster, code=code, seed=a.seed, budget=16 * task.L, complete=complete, packet=task.test(packet, 0))
            task.cloud = packets
            task.sensors.state.zero_()
            continue
        else:
            if code in ('mean', 'dct'):
                packets = {B: linear(task, segments(min(39, max(2, (B - HEADER - 4) // 5)), task.L) if code == 'mean' else cosine(39, task.L), rng) for B in a.budgets}
            elif code == 'pca':
                packets = dict.fromkeys(a.budgets, begin(task.cloud, task.windows, task.starts, rng, k_slow=0, metric=(one, float(task.L))))
            elif code == 'learned':
                packets = dict.fromkeys(a.budgets, task.code(a.seed, k_slow=0, metric=(one, float(task.L)), loss=reconstruction, back=())[0])
            else:
                packets = dict.fromkeys(a.budgets, task.code(a.seed, k_slow=0)[0])
            results = [task.test(packets[B], B) for B in a.budgets]
        for B, e in zip(a.budgets, results):
            write(a.out, data=a.data, H=a.H, forecaster=a.forecaster, code=code, seed=a.seed, budget=B, complete=complete, packet=e)


if __name__ == '__main__':
    main()
