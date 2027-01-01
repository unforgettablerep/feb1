"""python test_packet.py     (no data needed, some seconds; needs the t-mamba repository for the imports: environment variable TMAMBA)"""
from types import SimpleNamespace

import numpy as np
import torch

from deployment import LAST, Belief
from packet import HEADER, WIDTHS, Cloud, Sensors, begin, step_back, train
from sensor import Sensor, footprint, tables, unpack

L, H, C, DAY, T, TRAIN = 96, 24, 5, 24, 4000, 2800


def example():
    """five sensors with a daily and a weekly rhythm, slow drifts and noise; the forecaster is a fixed linear map that also looks at the neighbour"""
    rng, t = np.random.default_rng(0), np.arange(T)
    drift = np.cumsum(rng.normal(size=(T, C)), 0) * .03
    x = np.sin(2 * np.pi * (t[:, None] / DAY + np.arange(C) / C)) * (1 + .5 * (t[:, None] // DAY % 7 > 4)) + drift + .3 * rng.normal(size=(T, C))
    x = (x - x[:TRAIN].mean(0)) / x[:TRAIN].std(0)
    clock = t + 5                                                         # the recording does not begin at midnight
    sensors, torch_x = Sensors(x, clock, DAY, TRAIN), torch.from_numpy(x.astype('float32'))
    torch.manual_seed(0)
    a, b = torch.randn(H, L) * .03, torch.randn(H, L) * .01

    def forecaster(w, _):
        level = w.mean(1, keepdim=True)
        return level + torch.einsum('hl,blc->bhc', a, torch.tanh(w - level)) + torch.einsum('hl,blc->bhc', b, (w - level).roll(1, -1))
    cloud = Cloud(forecaster, sensors, clock, H)
    windows = lambda s: torch_x[torch.as_tensor(s)[:, None] + torch.arange(L)]
    targets = lambda s: torch_x[torch.as_tensor(s)[:, None] + L + torch.arange(H)]
    starts = np.arange(300, TRAIN - L - H)
    torch.manual_seed(0)
    packet = begin(cloud, windows, starts, np.random.default_rng(0), k=24, k_slow=6)
    return x, clock, sensors, cloud, windows, targets, starts, packet


def main():
    torch.set_num_threads(1)
    x, clock, sensors, cloud, windows, targets, starts, packet = example()
    first = np.arange(3000, 3600, 37)

    # every bit that the experiments count is in the packet, and there are no others
    for budget in (16, 32, 88, 150):
        b = packet.bits(budget)
        assert b.sum() + HEADER == budget and len(packet.order(budget)) == budget - HEADER
        assert torch.equal(torch.bincount(torch.tensor(packet.order(budget)), minlength=len(b)).float(), b)
    assert packet.order(150)[: 88 - HEADER] == packet.order(88)           # the order does not depend on the budget
    assert torch.equal(packet.bits(torch.tensor([16, 88])), torch.stack([packet.bits(16), packet.bits(88)]))

    # a sensor that works reading by reading sends the same as the arrays, in exactly 11 bytes
    shared, begin_at, s = tables(sensors, clock, 2900), 2900, 3000
    for c in range(C):
        device = Sensor(shared, packet, c, 88, eight_bits=False)
        for t in range(begin_at, s + L):
            device.read(x[t, c], clock[t])
        v = packet.latents(*sensors.read([s]))[0, c].detach()
        used = packet.bits(88) > 0
        assert np.allclose(device.latents()[used.numpy()], v[used].numpy(), atol=2e-3), c
        data = device.packet()
        assert len(data) == 11
        assert torch.allclose(unpack([data], packet, 88)[0], packet.send(v[None, None], 88)[0, 0].detach(), atol=1e-4)

    # a packet may be cut anywhere: its first 32 bits are a packet of 32 bits with the same width
    v = packet.latents(*sensors.read(first)).detach()
    b, few = packet.bits(88), packet.bits(32)
    width, cells = packet.rounded(v, b)
    assert torch.equal(torch.floor(cells / 2 ** (b - few))[..., few > 0], packet.cell(v / torch.tensor(WIDTHS)[width], few)[..., few > 0])

    # nothing that comes after the window gets into the packet, and nothing after the training part into the tables
    last, other = int(first[3]) + L, x.copy()
    other[last:] = 1e3 * np.random.default_rng(1).normal(size=other[last:].shape)
    changed = Sensors(other, clock, DAY, TRAIN)
    assert torch.equal(packet.latents(*changed.read(first[:4])), packet.latents(*sensors.read(first[:4])))
    assert torch.equal(changed.usual, sensors.usual) and torch.equal(changed.aim, sensors.aim)

    # more bits, smaller error; and nothing is clipped, however far out a value is
    v = torch.randn(200, 1, v.shape[-1])
    weight = 4. ** (packet.gain - packet.gain.max()).detach()
    error = [float((weight * (packet.send(v, B).detach() - v) ** 2).sum(-1).mean()) for B in (8, 16, 32, 64, 128, 250)]
    assert all(a > b for a, b in zip(error, error[1:])) and error[-1] < .01 * error[0]
    far = packet.send(1e3 * v, 250)
    assert float((far - 1e3 * v)[..., 0].abs().median() / 1e3) < .5

    # a shift of all readings shifts the surrogate window and the forecast, nothing else
    q = packet.send(packet.latents(*sensors.read(first)), 88).detach()
    with torch.no_grad():
        packet.G.normal_(0, .1)
        moved = q.clone()
        moved[..., 0] += 2 / packet.scale[:, 0]
        one, two = cloud.forecast(packet, first, 88, q), cloud.forecast(packet, first, 88, moved)
        packet.G.zero_()
    assert torch.allclose(two - one, torch.full_like(one, 2.), atol=1e-3)

    # the gradient of the bits points the right way, and the training helps
    def error_at(budget):
        with torch.no_grad():
            return float((cloud.forecast(packet, first, budget) - targets(first)).abs().mean())
    budget = torch.full((len(first),), 24)
    loss = (cloud.forecast(packet, first, budget) - windows(first).mean(1, keepdim=True)).square().mean()
    loss.backward()
    assert packet.gain.grad.abs().sum() > 0 and abs(float(packet.gain.grad.sum())) < 1e-3 * float(packet.gain.grad.abs().sum())        # a fixed sum of bits is only moved around
    packet.zero_grad()
    before, old = error_at(32), {n: p.detach().clone() for n, p in packet.named_parameters()}
    train(packet, cloud, targets, starts, steps=200, batch=16)
    after, new = error_at(32), {n: p.detach().clone() for n, p in packet.named_parameters()}
    assert after < before, (before, after)
    share, found = step_back(packet, old, new, lambda: error_at(32))
    assert share in found and abs(error_at(32) - min(found.values())) < 1e-6

    # a packet that does not arrive: the cloud fills it better than with zeros and leaves the others alone
    task = SimpleNamespace(sensors=sensors, starts=starts, C=C)
    belief = Belief(task, packet, 88, 24, np.random.default_rng(0))
    sent = packet.send(packet.latents(*sensors.read(first)), 88).detach()
    nothing = np.zeros((len(first), C, LAST + 1), bool)
    assert torch.equal(belief.latest(first, nothing), sent)
    gone = nothing.copy()
    gone[:, 2, 0] = True
    filled = belief.latest(first, gone)
    assert torch.equal(filled[:, [0, 1, 3, 4]], sent[:, [0, 1, 3, 4]])
    weight = 4. ** (packet.gain - packet.gain.max()).detach()
    wrong = lambda q: float((weight * (q - sent)[:, 2] ** 2).sum())
    assert wrong(filled) < wrong(torch.zeros_like(sent))
    gone[:, 2, :7] = True                                                 # the last packet of this sensor is seven reports old
    late = belief.latest(first, gone)
    gone[:, 2] = True                                                     # nothing has arrived from this sensor for a very long time
    never = belief.latest(first, gone)
    assert torch.isfinite(late).all() and torch.isfinite(never).all() and wrong(filled) < wrong(late) and wrong(filled) < wrong(never)
    # the older packets make a small packet more precise
    true = packet.latents(*sensors.read(first)).detach()
    off = lambda q: float((weight * (q - true) ** 2).sum())
    belief = Belief(task, packet, 24, 24, np.random.default_rng(0))
    assert off(belief.latest(first, fuse=True)) < off(packet.send(true, 24))
    print(f'passed.  Example: error with 32 bits {before:.3f} before and {after:.3f} after the training, complete windows '
          f'{float((cloud.forecaster(windows(first), None) - targets(first)).abs().mean()):.3f}')
    print('one sensor with 88 bits:', footprint(packet, 88, DAY))


if __name__ == '__main__':
    main()
