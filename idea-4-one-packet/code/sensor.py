"""What runs on one sensor, reading by reading, and the packet as it goes over the air.

    sensor = Sensor(shared tables, packet, number of the sensor, budget)
    sensor.read(x, clock)          with every reading: a few dozen multiplications, no history except for the last 96 readings
    sensor.packet() -> bytes       when a forecast is due
    unpack([bytes, ...], packet, budget) -> what the cloud reads [C, k]

The weights of the readouts have 8 bits here.  `test_packet.py` checks that this gives the same values as the arrays of `packet.py`, with which the experiments
are made, and that every bit that the experiments count is really in the packet.
"""
import numpy as np
import torch

from packet import HEADER, WIDTHS, poles, running


class Sensor:
    def __init__(self, tables, packet, c, budget, eight_bits=True):
        """tables: usual [week, C], ease [week, C] (square root of the relative typical deviation), size [S] of the states, day, start [n_poles, C]: states at the
        beginning (from the archive)"""
        E = packet.E.detach().double().numpy()
        self.b = packet.bits(budget).numpy()
        used = self.b > 0                                                 # readouts without bits are not computed
        if eight_bits:
            unit = np.abs(E).max(0) / 127
            E = np.round(E / unit) * unit
        self.E, self.used, self.scale = E[:, used], used, packet.scale[c].double().numpy()
        self.weight = 4. ** (packet.gain.detach().double().numpy() - float(packet.gain.detach().max()))
        self.order, self.kappa, self.budget = packet.order(budget), packet.kappa, budget
        self.a, _ = poles(tables['day'])
        self.s = np.array(tables['start'][:, c], dtype=complex)
        self.usual, self.ease, self.size = tables['usual'][:, c], tables['ease'][:, c], tables['size']
        L = packet.D.shape[1]
        self.last, self.units, self.at = np.zeros(L), np.ones(L), 0      # ring buffer: the last L deviations and their units

    def read(self, x, clock):
        when = clock % len(self.usual)
        z = x - self.usual[when]
        self.s = self.a * self.s + (1 - np.abs(self.a)) * z
        self.last[self.at], self.units[self.at], self.at = z, self.ease[when], (self.at + 1) % len(self.last)

    def latents(self):
        z, unit = np.roll(self.last, -self.at), np.roll(self.units, -self.at)
        level = z.mean()
        rest = self.s - level * (1 - np.abs(self.a)) / (1 - self.a)
        state = np.concatenate([[r.real] if a.imag == 0 else [r.real, r.imag] for r, a in zip(rest, self.a)])
        v = np.zeros(len(self.used))
        v[self.used] = np.concatenate([(z - level) / unit, state / self.size]) @ self.E
        v[0] += level
        return v / self.scale

    def packet(self):
        v, n, error, cells = self.latents(), 2. ** self.b, [], []
        for w in WIDTHS:
            u = v / w
            i = np.clip(np.floor((u / np.sqrt(self.kappa ** 2 + u ** 2) + 1) / 2 * n), 0, n - 1)
            p = (2 * i + 1) / n - 1
            cells.append(i.astype(int))
            error.append((self.weight * (w * (1 - 1 / n ** 2) * self.kappa * p / np.sqrt(1 - p ** 2) - v) ** 2).sum())
        width = int(np.argmin(error))
        return pack(width, cells[width], self.b.astype(int), self.order)


def pack(width, cells, b, order):
    """header, then one bit after the other in the order of their use, the first bit of a latent is its most significant one"""
    bits, sent = [width >> j & 1 for j in reversed(range(HEADER))], [0] * len(b)
    for k in order:
        sent[k] += 1
        bits.append(int(cells[k]) >> (int(b[k]) - sent[k]) & 1)
    return np.packbits(bits).tobytes()


def unpack(packets, packet, budget):
    """-> what the cloud reads [C, k].  A budget below the length of the packets reads only their first bits"""
    order, k = packet.order(budget), len(packet.gain)
    cells, width = np.zeros((len(packets), k)), np.zeros((len(packets), 1), int)
    for c, data in enumerate(packets):
        bits = np.unpackbits(np.frombuffer(data, 'uint8'))[:budget]
        for j in range(HEADER):
            width[c] = 2 * width[c] + bits[j]
        for i, bit in zip(order, bits[HEADER:]):
            cells[c, i] = 2 * cells[c, i] + bit
    return packet.received(torch.from_numpy(width), torch.from_numpy(cells).float(), packet.bits(budget))


def tables(sensors, clock, upto):
    """what a sensor needs, and its running states after the first `upto` steps of the recorded data"""
    week = 7 * sensors.day if sensors.day > 1 else 1
    clock = np.asarray(clock)
    first = [np.flatnonzero(clock % week == w)[0] for w in range(week)]
    a, _ = poles(sensors.day)
    z = sensors.z[:upto].double().numpy()
    return dict(day=sensors.day, usual=sensors.usual[first].double().numpy(), ease=sensors.ease[first].double().numpy(), size=sensors.size,
                start=np.stack([running(z, f, sensors.n_train // 8)[-1] + 0j for f in a]))


def footprint(packet, budget, day, reading=2):
    """memory of a sensor in bytes and multiplications, per reading and per packet"""
    L, used = packet.D.shape[1], int((packet.bits(budget) > 0).sum())
    n_poles = len(poles(day)[0])
    S, week = packet.E.shape[0] - L, 7 * day if day > 1 else 1
    return dict(readouts=used, weights=used * (L + S), ring=L * reading, states=4 * S, tables=2 * week, multiplications_per_reading=2 * n_poles + 2 * (S - n_poles) * 2,
                multiplications_per_packet=used * (L + S) + 2 * L)
