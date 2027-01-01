"""The whole way with real bytes.  Every sensor of a data set runs `sensor.py` reading by reading through the test part and sends packets, the cloud gets these bytes
and nothing else.  The errors have to be those of benchmark.py, which works with arrays.

    python real_packets.py ETTm1 96 --weights .../weights --packets ../packets --out ../results/real_packets.jsonl
"""
import argparse
import os
import time

import numpy as np
import torch

from benchmark import Task, options, write
from sensor import Sensor, tables, unpack


def main():
    parser = options(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument('--packets', default='packets')
    parser.add_argument('--budget', type=int, default=88)
    parser.add_argument('--every', type=int, default=1, help='a forecast after every so many readings')
    a = parser.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_flush_denormal(True)
    task = Task(a.data, a.H, a.forecaster, a.weights, whole_test=True)
    packet = task.saved(os.path.join(a.packets, f'packet_{a.forecaster}_{a.data}_{a.H}_{a.seed}.pt'))
    starts, x, clock = task.parts['test'][:: a.every], task.series.x.double().numpy(), np.asarray(task.series.clock)
    shared = tables(task.sensors, clock, starts[0])
    sensors = [Sensor(shared, packet, c, a.budget) for c in range(task.C)]
    due, air, t = set((starts + task.L - 1).tolist()), {}, time.time()
    for now in range(starts[0], starts[-1] + task.L):
        for c, sensor in enumerate(sensors):
            sensor.read(x[now, c], clock[now])
        if now in due:
            air[now - task.L + 1] = [sensor.packet() for sensor in sensors]
    sizes = {len(data) for packets in air.values() for data in packets}
    assert sizes == {(a.budget + 7) // 8}, sizes
    received = lambda first: torch.stack([unpack(air[int(i)], packet, a.budget) for i in first])
    bytes_ = task.score(lambda s: task.cloud.forecast(packet, s, a.budget, received(s)), starts)
    arrays = task.score(lambda s: task.cloud.forecast(packet, s, a.budget), starts)
    whole = task.score(lambda s: task.cloud.forecaster(task.windows(s), task.cloud.clock[torch.as_tensor(s)]), starts)
    write(a.out, data=a.data, H=a.H, forecaster=a.forecaster, seed=a.seed, budget=a.budget, packets=len(air) * task.C, size=max(sizes), seconds=round(time.time() - t),
          complete=whole.round(5).tolist(), arrays=arrays.round(5).tolist(), bytes=bytes_.round(5).tolist())


if __name__ == '__main__':
    main()
