"""One part of the method less, everything else as in benchmark.py.

    python ablations.py ETTm1 96 --weights .../weights --out ../results/ablations.jsonl

start        no training: principal directions weighted with the sensitivity of the forecaster
plain        the training starts from the principal directions of the best reconstruction instead
correction   no correction of the forecast in the cloud; what a sensor knows from before the window can only enter through the surrogate window
width        no header: the same width of the cells for every window
units        no difference between busy and quiet hours of the week
budget       trained for packets of 88 bits only, not for random budgets
frozen       the forecaster is not frozen, it is trained together with the code (always the last one, as it changes the forecaster)
"""
import argparse

import torch

import packet as P
from benchmark import Task, options, write


def main():
    parser = options(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument('--budgets', type=int, nargs='+', default=[32, 88, 128])
    parser.add_argument('--without', nargs='+', default=['start', 'plain', 'correction', 'width', 'units', 'budget', 'frozen'])
    a = parser.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_flush_denormal(True)
    task = Task(a.data, a.H, a.forecaster, a.weights, whole_test=a.whole_test)
    s, widths, header = task.sensors, P.WIDTHS, P.HEADER
    aim, ease = s.aim, s.ease
    for what in a.without:
        P.WIDTHS, P.HEADER = ((1.,), 0) if what == 'width' else (widths, header)
        s.aim, s.ease = (aim[: s.n_train].square().mean(0).sqrt().expand_as(aim), torch.ones_like(ease)) if what == 'units' else (aim, ease)
        changes = dict(start=dict(steps=0), plain=dict(metric=(torch.eye(task.L).double(), float(task.L))), correction=dict(correction=False, k_slow=0), budget=dict(budgets=(88, 88)),
                       frozen=dict(frozen=False)).get(what, {})
        packet, share = task.code(a.seed, **changes)
        for budget in a.budgets:
            write(a.out, data=a.data, H=a.H, forecaster=a.forecaster, seed=a.seed, without=what, budget=budget, share=share, complete={p: e.round(5).tolist() for p, e in task.complete.items()},
                  packet=task.test(packet, budget))


if __name__ == '__main__':
    main()
