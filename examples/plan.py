"""Create pending runs for one comparable evaluation protocol."""

from reprolab import Tracker

with Tracker() as lab:
    for seed in (42, 123, 2026):
        for name in ("Baseline", "A1 – MAE", "A2 – InfoNCE", "A3 – Joint"):
            print(name, seed, lab.plan("Hyper-Kvasir", name, seed, 30))
