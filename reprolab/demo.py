"""Deterministic, read-only fixture. Never inserted into the research database."""

import math
import random

DEMO = "Hyper-Kvasir (demo)"
NAMES = ["Baseline", "A1 – MAE", "A2 – InfoNCE", "A3 – Joint"]


def sample():
    rows = []
    for seed in [42, 123, 2026]:
        for i, name in enumerate(NAMES):
            rng = random.Random(seed + i)
            partial = seed == 42 and i == 3
            history = []
            for e in range(1, (37 if partial else 51)):
                acc = (
                    0.887
                    + 0.021 * i
                    - (0.36 - 0.012 * i) * math.exp(-e / 11)
                    + rng.uniform(-0.008, 0.008)
                )
                history.append(
                    dict(
                        epoch=e,
                        accuracy=round(acc, 4),
                        f1=round(acc - 0.016 + rng.uniform(-0.004, 0.004), 4),
                        loss=round(
                            1.2 * math.exp(-e / 11)
                            + 0.32
                            - 0.052 * i
                            + rng.uniform(-0.018, 0.018),
                            4,
                        ),
                        gpu=[],
                    )
                )
            rows.append(
                dict(
                    name=name,
                    seed=seed,
                    epochs=50,
                    status="running" if partial else "completed",
                    id=f"demo-{seed}-{i}",
                    config={"synthetic": True},
                    fingerprint=None,
                    history=history,
                    last=history[-1],
                    sessions=[],
                    checkpoints=[],
                    project=DEMO,
                    updated=None,
                )
            )
    return rows
