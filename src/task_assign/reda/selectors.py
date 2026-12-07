# Copyright 2025 Holder, Jaques, Mesbahi (Rainlabuw/rl-enabled-distributed-assignment)
# Licensed under the Apache License, Version 2.0 (see LICENSE in this directory).
#
# Derived from: REDASelector in src/action_selectors/action_selectors.py,
#               DecayThenFlatSchedule in src/components/epsilon_schedules.py (commit e41a70c)
# Modified for LDRP (2026-11-30):
#   - Takes a single benefit matrix (numpy) instead of a batch (EpisodeBatch)
#   - Unavailable pairs (avail=False) are set to a large negative value after adding noise
#     (the original satellite environment has no unavailable pairs, so this step is not there)
#   - Linear decay only (the original config uses linear)

import numpy as np
import scipy.optimize

BIG_NEG = -9999999.0

class DecayThenFlatSchedule():
    """ startからfinishまで直線的にTPの割合を減衰させる """

    def __init__(self, start, finish, time_length):
        self.start = float(start)
        self.finish = float(finish)
        self.time_length = max(1.0, float(time_length))
        self.delta = (self.start - self.finish) / self.time_length

    def eval(self, t):
        return max(self.finish, self.start - self.delta * t)

def alpha(benefit):
    """ 利得行列αの総和が最大になるように一括割り当て (ハンガリアン法) """
    rows, cols = scipy.optimize.linear_sum_assignment(benefit, maximize=True)
    out = np.full(benefit.shape[0], -1, dtype=np.int64)
    out[rows] = cols
    return out

def reda_select(benefit, avail, epsilon, rng, penalty=None):
    """ REDAの行動選択: 利得に雑音を足してからαをとる """

    b = np.array(benefit, dtype=np.float64)
    if epsilon > 0 and avail.any():
        avg_q = float(np.mean(np.abs(b[avail])))
        b = b + rng.normal(0.0, avg_q * epsilon * 2.0 + 1e-12, size=b.shape)
    if penalty is not None:
        b = b + penalty
    b[~avail] = BIG_NEG
    return alpha(b)