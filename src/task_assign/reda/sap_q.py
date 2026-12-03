# Copyright 2025 Holder, Jaques, Mesbahi (Rainlabuw/rl-enabled-distributed-assignment)
# Licensed under the Apache License, Version 2.0 (see LICENSE in this directory).
#
# Derived from: the TD-target part of SAPQLearner.train in src/learners/sap_q_learner.py,
#               RunningMeanStd in src/components/standarize_stream.py (commit e41a70c)
# Modified for LDRP (2026-11-30):
#   - Semi-MDP instead of one-step transitions: rewards between consecutive decisions are
#     discounted and summed (in LDRP a decision only happens when both a free agent and an
#     unassigned task exist)
#   - The discount is gamma^k per transition (k = number of steps until the next decision)
#   - RunningMeanStd rewritten in numpy so it can be updated one step at a time

import numpy as np
from .selectors import BIG_NEG, alpha

class RunningMeanStd(object):
    """ 報酬の平均と分散をを計算して正規化するためのクラス """

    def __init__(self, shape, epsilon=1e-4):
        self.mean = np.zeros(shape, dtype =np.float64)
        self.var = np.ones(shape, dtype =np.float64)
        self.count = epsilon

    def update_one(self, x): # 1ステップ分の報酬で平均と分散を更新
        x = np.asarray(x, dtype=np.float64)
        delta = x - self.mean
        tot = self.count + 1.0
        new_mean = self.mean + delta / tot
        m_2 = self.var * self.count + np.square(delta) * self.count / tot
        self.mean, self.var, self.count = new_mean, m_2 / tot, tot

    def normalize(self, x):
        return (np.asarray(x, dtype=np.float64) - self.mean) / np.sqrt(self.var + 1e-8)

def discounted_return(rewards, gamma, rew_ms=None):
    """ 割り当てが発生するまでの報酬を割り引いて合算 """

    R = 0.0
    g = 1.0
    for r in rewards:
        r = rew_ms.normalize(r) if rew_ms is not None else np.asarray(r, dtype=np.float64)
        R += g * r
        g *= gamma
    return R, g

def sap_targets(q_next_online, q_next_target, avail_next, R, disc, done, benefit_fn):
    """ SAP Q学習の目標 (TD学習のターゲット) を計算する. """

    B, n = R.shape      # B：学習に使うバッチサイズ，n：エージェント数
    target_q = np.zeros((B, n), dtype=np.float64)
    for b in range(B):
        if done[b]: # エピソードが終了したときは先の値を足さないからスルー
            continue
        mat, to_action = benefit_fn(q_next_online[b], avail_next[b])    # 次の状態のQ値から利得行列を作る
        cols = alpha(mat)   # ハンガリアン法
        acts = to_action(cols)
        target_q[b] = q_next_target[b,np.arange(n), acts]   # 次の状態のQ値からターゲットQ値を作る
    return R + (disc * (1.0 - done))[:, None] * target_q
