#!/usr/bin/env python
"""REDA の割当器 (task/agent.th) が、ハンガリアン法の割当にどれだけ近いかを測る診断 (2026-12-08).

経路の方策の出来に左右されないよう、エージェントは「今の目的地へ最短経路で 1 歩進む」だけにして
(衝突回避は SafeEnv 任せ)、割当器だけを入れ替えて比べる。

  1. 割当器ごとに同じシナリオ (np.random.seed) で episodes 本回し、完了タスク数 (task_completion) を比べる
       hungarian / tp / reda:<step> ...
  2. ハンガリアンで回している間の各割当場面で、REDA の Q による割当とハンガリアンの割当を比べる
       一致率 (タスクを選べるエージェントのうち同じタスクを選んだ割合)、
       割り当てたエージェントのピックアップまでの距離の合計

学習時と同じく、毎ステップ reset_prepick_assignments() を呼ぶ (reassign T。ピックアップ前の割当は毎回決め直し)。

使い方:
  python tools/reda_diag.py --config <run の config.json> --ckpt 10M=<.../task/agent.th> --ckpt 20M=<...> \
      [--episodes 5] [--allow-noop]
"""
from __future__ import print_function

import argparse
import inspect
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "src", "main"))

import gym  # noqa: E402
import drp_env  # noqa: E402,F401  (gym に env を登録する)
from drp_env.drp_env import DrpEnv  # noqa: E402
from src.task_assign.task_policy.hungarian import Hungarian  # noqa: E402
from src.task_assign.task_policy.reda import REDAAgent  # noqa: E402


def make_env(env_args):
    """学習時の env_args から env を作る. 手元の DrpEnv が知らないキー (lare_device など) は捨てる."""
    sig = set(inspect.signature(DrpEnv.__init__).parameters)
    kw = dict((k, v) for k, v in env_args.items() if k in sig and k != "time_limit")
    return gym.make(env_args["key"], time_limit=env_args["time_limit"], **kw)


def load_reda(path, env, key, allow_noop):
    """task/agent.th を読み込んだ REDAAgent を作る. 古いモデル (allow_noop を持たない) は allow_noop の指定に従う."""
    u = env.unwrapped
    args = SimpleNamespace(agent_num=u.agent_num, task_num=u.task_num, node_num=u.n_nodes,
                           map_name=u.map_name, env_key=key, seed=0, reda_allow_noop=allow_noop,
                           use_dynamic_agents=False, save_reda_task_model=False)
    ag = REDAAgent(args)
    payload = ag.load_model_file(path)
    if "allow_noop" not in payload:
        ag.allow_noop = allow_noop
    ag.set_test_mode(True)
    return ag


def reda_assign(ag, u):
    return ag.assign_task_from_state(u.get_task_state(), env_idx=0, step_idx=0, test_mode=True)


MOVE_EPS = 0.2     # 最短経路どうしで行き詰まらないよう、この確率でランダムに動く (--move-eps)
# 移動の乱数はタスク生成 (np.random) と分ける。共有すると割当器ごとにシナリオがずれる。エピソードごとに打ち直す
MOVE_RNG = np.random.RandomState(0)


def path_actions(u, dist):
    """各エージェントが今の目的地 (goal_array) へ最短経路で 1 歩進む行動.
    最短経路だけだと SafeEnv の待機どうしで行き詰まる (500 ステップの 9 割が待機) ので、MOVE_EPS でランダムに動かす."""
    acts = []
    for i in range(u.agent_num):
        _, cand = u.get_avail_agent_actions(i, u.n_nodes)
        g = int(u.goal_array[i])
        if not cand:
            acts.append(int(u.current_start[i]))
        elif MOVE_RNG.random_sample() < MOVE_EPS:
            acts.append(int(cand[MOVE_RNG.randint(len(cand))]))
        else:
            acts.append(int(min(cand, key=lambda n: dist.get(int(n), {}).get(g, 1e9))))
    return acts


def pickup_cost(u, assign, dist):
    """割り当てたエージェントの、今の位置からピックアップ地点までの距離の合計と割り当てた数."""
    tot, n = 0.0, 0
    for i, j in enumerate(assign):
        if j is None or j < 0:
            continue
        pick = u.current_tasklist[j][0]
        tot += dist.get(int(u.current_start[i]), {}).get(int(pick), 0.0)
        n += 1
    return tot, n


def run(env, assigner, episodes, dist, compare=None):
    """assigner(u) -> 割当 で episodes 本回す. compare = {名前: REDAAgent} があれば各場面でハンガリアンと比べる."""
    u = env.unwrapped
    done_tasks, waits = [], []
    cmp = dict((k, {"choosable": 0, "same": 0, "cost_h": 0.0, "n_h": 0, "cost_r": 0.0, "n_r": 0, "noop": 0})
               for k in (compare or {}))
    for ep in range(episodes):
        np.random.seed(1000 + ep)
        MOVE_RNG.seed(1000 + ep)
        env.reset()
        u.reset_prepick_assignments()
        info = {}
        for _ in range(u.time_limit if hasattr(u, "time_limit") else 500):
            a = assigner(u)
            if compare:
                # 割り当てられるエージェント = タスクを持たず、空いたタスクがある
                free = [j for j, v in enumerate(u.assigned_list) if v == -1 and u.current_tasklist[j][0] != -1]
                idle = [i for i in range(u.agent_num) if u.assigned_tasks[i] == []]
                if free and idle:
                    ch, nh = pickup_cost(u, a, dist)
                    for k, ag in compare.items():
                        r = reda_assign(ag, u)
                        c = cmp[k]
                        c["choosable"] += len(idle)
                        c["same"] += sum(1 for i in idle if a[i] == r[i])
                        c["noop"] += sum(1 for i in idle if r[i] < 0)
                        cr, nr = pickup_cost(u, r, dist)
                        c["cost_h"] += ch
                        c["n_h"] += nh
                        c["cost_r"] += cr
                        c["n_r"] += nr
            ret = u.step({"pass": path_actions(u, dist), "task": list(a)})
            info = ret[3]
            u.reset_prepick_assignments()
            if all(ret[2]):
                break
        done_tasks.append(float(info.get("task_completion", 0)))
        waits.append(float(np.sum(info.get("wait", 0))))
    run.last_wait = float(np.mean(waits)) if waits else 0.0
    return done_tasks, cmp


def main():
    ap = argparse.ArgumentParser(description="Compare a trained REDA task assigner with the Hungarian assigner "
                                             "(shortest-path movement, same scenarios).")
    ap.add_argument("--config", required=True, help="config.json of the training run (env_args are read from it)")
    ap.add_argument("--ckpt", action="append", default=[], metavar="NAME=PATH",
                    help="REDA task model (task/agent.th), e.g. 10M=/path/to/10016000/task/agent.th (repeatable)")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--move-eps", type=float, default=0.2,
                    help="probability of a random move instead of the shortest-path move (breaks deadlocks)")
    ap.add_argument("--allow-noop", action="store_true",
                    help="let REDA choose noop (default: forbid noop, as the current REDA does)")
    a = ap.parse_args()
    global MOVE_EPS
    MOVE_EPS = a.move_eps

    env_args = json.load(open(a.config))["env_args"]
    env = make_env(env_args)
    u = env.unwrapped
    env.reset()
    reda = dict((s.split("=", 1)[0], load_reda(s.split("=", 1)[1], env, env_args["key"], a.allow_noop))
                for s in a.ckpt)
    dist = next(iter(reda.values())).dist if reda else None
    if dist is None:
        from src.task_assign.task_policy.reda import map_distance
        dist = map_distance(u.map_name)

    hung = Hungarian()
    rows = [("hungarian", lambda e: hung.assign_task(e)),
            ("tp", lambda e: e._default_task_assign_tp())]
    rows += [("reda@" + k, (lambda ag: (lambda e: reda_assign(ag, e)))(ag)) for k, ag in reda.items()]

    print("map=%s agents=%d tasks=%d episodes=%d allow_noop=%s (movement: shortest path, random move eps %.2f)"
          % (u.map_name, u.agent_num, u.task_num, a.episodes, a.allow_noop, MOVE_EPS))
    print("\n[1] task_completion per episode (same scenarios for every assigner)")
    cmp = None
    for name, fn in rows:
        tc, c = run(env, fn, a.episodes, dist, compare=reda if name == "hungarian" else None)
        if c:
            cmp = c
        print("  %-14s mean %6.1f   (wait steps/episode %.0f)  %s"
              % (name, np.mean(tc), run.last_wait, " ".join("%.0f" % x for x in tc)))

    if cmp:
        print("\n[2] REDA vs Hungarian at the decisions taken while running Hungarian")
        for k, c in cmp.items():
            n = max(1, c["choosable"])
            print("  reda@%-8s same choice %5.1f%%  noop %5.1f%%  pickup dist/assigned: hungarian %.2f  reda %.2f"
                  "  (assigned per decision: hungarian %d, reda %d)"
                  % (k, 100.0 * c["same"] / n, 100.0 * c["noop"] / n,
                     c["cost_h"] / max(1, c["n_h"]), c["cost_r"] / max(1, c["n_r"]), c["n_h"], c["n_r"]))


if __name__ == "__main__":
    main()
