import os
import re
import copy
import datetime
from collections import deque

import numpy as np
import networkx as nx
import torch

from src.task_assign.task_policy.ppo import PPOAgent
from src.task_assign.reda.agent import Agent
from src.task_assign.reda.selectors import BIG_NEG, DecayThenFlatSchedule, alpha, reda_select
from src.task_assign.reda.sap_q import RunningMeanStd, discounted_return, sap_targets

NOOP_BETA = -1e6    # jumpstartの利得の割り当て内につける値

def map_distance(map_name):     # マップの全ノード間の最短距離を計算
    from src.main.drp_env import EE_map

    class _Map(object):     # EE_mapのクラス大きいから必要なデータだけ入れるための空のクラス
        pass

    m = _Map()
    m.map_name = map_name
    d = EE_map.MAP_PARENT_DIR + map_name
    nodes, pos, edges, weights = EE_map.MapMake.read_nodes_csv(m, d + "/node", d + "/edge")
    G = nx.Graph()
    G.add_nodes_from(nodes)
    G.add_weighted_edges_from(weights)
    return dict(nx.all_pairs_dijkstra_path_length(G, weight="weight"))

def map_name_of(args):
    name = getattr(args, "map_name", None)
    key = str(getattr(args, "env_key", "") or "")
    m = re.search(r"(map_\w+?)-v", key)
    if m:
        return m.group(1)
    if name:
        return name
    raise ValueError("REDA needs the map name (args.map_name or args.env_key).")

class REDAAgent():
    wants_reward_n = True

    def __init__(self, args):
        if getattr(args, "use_dynamic_agents", False):
            raise ValueError("REDA does not support dynamic agents.")
        self.use_dynamic_agents = False
        self.args = args
        self.n = int(args.agent_num)
        self.k = int(args.task_num)
        self.node_num = int(args.node_num)
        self.state_dim = self.n * self.node_num * 2 + self.k * self.node_num + self.n
        self.input_dim = self.state_dim + self.n
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        g = lambda key, default: getattr(args, key, default)
        self.gamma = float(g("reda_gamma", 0.99))
        self.batch_size = int(g("reda_batch_size", 256))
        self.updates_per_call = int(g("reda_updates_per_call", 8))
        self.min_buffer = int(g("reda_min_buffer", 1000))
        self.tau = float(g("reda_tau", 0.01))
        self.double_q = bool(g("reda_double_q", True))
        self.standardise_rewards = bool(g("reda_standardise_rewards", True))
        self.grad_norm_clip = float(g("reda_grad_norm_clip", 10.0))
        self.jumpstart = str(g("reda_jumpstart", "hungarian")).lower()
        if self.jumpstart not in ("hungarian", "tp", "none"):
            raise ValueError(f"reda_jumpstart must be one of 'hungarian', 'tp', or 'none', but got {self.jumpstart}")
        self.allow_noop = g("reda_allow_noop", True)
        if not isinstance(self.allow_noop, bool):
            raise ValueError(f"reda_allow_noop must be a boolean (got {self.allow_noop!r})")
        

        self.eps_schedule = DecayThenFlatSchedule(
            g("reda_epsilon_start", 1.0),
            g("reda_epsilon_finish", 0.0),
            g("reda_epsilon_anneal_time", 300000))
        self.js_schedule = DecayThenFlatSchedule(
            g("reda_jumpstart_epsilon_start", 1.0),
            g("reda_jumpstart_epsilon_finish", 0.0),
            g("reda_jumpstart_epsilon_anneal_time", 300000))

        hidden = int(g("reda_hidden_dim", 64))
        self.model = Agent(self.input_dim, hidden, self.k + 1).to(self.device)
        self.target = copy.deepcopy(self.model)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=float(g("reda_lr", 0.0005)))
        self.rew_ms = RunningMeanStd((self.n,)) if self.standardise_rewards else None
        self.replay = deque(maxlen=int(g("reda_buffer_size", 50000)))
        self.pending = {}
        self.rng = np.random.default_rng(int(g("seed", 0)))
        self.dist = map_distance(map_name_of(args))
        self.test_mode = True
        self.t_env = 0
        self.n_decisions = 0
        self.n_choosable = 0
        self.n_noop = 0

        self.update_count = 0
        self.total_steps = 0
        self._last_saved_step = 0
        self.save_model_flag = bool(g("save_reda_task_model", True))
        self.save_interval = int(g("reda_task_save_interval", 500_000))
        self.results_path = g("local_results_path", "results")
        self.unique_token = "reda_task_%s_seed%s_env%s_%s" % (
            g("path_planner", "unknown"), g("seed", 0), g("env_name", "unknown"), datetime.datetime.now())
        ckpt = g("reda_checkpoint_path", "")
        if ckpt:
            self.load_models(self._resolve_checkpoint_dir(ckpt))

    def assign_task(self, env):
        return self._assign(env, env_idx=0, test_mode=self.test_mode)

    def assign_task_from_state(self, task_state, env_idx, step_idx, test_mode):
        from types import SimpleNamespace
        if task_state is None:
            return [-1] * self.n
        return self._assign(SimpleNamespace(**task_state), env_idx=env_idx, test_mode=test_mode)

    def _avail(self, env):
        tasks = env.current_tasklist
        assigned_list = env.assigned_list
        free_task = np.zeros(self.k, dtype=bool)
        for j in range(min(self.k, len(tasks))):
            free_task[j] = tasks[j][0] != -1 and (j >= len(assigned_list) or assigned_list[j] == -1)
        avail = np.zeros((self.n, self.k + 1), dtype=bool)
        avail[:, self.k] = True
        for i in range(self.n):
            if len(env.assigned_tasks[i]) == 0:
                avail[i, :self.k] = free_task
        return avail

    def _state(self, env):
        cur = [list(t) for t in env.current_tasklist]
        asg = [list(t) for t in env.assigned_tasks]
        return PPOAgent.create_state(self, env, cur, asg).float()

    def _inputs(self, states):
        B = states.shape[0]
        eye = torch.eye(self.n, device=states.device).unsqueeze(0).expand(B, -1, -1)
        return torch.cat([states.unsqueeze(1).expand(-1, self.n, -1), eye], dim=2)

    def _benefit(self, q, avail):   # 入力のためのQ値の行列を作成 割り当て可能かどうかも考慮
        mat = np.full((self.n, self.k + self.n), BIG_NEG, dtype=np.float64)
        ok = np.zeros_like(mat, dtype=bool)
        mat[:, :self.k] = q[:, : self.k]
        ok[:, :self.k] = avail[:, :self.k]
        idx = np.arange(self.n)
        mat[idx, self.k + idx] = q[:, self.k]
        ok[idx, self.k + idx] = True
        mat[~ok] = BIG_NEG
        k = self.k
        return mat, ok, (lambda cols: np.where(cols < k, cols, k))

    def _noop_penalty(self):
        if self.allow_noop: # noopを許可する場合はペナルティなし
            return None
        pen = np.zeros((self.n, self.k + self.n), dtype=np.float64)
        idx = np.arange(self.n)
        pen[idx, self.k + idx] = NOOP_BETA
        return pen

    def _target_benefit(self, q, avail):
        mat, ok, to_action = self._benefit(q, avail)
        pen = self._noop_penalty()
        return (mat if pen is None else mat + pen), to_action

    def _d(self, a, b):
        return self.dist.get(int(a), {}).get(int(b), 1e9)

    def _jumpstart(self, env, avail):
        tasks, goals = env.current_tasklist, env.goal_array
        if self.jumpstart == "tp": # TPを手本として学習
            acts = np.full(self.n, self.k, dtype=np.int64)
            taken = set()
            for i in range(self.n):
                best, best_d = -1, float("inf")
                for j in range(self.k):
                    if avail[i, j] and j not in taken:
                        d = self._d(goals[i], tasks[j][0])
                        if d < best_d:
                            best, best_d = j, d
                if best != -1:
                    acts[i] = best
                    taken.add(best)
            return acts
        # Hungarianを手本として学習
        beta = np.zeros((self.n, self.k + 1), dtype=np.float64)
        for i in range(self.n):
            for j in range(self.k):
                if avail[i, j]:
                    beta[i, j] = -self._d(goals[i], tasks[j][0])
        beta[:, self.k] = NOOP_BETA
        mat, ok, to_action = self._benefit(beta, avail)
        return to_action(alpha(mat))

    def _assign(self, env, env_idx, test_mode):
        avail = self._avail(env)
        if not avail[:, :self.k].any():
            return [-1] * self.n
        state = self._state(env)
        learn = not test_mode
        js = self.js_schedule.eval(self.t_env) if learn else 0.0
        if learn and self.jumpstart != "none" and self.rng.random() < js:
            acts = self._jumpstart(env, avail)
        else:
            with torch.no_grad():
                q = self.model(self._inputs(state.unsqueeze(0).to(self.device)))[0].cpu().numpy()
            mat, ok, to_action = self._benefit(q, avail)
            eps = self.eps_schedule.eval(self.t_env) if learn else 0.0 # Q値にノイズを加える割合
            acts = to_action(reda_select(mat, ok, eps, self.rng, self._noop_penalty()))
        if learn:
            can = avail[:, :self.k].any(axis=1) # エージェントがタスクを持っているかどうかのフラグ
            self.n_choosable += int(can.sum())
            self.n_noop += int((can & (acts == self.k)).sum())
            self._close(env_idx, state, avail, done=False)
            self.pending[env_idx] = {"s": state.cpu(), "avail": avail, "a": acts, "r": []}
            self.n_decisions += 1
        return [int(a) if a < self.k else -1 for a in acts]

    def _close(self, env_idx, next_state, next_avail, done):
        p = self.pending.pop(env_idx, None)
        if p is None:
            return
        p["s2"] = None if next_state is None else next_state.cpu()
        p["avail2"] = next_avail
        p["done"] = bool(done)
        self.replay.append(p)

    def buffer_add_rewards(self, reward, done, env_idx=0, reward_n=None):
        self.t_env += 1
        r = np.asarray(reward_n, dtype=np.float64) if reward_n is not None else np.full(self.n, float(reward))

        if self.rew_ms is not None: # 正規化する時
            self.rew_ms.update_one(r)

        p = self.pending.get(env_idx)
        if p is not None:
            p["r"].append(r)

        if done:
            self._close(env_idx, None, None, done=True)

    def process_end_episode(self):
        for e in list(self.pending):
            self._close(e, None, None, done=True)

    def buffer_reset(self):
        self.pending = {}

    def set_test_mode(self, mode_tf):
        self.test_mode = mode_tf

    def update_ready(self):
        return len(self.replay) >= max(self.batch_size, self.min_buffer)

    def update(self):
        stats = {"loss": 0.0, "td_error_abs": 0.0, "q_taken_mean": 0.0, "target_mean": 0.0, "grad_norm": 0.0}
        for _ in range(self.updates_per_call):
            idx = self.rng.integers(0, len(self.replay), size=self.batch_size)
            batch = [self.replay[i] for i in idx]
            s = torch.stack([b["s"] for b in batch]).to(self.device) # 状態
            a = torch.tensor(np.stack([b["a"] for b in batch]), dtype=torch.long).to(self.device) # 行動
            Rd = [discounted_return(b["r"], self.gamma, self.rew_ms) for b in batch] # 割引報酬
            R = np.stack([x[0] if np.ndim(x[0]) else np.zeros(self.n) for x in Rd]) # 累積報酬
            disc = np.array([x[1] for x in Rd]) # 割引率の累積
            done = np.array([1.0 if (b["done"] or b["s2"] is None) else 0.0 for b in batch]) # エピソード終了フラグ
            s2 = torch.stack([b["s2"] if b["s2"] is not None else b["s"] for b in batch]).to(self.device) # 次の状態
            avail2 = np.stack([b["avail2"] if b["avail2"] is not None else b["avail"] for b in batch])
            with torch.no_grad(): # 目標値の計算に勾配を使わない
                q2_t = self.target(self._inputs(s2)).cpu().numpy() # 次の状態のQ値 (targetネットワーク)
                q2_o = self.model(self._inputs(s2)).cpu().numpy() if self.double_q else q2_t # 次の状態のQ値 (学習しているネットワーク)

            y = sap_targets(q2_o, q2_t, avail2, R, disc, done, self._target_benefit) # Q学習の目標値
            y = torch.tensor(y, dtype=torch.float32, device=self.device)
            q = self.model(self._inputs(s))
            q_taken = q.gather(2, a.unsqueeze(2)).squeeze(2)
            td = q_taken - y
            loss = (td ** 2).mean()
            self.optimizer.zero_grad()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_norm_clip) # 勾配が大きい時には小さくする
            self.optimizer.step()
            with torch.no_grad():
                for tp, p in zip(self.target.parameters(), self.model.parameters()):
                    tp.data.copy_(tp.data * (1.0 - self.tau) + p.data * self.tau) # targetネットワークの更新

            stats["loss"] += float(loss)
            stats["td_error_abs"] += float(td.abs().mean())
            stats["q_taken_mean"] += float(q_taken.mean())
            stats["target_mean"] += float(y.mean())
            stats["grad_norm"] += float(gn)
        stats = dict((k, v / max(1, self.updates_per_call)) for k, v in stats.items())
        stats.update({"epsilon": self.eps_schedule.eval(self.t_env),
                      "jumpstart_epsilon": self.js_schedule.eval(self.t_env),
                      "replay_size": float(len(self.replay)),
                      "n_decisions": float(self.n_decisions),
                      "noop_ratio": self.n_noop / float(max(1, self.n_choosable))})
        self.n_choosable = self.n_noop = 0
        self.update_count += 1
        return stats

    def _run_dir(self):
        return os.path.join(self.results_path, "models", self.unique_token)

    def _resolve_checkpoint_dir(self, ckpt_path):
        if not os.path.isdir(ckpt_path): # フォルダがない時
            raise ValueError("REDA task checkpoint dir not found: %s" % ckpt_path)
        if os.path.exists(os.path.join(ckpt_path, "agent.th")): # agent.thがある時
            return ckpt_path
        # 保存したステップのリスト
        steps = [int(n) for n in os.listdir(ckpt_path) if n.isdigit() and os.path.isdir(os.path.join(ckpt_path, n))]
        if not steps:
            raise ValueError("No valid checkpoint directories found in: %s" % ckpt_path)
        want = int(getattr(self.args, "reda_load_step", 0))
        chosen = max(steps) if want == 0 else min(steps, key=lambda x: abs(x - want))
        step_dir = os.path.join(ckpt_path, str(chosen))
        task_dir = os.path.join(step_dir, "task")
        return task_dir if os.path.exists(os.path.join(task_dir, "agent.th")) else step_dir

    def set_total_steps(self, total_steps):
        self.total_steps = int(total_steps)

    def save_models(self, path):
        os.makedirs(path, exist_ok=True)
        torch.save({"model_state_dict": self.model.state_dict(),
                    "algo": "reda",
                    "input_dim": self.input_dim,
                    "n_out": self.k + 1,
                    "agent_num": self.n,
                    "task_num": self.k,
                    "node_num": self.node_num,
                    "map_name": getattr(self.args, "map_name", None),
                    "allow_noop": self.allow_noop,
                    "update_count": self.update_count,
                    "total_steps": self.total_steps,
                    "t_env": self.t_env,
                    "rew_ms": None if self.rew_ms is None else
                              {"mean": self.rew_ms.mean.tolist(),
                               "var": self.rew_ms.var.tolist(),
                               "count": self.rew_ms.count}},
                   os.path.join(path, "agent.th"))
        torch.save(self.optimizer.state_dict(), os.path.join(path, "opt.th"))
        print("[REDAAgent] Saved model and optimizer state to %s" % path)
        return path

    def load_model_file(self, path): # agent.thを読み込む
        payload = torch.load(path, map_location="cpu")
        # 入力の次元と出力の次元が現在の環境と一致しない場合はエラーを出す
        if payload.get("input_dim") != self.input_dim or payload.get("n_out") != self.k + 1:
            raise ValueError("REDA model dimensions mismatch: %sx%s vs %sx%s" % (
                payload.get("input_dim"), payload.get("n_out"), self.input_dim, self.k + 1))
        self.model.load_state_dict(payload["model_state_dict"])
        if "allow_noop" in payload:
                    self.allow_noop = bool(payload["allow_noop"])
        self.model.to(self.device)
        self.target = copy.deepcopy(self.model)
        self.update_count = int(payload.get("update_count", 0))
        self.total_steps = int(payload.get("total_steps", 0))
        self.t_env = int(payload.get("t_env", 0))
        rm = payload.get("rew_ms")
        if rm and self.rew_ms is not None:
            self.rew_ms.mean, self.rew_ms.var = np.array(rm["mean"]), np.array(rm["var"])
            self.rew_ms.count = float(rm["count"])
        print("[REDA-Task] Loaded model from %s" % path)
        return payload

    def load_models(self, path, load_optimizer=True):
        payload = self.load_model_file(os.path.join(path, "agent.th"))
        opt_path = os.path.join(path, "opt.th")
        if load_optimizer and os.path.exists(opt_path):
            self.optimizer.load_state_dict(torch.load(opt_path, map_location="cpu"))
        self._last_saved_step = self.total_steps
        return payload

    def maybe_save_models(self, total_steps):
        self.total_steps = int(total_steps)
        if not self.save_model_flag: # 保存しない設定の時
            return None
        # もし前回の保存から一定のステップ数が経過していない場合は保存しない
        if self._last_saved_step != 0 and (self.total_steps - self._last_saved_step) < self.save_interval:
            return None

        try:
            path = self.save_models(os.path.join(self._run_dir(), str(self.total_steps), "task"))
            self._last_saved_step = self.total_steps
            return path
        except Exception as e:
            print("[REDA-Task] Failed to save model at step %s: %s" % (self.total_steps, e))
            return None

