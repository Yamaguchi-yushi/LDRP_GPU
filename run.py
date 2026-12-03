import subprocess
import time
import shutil
import os
import sys
from itertools import product

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.all_policy.policy import model_stem, list_model_seeds

map_name = [
    #"map_5x4",
    "map_8x5",
    # "map_aoba00",
    #"map_aoba01",
]

agent_num = [
    # 3,
    # 4,
    5,
    # 6,
    7,
    # 8,
    # 9,
    10,
    # 11,
    # 12,
    # 13,
    # 14,
    # 15,
]

path_planner = [
    #"iql",
    # "qmix",
    #"vdn",
    "mappo",
    # "qplex",
    #"happo",
    #"mat",
    #"mat_dec",
    #"pbs",
]

task_assigner = [
    "fifo",
    "tp",
    "ppo",
    "reda",
    "reda_nojs",
    "iql",
    "hungarian",
]

method_tag = [
    #"",
    "safe",
    "ours",
    # "dbct",
    "safe_p0.01-0.15",
    "safe_p0.01-0.2",
    "safe_p0.05-0.2",
]

# 学習時にタスク再割り当てを使用したモデルを使用するかどうか
reassign_before_pickup = [
    "base",
    "reassign",
]

mat_model_agent_num = [     # mat_decのモデルを学習した際のエージェント数を指定する．
     "",
    #"4",
    # 7,
    #"8",
    #10,
]

use_safe_env = [
    "True",
    # "False",
]

task_arrival = [
    "fixed",
    "bernoulli:0.01",
    "bernoulli:0.03",
    "bernoulli:0.05",
    "bernoulli:0.1",
    "bernoulli:0.12",
    "bernoulli:0.15",
    "bernoulli:0.2",
    "mmpp",
]

# 方策評価時にタスク再割り当てを使用するかどうか
allow_reassign = [
    "True",
    "False",
]

model_seed = 0  #"auto" 

# 評価の回の名前。logs/<起動日時>_<名前>/ のフォルダ名になる。
# 空なら、上の一覧 (map / 台数 / アルゴリズム / 割当 / 到着 / 再割当) から自動で作る
run_tag = ""

measure_runtime = False
maxpurocesses = 1 if measure_runtime else 5

command = []
skipped = []
seen = set()

for i, j, k, l, m, n, o, u in product(map_name, agent_num, path_planner, task_assigner,
                                      method_tag, reassign_before_pickup,
                                      mat_model_agent_num, use_safe_env):
    model_n = int(o) if (k == "mat_dec" and str(o)) else int(j)
    key = (i, j, k, l, m, n, u, model_n if k == "mat_dec" else "")
    if key in seen:
        continue
    seen.add(key)
    found = False
    for dyn in (False, True):
        stem = model_stem(i, model_n, k, m, n, task_assigner=l, dynamic=dyn)
        seeds = list_model_seeds(stem)
        if model_seed != "auto":
            seeds = [s for s in seeds if s == int(model_seed)]
        for s in seeds:
            command.append([sys.executable, "-u", "test.py",
                            str(i), str(j), str(k), str(l), str(m), str(n), str(o),
                            f"model_seed={s}", f"use_safe_env={u}", f"use_dynamic_agents={dyn}", 
                            f"arrival={','.join(task_arrival)}",
                            f"allow_reassign={','.join(allow_reassign)}"])
        if seeds:
            found = True
    if not found:
        skipped.append(model_stem(i, model_n, k, m, n, task_assigner=l))
for stem in sorted(set(skipped)):
    print(f"Skipped: {stem} (no model found)")
print(f"Total commands to run: {len(command)}")


def auto_run_tag():
    """run.py の一覧から、回の名前を作る
    (例: 8x5_N5-10_mappo_tp-ppo_safe_trainReassign-off-on_p0.01-0.2-mmpp_execReassign-on-off)."""
    j = lambda xs: "-".join(str(x) for x in xs)
    ps = sorted(float(a.split(":")[1]) for a in task_arrival if a.startswith("bernoulli:"))
    arr = ([f"p{ps[0]:g}-{ps[-1]:g}" if len(ps) > 1 else f"p{ps[0]:g}"] if ps else []) \
          + [a for a in task_arrival if not a.startswith("bernoulli:")]
    train_ra = "-".join("on" if x == "reassign" else "off" for x in reassign_before_pickup)
    exec_ra = "-".join("on" if str(x).lower() in ("1", "true", "yes") else "off" for x in allow_reassign)
    return "_".join([j(m.replace("map_", "") for m in map_name), "N" + j(agent_num),
                     j(path_planner), j(task_assigner), j(method_tag),
                     "trainReassign-" + train_ra, j(arr), "execReassign-" + exec_ra])


# この回のログを置くフォルダ。秒まで入れ、同じ名前のフォルダが既にあれば止める (上書きしない)
tag = run_tag or auto_run_tag()
batch = time.strftime("%Y%m%d-%H%M%S") + "_" + tag
batch_dir = os.path.join("logs", batch)
os.makedirs(batch_dir)
git_head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
git_dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
with open(os.path.join(batch_dir, "batch_info.txt"), "x") as f:
    f.write(f"run_tag = {tag}\n")
    f.write(f"started = {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"git = {git_head}{' (uncommitted changes)' if git_dirty else ''}\n")
    for name in ("map_name", "agent_num", "path_planner", "task_assigner", "method_tag",
                 "reassign_before_pickup", "mat_model_agent_num", "use_safe_env",
                 "task_arrival", "allow_reassign", "model_seed", "measure_runtime"):
        f.write(f"{name} = {globals()[name]}\n")
    f.write(f"commands = {len(command)}\n")
print(f"Logs of this run: {batch_dir}")

"""
command = [
    ["python3", "test.py", "map_aoba00", "4", "pbs", "tp"]
]
"""
"""
for cmd in command:
    with open("logs/" + str(cmd[2]) + "_" + str(cmd[3]) + "_" + str(cmd[4]) + "_" + str(cmd[5]) + ".txt", "w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)

"""
running_processes = []

for cmd in command:
    named = dict(t.split("=", 1) for t in cmd[10:] if "=" in t)
    env_dir = "safe" if named.get("use_safe_env", "True").lower() in ("1", "true", "yes") else "unsafe"
    log_dir = batch_dir + "/" + str(cmd[3]) + "/" + env_dir + "/" + str(cmd[5]) + "/" + str(cmd[4]) + "agent"
    os.makedirs(log_dir, exist_ok=True)
    method_suffix = f"_{cmd[7]}" if len(cmd) > 7 and cmd[7] else ""
    reassign_suffix = f"_{cmd[8]}" if len(cmd) > 8 and cmd[8] else ""
    train_n = cmd[9] if len(cmd) > 9 and cmd[9] else cmd[4]
    seed_suffix = f"_seed{named['model_seed']}" if "model_seed" in named else ""
    dyn_suffix = "_dyn" if named.get("use_dynamic_agents", "False").lower() in ("1", "true", "yes") else ""
    log_name = f"{cmd[3]}_{cmd[4]}_{cmd[5]}_{cmd[6]}{method_suffix}{reassign_suffix}_{train_n}{dyn_suffix}{seed_suffix}.txt"
    with open(os.path.join(log_dir, log_name), "x") as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
    running_processes.append((proc ,cmd))
    print("Started:", cmd, time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))

    while len(running_processes) >= maxpurocesses:
        for p,c in running_processes[:]:
            if p.poll() is not None:
                print("Finished:", c)
                running_processes.remove((p,c))
        time.sleep(0.1)

for p, c in running_processes:
    p.wait()
    print("Finished:", c)

print ("\n======== All runs completed. =======")
# この回だけの集計と、全部の回の集計 (ダッシュボード用)。全体の集計の写しも回のフォルダに残す
subprocess.run([sys.executable, "aggregate.py", "--root", batch_dir, "--csv", os.path.join(batch_dir, "summary.csv")])
subprocess.run([sys.executable, "aggregate.py", "--csv", "results/summary.csv"])
shutil.copy2("results/summary.csv", os.path.join(batch_dir, "summary_all.csv"))
#"""