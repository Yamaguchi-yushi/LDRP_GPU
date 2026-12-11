#!/usr/bin/env python3
"""LDRP の実験 (方策学習・方策評価) を、依頼に応じて複数のマシンで自動実行する.

この Mac (白) が司令塔。各マシンには ssh で投入し、投入したら手を離す。LLM は使わない。
設計: design/implemented/auto_runner.md

  依頼を入れる
    python tools/autorun.py find aoba00 7agent "8x5_5 10M aoba00_5 10M" TP     # 計画表の行を探す (id が出る)
    python tools/autorun.py add train <id> -n 2 --then-eval                    # その条件を 2 本学習 (終わったら評価)
    python tools/autorun.py add eval <id> [<id> ...]                           # その条件の done の run を評価
  様子を見る / 止める
    python tools/autorun.py status            # 依頼ごとの進み具合
    python tools/autorun.py hosts             # マシンごとの空き
    python tools/autorun.py cancel q3         # 依頼を取り消す (動いている run は止めない)
    python tools/autorun.py pause | resume    # 新しい投入を止める / 再開
  実行 (launchd が 15 分おきに呼ぶ)
    python tools/autorun.py tick [--dry-run]  # 依頼を見て、空いているマシンに投入する

状態は tools/.autorun/ に置く (queue.json = 依頼、ledger.jsonl = 投入の記録、PAUSE = 一時停止)。
マシンごとの設定は tools/collect_config.yaml の各 host の `autorun:` (enabled: true のマシンにだけ投入する)。

ssh で届かないマシン (黒) は共有フォルダ (collect_config.yaml の drop_root) でつなぐ:
  投入   司令塔が <drop_root>/<label>/autorun/inbox/ にジョブを置き、そのマシンの
         tools/autorun_worker.py (launchd) が拾って起動する。空き具合は worker が status.json に書く
  依頼   司令塔でないマシン (collect_config.yaml の autorun_commander が自分でない) で add / cancel /
         pause を実行すると <drop_root>/_autorun/requests/ に置かれ、司令塔の次の tick で取り込まれる。
         find / status / hosts は司令塔が tick ごとに書き出す _autorun/ の写しを読む
使い方の全体: tools/AUTORUN.md
"""

import argparse
import contextlib
import datetime
import glob
import hashlib
import json
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request

TOOLS = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(TOOLS)
sys.path.insert(0, TOOLS)
import collect_runs as CR      # noqa: E402
import plan as PLAN            # noqa: E402
import eval_lare_factor as EV  # noqa: E402

STATE = os.path.join(TOOLS, ".autorun")
DROP_PATHS = os.path.join(STATE, "drop_paths.json")   # 共有フォルダのマシンの python・リポジトリの場所 (前に読めた値)
QUEUE = os.path.join(STATE, "queue.json")
LEDGER = os.path.join(STATE, "ledger.jsonl")
PAUSE = os.path.join(STATE, "PAUSE")
CONFIG = os.path.join(TOOLS, "collect_config.yaml")
DASHBOARD = "http://127.0.0.1:8765"
REMOTE_DIR = ".ldrp/autorun"            # 各マシンのホーム直下 (ジョブの JSON・ログ・実行役)

# 評価のコードとして写すときに除くもの (学習結果・ログ・モデルは送らない)
SYNC_EXCLUDES = [".git/", ".venv/", "__pycache__/", "/logs/", "/results/", "/train_results/",
                 "/src/epymarl/results/", "/src/epymarl/tmp_results/", "/src/all_policy/models/",
                 "/src/task_assign/models/", "/src/lare/path/checkpoints/",
                 "/src/lare/task/checkpoints/", "/tools/.*", "/tools/dist/"]
# 評価の結果を左右するファイル。写したあと手元とハッシュが一致することを確かめる
EVAL_CODE = ["test.py", "runner.py", "src/main/drp_env/drp_env.py",
             "src/main/drp_env/wrapper/safe_marl.py", "src/config/default.yaml",
             "src/all_policy/policy.py", "src/all_policy/policy_runner.py",
             "src/task_assign/task_policy/tp.py", "src/task_assign/task_policy/ppo.py"]
# 手元にあるときだけ照合する評価のコード (REDA の割当器。2026-11-30 に追加。入力する前は無いので、無ければ飛ばす)
EVAL_CODE_OPTIONAL = ["src/task_assign/task_policy/reda.py", "src/task_assign/reda/agent.py",
                      "src/task_assign/reda/selectors.py", "src/task_assign/reda/sap_q.py"]


def eval_code_files(root=None):
    root = root or REPO
    return EVAL_CODE + [p for p in EVAL_CODE_OPTIONAL if os.path.exists(os.path.join(root, p))]
EVAL_SEC_PER_COND = 720.0       # 1 条件 (1000 ep x 1000 step) の時間。2026-11 の実測 (Mac・GPU1 とも 11〜12 分)
DEFAULT_RATE = 500.0            # 学習の速さの実績が無いときの仮の値 (steps/秒)
LAUNCH_GRACE_SEC = 45 * 60      # 投入してから run が見えるまでの猶予 (この間は「動いている」に数える)
# 共有フォルダのマシンは、worker が拾う (launchd 5 分おき) + 共有フォルダの同期 + run の書き出し (15 分おき)
# のぶん遅れて見えるので、猶予を長くとる
DROP_GRACE_SEC = 120 * 60
DROP_STALE_SEC = 40 * 60        # worker の status.json がこれより古ければ、そのマシンには投入しない
COMMANDER_DIR = "_autorun"      # <drop_root>/_autorun/ = 司令塔が書き出す写し + 他のマシンからの依頼


# ---------------------------------------------------------------------------
# 小物
# ---------------------------------------------------------------------------

def now_utc():
    return datetime.datetime.now(datetime.timezone.utc)


def parse_dt(s):
    if not s:
        return None
    try:
        d = datetime.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=datetime.timezone.utc)


def fmt_dt(d):
    return d.astimezone().strftime("%m-%d %H:%M") if d else "-"


def fmt_dur(sec):
    sec = int(sec or 0)
    return "%dd%02dh" % (sec // 86400, sec % 86400 // 3600) if sec >= 86400 else "%dh%02dm" % (sec // 3600, sec % 3600 // 60)


def load_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except (IOError, OSError, ValueError):
        return default


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(path + ".tmp", path)


def ledger():
    out = []
    try:
        with open(LEDGER) as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    except (IOError, OSError):
        pass
    return out


def ledger_add(rec):
    os.makedirs(STATE, exist_ok=True)
    # at を渡されたらそれを使う (控えから各マシンが起動した時刻。投入からの猶予 grace をそこから数える)
    rec = dict(rec, at=rec.get("at") or now_utc().isoformat())
    with open(LEDGER, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def dashboard():
    with urllib.request.urlopen(DASHBOARD + "/api/train", timeout=120) as f:
        return json.load(f)


def load_conf():
    return CR.load_config(CONFIG) if os.path.exists(CONFIG) else {}


# ---------------------------------------------------------------------------
# マシン
# ---------------------------------------------------------------------------

def hosts_of(conf):
    """autorun: のある host を {label, ssh, ..., python, train_repo, eval_repo, max_*} にして返す."""
    out = []
    for h in conf.get("hosts") or []:
        a = h.get("autorun")
        if not isinstance(a, dict):
            continue
        d = {k: h.get(k) for k in ("label", "ssh", "port", "connect_timeout", "ssh_options")}
        d.update(a)
        dd = CR.drop_dir_for(h, conf.get("drop_root"))
        d["drop"] = bool(dd) and h.get("ssh") in (None, "")
        d["local"] = not d["drop"] and h.get("ssh") in (None, "", "local")
        if d["drop"]:
            # python・リポジトリの場所は、そのマシンの worker が status.json に書いたものを使う
            d["drop_dir"] = os.path.join(dd, "autorun")
            ds = drop_status(d)
            # status.json が読めないとき (iCloud がまだ落としていない等) は、前に読めた値を使う。
            # 読めないまま None を入れると、コマンドが "None src/epymarl/..." になり、
            # worker が起動して即座に落ちる (2026-12-01 黒の q210・q213・q214・q220)
            cache = load_json(DROP_PATHS, {})
            mine = cache.get(d["label"]) or {}
            changed = False
            for k in ("python", "train_repo", "eval_repo"):
                if ds.get(k) and mine.get(k) != ds.get(k):
                    mine[k] = ds.get(k)
                    changed = True
                if not d.get(k):
                    d[k] = ds.get(k) or mine.get(k)
            if changed:
                cache[d["label"]] = mine
                try:
                    save_json(DROP_PATHS, cache)
                except (IOError, OSError):
                    pass
        out.append(d)
    return out


def drop_status(h):
    """共有フォルダのマシンの worker が書いた status.json ({} なら未設置)."""
    return load_json(os.path.join(h["drop_dir"], "status.json"), {})


def drop_fresh(ds):
    at = parse_dt(ds.get("at"))
    return at is not None and (now_utc() - at).total_seconds() < DROP_STALE_SEC


def drop_put(h, sub, name, obj=None, src=None):
    """共有フォルダのマシンへファイルを置く (書きかけを拾われないよう、.tmp に書いてから名前を変える)."""
    d = os.path.join(h["drop_dir"], sub)
    os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, name)
    tmp = os.path.join(d, "." + name + ".tmp")
    if src is not None:
        shutil.copyfile(src, tmp)
    else:
        with open(tmp, "w") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, dst)
    return dst


def grace_of(x):
    return float(x.get("grace") or LAUNCH_GRACE_SEC)


def ssh_base(h):
    cmd = ["ssh", "-o", "BatchMode=yes"]
    for opt in h.get("ssh_options") or []:
        cmd += ["-o", opt]
    cmd += ["-o", "ConnectTimeout=%d" % int(h.get("connect_timeout") or 10)]
    if h.get("port"):
        cmd += ["-p", str(h["port"])]
    return cmd


def run_on(h, script, stdin=None, timeout=120):
    """host でシェルのコマンドを実行して (rc, stdout, stderr) を返す."""
    if h["local"]:
        cmd = ["bash", "-c", script]
    else:
        cmd = ssh_base(h) + [h["ssh"], script]
    try:
        p = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except (subprocess.TimeoutExpired, OSError) as e:
        return 255, "", str(e)


def rsync_to(h, srcs, dest, extra=None, timeout=600):
    """手元のファイル (群) を host の dest に送る. local なら cp と同じ."""
    target = dest if h["local"] else "%s:%s" % (h["ssh"], dest)
    cmd = ["rsync", "-az"] + (extra or [])
    if not h["local"]:
        cmd += ["-e", " ".join(ssh_base(h))]
    cmd += list(srcs) + [target]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError("rsync to %s failed: %s" % (h["label"], p.stderr.strip()[-300:]))


def match_launches(led, dash, by_id):
    """投入した学習 (ledger) -> その run (ダッシュボードの行) の対応.

    seed は epymarl (sacred) が決めるので、投入した側は知らない。そこで
    「同じマシン・同じ条件で、投入した時刻より後に始まった run」を、投入の古い順に 1 本ずつ割り当てる。
    返り値: ledger の job id -> run (まだ見えていなければ入らない)
    """
    out, used = {}, set()
    trains = sorted((x for x in led if x.get("kind") == "train"), key=lambda x: x.get("at") or "")
    for x in trains:
        cond = by_id.get(x.get("cond"))
        t0 = parse_dt(x.get("at"))
        if cond is None or t0 is None:
            continue
        cands = [r for r in dash.get("runs") or []
                 if r.get("machine") == x.get("host") and r["uid"] not in used
                 and (parse_dt(r.get("start_at")) or t0 - datetime.timedelta(days=1))
                 >= t0 - datetime.timedelta(minutes=2)
                 and PLAN.matches(cond, r)]
        if cands:
            r = min(cands, key=lambda r: parse_dt(r.get("start_at")))
            used.add(r["uid"])
            out[x["job"]] = r
    return out


NVSMI = "$(command -v nvidia-smi || echo /usr/lib/wsl/lib/nvidia-smi)"
PROBE = ("echo '#eval'; pgrep -f '[t]est.py map_' | wc -l; "
         "echo '#cpu'; getconf _NPROCESSORS_ONLN; "
         "echo '#load'; (cut -d' ' -f1 /proc/loadavg 2>/dev/null || sysctl -n vm.loadavg | awk '{print $2}'); "
         "echo '#mem'; awk '/MemAvailable|MemTotal/ {print int($2/1024)}' /proc/meminfo 2>/dev/null; "
         "echo '#gpu'; " + NVSMI + " --query-gpu=memory.used,memory.total,utilization.gpu "
         "--format=csv,noheader,nounits 2>/dev/null; "
         "echo '#apps'; " + NVSMI + " --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null; "
         "echo '#ps'; ps -eo pid=,ppid=,pcpu=,rss=,args= 2>/dev/null; true")


def _sections(out):
    sec, cur = {}, None
    for line in out.splitlines():
        if line.startswith("#") and line[1:].strip().isalpha():
            cur = line[1:].strip()
            sec[cur] = []
        elif cur is not None and line.strip():
            sec[cur].append(line.strip())
    return sec


def host_state(h, dash, led, matched=None):
    """host の今の状態: 学習の本数と空く時刻・評価の test.py 数・CPU / メモリ / GPU の空き.

    CPU の空き = コア数 x cpu_target (既定 0.8) - load average (他の人の分も含む)
    メモリの空き = MemAvailable - 余裕 (1 割か 2GB の大きいほう)。Mac は測らない (None)
    ついでに、autorun が投入して動いている学習の「1 本が使う量」を測る (st["measured"])
    """
    label = h["label"]
    st = {"label": label, "reachable": label not in (dash.get("unreachable") or {}),
          "train_eta": [], "pending_train": 0, "n_eval": 0, "cpu_free": None, "mem_free_mb": None,
          "gpu_free_mb": None, "gpu_util": None, "measured": {}, "n_train_algo": {}}
    for r in dash.get("runs") or []:
        if r.get("machine") == label and r.get("state") == "running":
            st["train_eta"].append(parse_dt(r.get("eta")) or now_utc() + datetime.timedelta(days=1))
            a = str(r.get("algo") or "").lower()
            st["n_train_algo"][a] = st["n_train_algo"].get(a, 0) + 1
    # 投入したがまだ run が見えていない学習 (猶予の間は動いているものとして数える)
    mine_running = []
    st["our_jobs"] = []                 # このマシンで autorun の学習が動いている (or 起動待ち) のジョブ
    for x in led:
        if x.get("kind") != "train" or x.get("host") != label:
            continue
        if x.get("killed"):             # 手で止めたジョブ (台帳に killed を書いたもの) は数えない
            continue
        run = (matched or {}).get(x.get("job"))
        if run is None:
            age = (now_utc() - parse_dt(x.get("at"))).total_seconds()
            if age < grace_of(x):
                st["pending_train"] += 1
                st["train_eta"].append(now_utc() + datetime.timedelta(seconds=float(x.get("est_sec") or 0)))
                st["our_jobs"].append(x["job"])
                m = re.search(r"--config=(\w+)", x.get("cmd") or "")
                if m:
                    a = m.group(1).lower()
                    st["n_train_algo"][a] = st["n_train_algo"].get(a, 0) + 1
        elif run.get("state") == "running":
            st["our_jobs"].append(x["job"])
            if (run.get("progress") or 0) > 0.01:
                mine_running.append(x)
    st["n_train"] = len(st["train_eta"])
    if h.get("drop"):
        # ssh で届かないマシン: worker が数分おきに PROBE と同じものを status.json に書いている
        ds = drop_status(h)
        st["reachable"] = drop_fresh(ds)
        st["drop_errors"] = ds.get("errors") or []
        if not st["reachable"]:
            return st
        out = ds.get("probe") or ""
    else:
        rc, out, _ = run_on(h, PROBE, timeout=60)
        if rc == 255:
            st["reachable"] = False
            return st
    sec = _sections(out)
    num = lambda xs, k=0: float(xs[k]) if len(xs) > k else None
    try:
        st["n_eval"] = int(num(sec.get("eval", []) or ["0"]))
        cpu, load = num(sec.get("cpu", [])), num(sec.get("load", []))
        if cpu and load is not None:
            st["cpu_count"] = cpu
            st["cpu_free"] = cpu * float(h.get("cpu_target") or 0.8) - load
        mem = [float(x) for x in sec.get("mem", [])]
        if len(mem) == 2:                         # MemTotal, MemAvailable の順
            total, avail = mem
            st["mem_free_mb"] = avail - max(2000.0, 0.1 * total)
    except ValueError:
        pass
    free, util = None, None
    for l in sec.get("gpu", []):
        try:
            used, total, u = [float(x) for x in l.split(",")]
            free = (free or 0) + total - used
            util = max(util or 0, u)
        except ValueError:
            pass
    st["gpu_free_mb"], st["gpu_util"] = free, util
    # autorun の学習 1 本が使う量 (実行役 autorun_train.py から下のプロセス全部の合計)
    if mine_running:
        procs = {}
        for l in sec.get("ps", []):
            parts = l.split(None, 4)
            if len(parts) == 5:
                try:
                    procs[int(parts[0])] = (int(parts[1]), float(parts[2]), float(parts[3]), parts[4])
                except ValueError:
                    pass
        gmem = {}
        for l in sec.get("apps", []):
            try:
                pid, m = [x.strip() for x in l.split(",")]
                gmem[int(pid)] = float(m)
            except ValueError:
                pass
        kids = {}
        for pid, (pp, _c, _r, _a) in procs.items():
            kids.setdefault(pp, []).append(pid)
        for x in mine_running:
            root = [pid for pid, v in procs.items() if "jobs/%s.json" % x["job"] in v[3]]
            if not root:
                continue
            tree, stack = set(), list(root)
            while stack:
                p = stack.pop()
                if p not in tree:
                    tree.add(p)
                    stack += kids.get(p, [])
            st["measured"][x["job"]] = {"cpu": sum(procs[p][1] for p in tree) / 100.0,
                                        "mem": sum(procs[p][2] for p in tree) / 1024.0,
                                        "gpu": sum(gmem.get(p, 0.0) for p in tree)}
    return st


# ---------------------------------------------------------------------------
# 1 本が使う量 (footprint)
# ---------------------------------------------------------------------------
FOOTPRINT = os.path.join(STATE, "footprint.json")
EVAL_CPU = 1.0                  # 評価 1 本 = test.py 1 本 = 1 コア (メモリは環境 1 つ ~0.5GB なので見ない)
# マップごとの (1 機の観測の次元, ノード数 = 行動の数)。onehot_fov で実測 (2026-11-10)
MAP_DIMS = {"map_5x4": (40, 20), "map_8x5": (80, 40), "map_aoba00": (86, 43), "map_aoba01": (36, 18)}
LEARNER_MB = 2500.0             # 学習本体 (torch・CUDA の初期化・モデル) のメモリ
WORKER_MB = 150.0               # parallel runner の環境プロセス 1 つ (環境 1 つは ~100MB を実測)
GPU_BASE_MB = 1500.0            # CUDA のコンテキスト + モデル


def _train_shape(rec):
    cfg, env = rec.get("cfg") or {}, rec.get("env") or {}
    m = re.search(r"(\d+)agent_(map_\w+?)-v", env.get("key", ""))
    n, mp = (int(m.group(1)), m.group(2)) if m else (10, "?")
    return cfg, env, n, mp


def fp_key(rec):
    cfg, _env, n, mp = _train_shape(rec)
    return "train|%s|%s|%s" % (cfg.get("name"), mp, n)


def estimate_train(rec):
    """学習 1 本が使う量の見積もり {cpu, mem, gpu} (設定から計算する).

    メモリ = 学習本体 + リプレイバッファ + 環境プロセス
      リプレイバッファ = buffer_size エピソード x (time_limit+1) ステップ x 1 ステップの大きさ
        1 ステップ = 4 バイト x (観測 N*obs + 状態 N*obs + 選べる行動 N*nodes + 行動 one-hot N*nodes) + 8 バイト x N
        QMIX (buffer 5000) は台数に比例して大きい: 8x5 で 5 台 ~12GB / 10 台 ~24GB、aoba00 7 台 ~18GB
        MAPPO / MAT (buffer 32) は小さい (~0.1GB)
      環境プロセス = parallel runner なら batch_size_run 個 (MAPPO / MAT は 32 個)
    buffer_cpu_only: False ならバッファは GPU に置かれる
    """
    cfg, env, n, mp = _train_shape(rec)
    obs, nodes = MAP_DIMS.get(mp, (90, 45))           # 知らないマップは大きめに見る
    step = 4.0 * (2 * n * obs + 2 * n * nodes) + 8.0 * n
    t = int(env.get("time_limit") or cfg.get("episode_limit") or 500) + 1
    buf_mb = float(cfg.get("buffer_size") or 32) * t * step / 2 ** 20
    parallel = cfg.get("runner") == "parallel"
    workers = int(cfg.get("batch_size_run") or 1) if parallel else 1
    on_gpu = cfg.get("buffer_cpu_only") is False and cfg.get("use_cuda", True)
    mem = LEARNER_MB + (0.0 if on_gpu else buf_mb) + workers * WORKER_MB
    cpu = 1.5 + (min(workers, 32) * 0.25 if parallel else 0.0)   # 環境プロセスは学習の間は待つので 1/4 コアずつ
    gpu = GPU_BASE_MB + (buf_mb if on_gpu else 0.0)
    return {"cpu": cpu, "mem": mem, "gpu": gpu}


def footprint(rec, db):
    """学習 1 本が使う量 {cpu, mem, gpu}.

    同じ (アルゴリズム, マップ, 台数) の実測があればそれ。同じアルゴリズム・マップで台数だけ違う実測があれば、
    見積もりの比 (台数で変わる分) で換算する。どちらも無ければ見積もり。実測を使うときは 1.2 倍の余裕を見る。
    メモリは「実測」と「見積もり (リプレイバッファが埋まりきったとき)」の大きいほう。QMIX はバッファ
    (5000 エピソード) が埋まるにつれて増えるので、学習の初めに測った値だと少なすぎる (2026-11-14)
    """
    est = estimate_train(rec)
    got = db.get(fp_key(rec))
    if got and got.get("n"):
        return {"cpu": got["cpu"] * 1.2, "mem": max(got["mem"] * 1.2, est["mem"]), "gpu": got["gpu"] * 1.2,
                "measured": "same"}
    cfg, _env, n, mp = _train_shape(rec)
    near = [(k, v) for k, v in db.items()
            if k.startswith("train|%s|%s|" % (cfg.get("name"), mp)) and v.get("n") and v.get("est")]
    if not near:
        # 同じマップの実測も無ければ、同じアルゴリズムの別のマップの実測 (見積もりとの比) を使う。
        # 見積もりの CPU (MAPPO 9.5 コア) は実測 (3〜4 コア) よりずっと大きく、これだけで入らなくなるため
        near = [(k, v) for k, v in db.items()
                if k.startswith("train|%s|" % cfg.get("name")) and v.get("n") and v.get("est")]
    if near:
        k, v = min(near, key=lambda kv: abs(int(kv[0].rsplit("|", 1)[1]) - n))
        r = lambda f: (v[f] / max(v["est"][f], 1e-6)) * est[f] * 1.2
        return {"cpu": r("cpu"), "mem": max(r("mem"), est["mem"]), "gpu": r("gpu"), "measured": k}
    return dict(est, measured=None)


def mem_growth(st, recs_by_job, db):
    """このマシンで動いている autorun の学習が、これから増やすメモリの合計 (MB).

    1 本ごとに「最後の見積もり (footprint) − 今の実測」(実測が無ければ見積もり全部)。
    今の空き (mem_free_mb) からこれを引いたものが、本当に使ってよい空き。
    """
    total = 0.0
    # 1 つのジョブに依頼を順番に並べたもの (q19+q20 など) は同じ job が 2 回入るので、1 回だけ数える
    for job in sorted(set(st.get("our_jobs") or [])):
        rec = recs_by_job.get(job)
        if rec is None:
            continue
        full = footprint(rec, db)["mem"]
        now_mb = (st.get("measured", {}).get(job) or {}).get("mem") or 0.0
        total += max(0.0, full - now_mb)
    return total


def update_footprints(states, led, recs_by_job, dry_run):
    """測った量を (アルゴリズム, マップ, 台数) ごとに平均して残す (指数移動平均)."""
    db = load_json(FOOTPRINT, {})
    for st in states.values():
        for job, v in st.get("measured", {}).items():
            rec = recs_by_job.get(job)
            if rec is None:
                continue
            k = fp_key(rec)
            est = estimate_train(rec)
            old = db.get(k)
            if old:
                a = 0.3
                db[k] = {"cpu": (1 - a) * old["cpu"] + a * v["cpu"], "mem": (1 - a) * old["mem"] + a * v["mem"],
                         "gpu": (1 - a) * old["gpu"] + a * v["gpu"], "n": old["n"] + 1, "est": est}
            else:
                db[k] = dict(v, n=1, est=est)
    if not dry_run:
        save_json(FOOTPRINT, db)
    return db


# ---------------------------------------------------------------------------
# 計画の条件
# ---------------------------------------------------------------------------

def cond_key(c):
    return "|".join(str(x) for x in (c.get("plan"), c.get("map"), c.get("agents"), "%g" % float(c.get("t_max_m") or 0),
                                      c.get("setting"), c.get("algo"), c.get("task_arrival"),
                                      c.get("task_assign") or "", c.get("reassign"), c.get("dynamic")))


def cond_id(c):
    return hashlib.sha1(cond_key(c).encode("utf-8")).hexdigest()[:6]


def cond_text(c):
    flag = lambda v: "-" if v is None else ("T" if v else "F")
    return "%s | %s %dagent %gM | %s | %s | %s | %s | re:%s dyn:%s" % (
        c.get("plan"), (c.get("map") or "*").replace("map_", ""), c.get("agents"), c.get("t_max_m"),
        c.get("setting"), c.get("algo"), c.get("task_arrival"), c.get("task_assign") or "TP",
        flag(c.get("reassign")), flag(c.get("dynamic")))


def load_conds(dash):
    paths = [p if os.path.isabs(p) else os.path.join(REPO, p) for p in dash.get("plan_files") or []]
    conds = PLAN.parse_plans(paths)
    for c in conds:
        c["id"] = cond_id(c)
    return conds


def runs_of(cond, dash):
    return [r for r in dash.get("runs") or [] if PLAN.matches(cond, r) and not r.get("excluded")]


def find_conds(conds, words):
    """語をすべて含む条件. 「7台」= 7agent、→ / -> は空白と同じ扱い."""
    norm = lambda s: re.sub(r"\s+", " ", re.sub(r"→|->", " ", s)).strip().lower()
    toks = []
    for w in words:
        w = re.sub(r"(\d+)\s*台", r"\1agent", norm(w))
        toks.append(w)
    out = []
    for c in conds:
        hay = norm(cond_text(c) + " " + c["id"] + " " + (c.get("map") or ""))
        if all(t in hay for t in toks):
            out.append(c)
    return out


# ---------------------------------------------------------------------------
# 依頼
# ---------------------------------------------------------------------------

def load_queue():
    return load_json(QUEUE, [])


def new_req_id(q):
    n = max([int(r["id"][1:]) for r in q if re.match(r"^q\d+$", r.get("id", ""))] or [0])
    return "q%d" % (n + 1)


# ---------------------------------------------------------------------------
# 学習ジョブ (雛形 run の config を写す。seed は書かず、train.py と同じく epymarl に決めさせる)
# ---------------------------------------------------------------------------

def run_records():
    """collect のキャッシュ (run ごとの config.json の中身) を uid で引けるようにする."""
    out = {}
    for r in CR.read_cache(os.path.join(TOOLS, ".run_cache.jsonl")):
        if r.get("uid"):
            out[r["uid"]] = r
    return out


def pick_template(cond, dash, recs):
    """同じ条件の実績 run (done を優先、なければ running) の記録を返す."""
    cands = [r for r in runs_of(cond, dash) if r.get("state") in ("done", "running") and r["uid"] in recs]
    if not cands:
        return None
    cands.sort(key=lambda r: (r.get("state") != "done", -(parse_dt(r.get("start_at")) or now_utc()).timestamp()))
    return recs[cands[0]["uid"]]


LARE_NAME_KEYS = ("pretrained_lare_path_model_name", "finetuning_lare_path_model_name")


def reda_variant_cfg(cfg, cond):
    """計画表の割当の名前 (REDA / REDA_LOW / REDA_PRE ...) に合わせて、REDA の noop と更新回数のキーをそろえる (cfg をその場で直す).

    REDA / REDA-NOJS は noop を選ばせない新しい REDA (reda_allow_noop=False)。REDA_PRE / REDA-NOJS_PRE は
    それまでの REDA (noop あり = キーを書かない)。design/reda_integration.md §5.7.7 (2026-12-07〜)
    2026-12-08〜: REDA / REDA-NOJS は学習の更新回数も REDA_UPD (2500 遷移 × 8 回)。
    REDA_LOW / REDA-NOJS_LOW は noop 禁止・更新はそれまでの 256 × 8 回 (キーを書かない)。design/reda_integration.md §5.8
    """
    ca = str((cond or {}).get("task_assign") or "").upper()
    if ca in ("REDA", "REDA-NOJS"):
        cfg["reda_allow_noop"] = False
        cfg.update(REDA_UPD)
    elif ca.endswith("_LOW"):
        cfg["reda_allow_noop"] = False
        for k in REDA_UPD:
            cfg.pop(k, None)
    elif ca.endswith("_PRE"):
        cfg.pop("reda_allow_noop", None)
        for k in REDA_UPD:
            cfg.pop(k, None)
    return cfg


def template_for(req, cond, dash, recs, by_id):
    """依頼の雛形. 同じ条件の実績が無く、依頼に like (別の条件の id) と lare_model (ファイル名) があれば、
    その条件の雛形の LaRe モデル名だけを差し替えたものを使う (新しい LaRe モデルの最初の 1 本用).

    差し替えた結果が依頼した条件に判定されるかは launch_train の check_command_condition で確かめる。
    """
    rec = pick_template(cond, dash, recs)
    if rec is not None and str((cond or {}).get("task_assign") or "").upper().startswith("REDA"):
        # 同じ条件の run をそのまま雛形にするときも、REDA の更新回数は今の REDA_UPD にそろえる。
        # 前の設定 (32 回) の run が雛形になり、q303 が 32 回のまま起動し直された (2026-12-08)
        rec = dict(rec)
        rec["cfg"] = reda_variant_cfg(dict(rec.get("cfg") or {}), cond)
    if rec is not None or not req.get("like") or not (req.get("lare_model") or req.get("factor_version")
                                                       or req.get("set") or req.get("assigner")
                                                       or req.get("cfg_set")):
        return rec
    base_cond = by_id.get(req["like"])
    base = pick_template(base_cond, dash, recs) if base_cond is not None else None
    if base is None:
        return None
    env = dict(base.get("env") or {})
    # LaRe モデルを差し替えるときは、雛形も LaRe ありでないと意味が無い。割当器だけ替える (--assigner) なら
    # LaRe なしの雛形 (safe) でもよい (2026-11-30)
    if not env.get("use_lare_path") and (req.get("lare_model") or req.get("factor_version")):
        return None
    if req.get("lare_model"):
        for k in LARE_NAME_KEYS:
            if env.get(k):
                env[k] = req["lare_model"]
    # 評価関数の版: 指定 (--factor-version) が優先。無ければ使う LaRe モデルの名前 (_PATH_F2_ など) から。
    # 版 1 は書かない (今までの run と同じコマンドにする)
    ver = req.get("factor_version")
    if ver is None and req.get("lare_model"):
        m = re.search(r"_PATH_F(\d+)_", req["lare_model"])
        ver = int(m.group(1)) if m else 1
    if ver is not None:
        if int(ver) == 1:
            env.pop("lare_path_factor_version", None)
        else:
            env["lare_path_factor_version"] = int(ver)
    # 学習目標: 使う LaRe モデルの名前に TC_ があればタスク完了数 (completion)、無ければ報酬の合計 (return = キーを書かない)。
    # 違うと drp_env の読込で target mismatch で止まる (design/lare_path_target.md)。
    # LaRe モデルを作る run (scratch) は --set lare_path_target=completion で指定する (下の --set が優先)
    if req.get("lare_model"):
        if CR.LARE_TC_RE.search(req["lare_model"]):
            env["lare_path_target"] = "completion"
        else:
            env.pop("lare_path_target", None)
    # --set 名前=値: 雛形の env_args を上書き (台数の違う条件を作るときの env の key など)
    env.update(req.get("set") or {})
    # 割当器: epymarl の task_assigner キー 1 つで選ぶ (tp / hungarian / ppo / reda / reda_nojs / iql。
    # design/reda_integration.md §10.8。2026-12-03〜)。epymarl の run.py がここから train_task_assigner などを作る。
    # 古いキー (train_task_assigner / task_assigner_algo) は epymarl の default.yaml から消えたので、
    # 雛形 (古い run の config) に残っていたら task_assigner に読み替えて外す (残すと sacred が ConfigAddedError で止める)。
    # --assigner があればそれを優先する
    cfg = dict(base.get("cfg") or {})
    old_train = cfg.pop("train_task_assigner", None)
    old_algo = str(cfg.pop("task_assigner_algo", None) or "").lower()
    if "task_assigner" not in cfg:
        if old_train:
            if old_algo == "reda":
                name = "reda_nojs" if str(cfg.get("reda_jumpstart") or "").lower() == "none" else "reda"
            else:
                name = "ppo"
        elif old_algo == "hungarian":
            name = "hungarian"
        else:
            name = "tp"
        cfg["task_assigner"] = name
    assigner = (req.get("assigner") or "").lower()
    if assigner:
        cfg["task_assigner"] = assigner
    if str(cfg.get("reda_jumpstart") or "").lower() == "none":
        # 古い REDA-NOJS の書き方 (reda_jumpstart: none)。今は task_assigner=reda_nojs が手本を外す
        cfg.pop("reda_jumpstart", None)
    # REDA 系は、手本と Q の雑音を減らしきるまでの長さを t_max に対する割合で渡す (train.py と同じ 0.2 が既定)。
    # 渡さないと epymarl の既定 null になり、src/config/default.yaml の 30 万ステップ (30M の 1%) で切れる (2026-12-03)
    if str(cfg.get("task_assigner") or "").lower() in ("reda", "reda_nojs", "iql"):
        for k in ("reda_jumpstart_frac", "reda_noise_frac"):
            if cfg.get(k) is None:
                cfg[k] = 0.2
    # 計画表の REDA / REDA-NOJS は noop を選ばせない新しい REDA (reda_allow_noop=False)、REDA_PRE / REDA-NOJS_PRE は
    # それまでの REDA (noop あり = キーを書かない)。design/reda_integration.md §5.7.7 (2026-12-07〜)
    # 2026-12-08〜: 計画表の REDA / REDA-NOJS は学習の更新回数も元実装並み (REDA_UPD。2500 遷移 × 8 回)。
    # REDA_LOW / REDA-NOJS_LOW は noop 禁止・更新はそれまでの 256 × 8 回 (キーを書かない)。design/reda_integration.md §5.8
    reda_variant_cfg(cfg, cond)
    # --cfg 名前=値: 雛形の epymarl の設定を上書き (REDA の reda_jumpstart_frac を振るときなど。2026-12-03)
    cfg.update(req.get("cfg_set") or {})
    # 学習の長さ: --like の条件と章の t_max が違えば、章の長さにする (端数 50000 などは雛形のまま)。
    # 例: 10M の章の run を雛形に、15M の章 (デコーダの更新を 5M から始める追加学習) を出すとき (2026-11-27)
    want = (cond or {}).get("t_max_m")
    if want and cfg.get("t_max"):
        t = int(cfg["t_max"])
        tail = t - int(round(t / 1e6)) * 1000000
        if int(round(t / 1e6)) != int(round(float(want))):
            cfg["t_max"] = int(round(float(want) * 1e6)) + tail
    # GPU 版にだけある装置の指定。cpu なら外しても同じ (Mac のコードには無く、残すと env の生成で落ちる)
    if env.get("lare_device") in (None, "cpu"):
        env.pop("lare_device", None)
    return dict(base, cfg=cfg, env=env, uid=None)


_YAML_CACHE = {}


def remote_defaults(h, algo):
    """host の学習用リポジトリにある epymarl の既定値 (default + envs/gymma + algs/<algo>)."""
    import yaml
    key = (h["label"], algo)
    if key in _YAML_CACHE:
        return _YAML_CACHE[key]
    if h.get("drop"):
        ec = drop_status(h).get("epymarl_config") or {}
        texts = [ec.get("default"), ec.get("gymma"), (ec.get("algs") or {}).get(algo)]
        if any(t is None for t in texts):
            raise RuntimeError("epymarl config for %s is not in %s's status.json" % (algo, h["label"]))
        d = {}
        for t in texts:
            d.update(yaml.safe_load(t) or {})
        _YAML_CACHE[key] = d
        return d
    base = "%s/src/epymarl/src/config" % h["train_repo"]
    sep = "\n---8<---\n"
    script = "cat %s/default.yaml; printf %s; cat %s/envs/gymma.yaml; printf %s; cat %s/algs/%s.yaml" % (
        base, shlex.quote(sep), base, shlex.quote(sep), base, algo)
    rc, out, err = run_on(h, script, timeout=60)
    parts = out.split(sep.strip("\n"))
    if rc != 0 or len(parts) != 3:
        raise RuntimeError("cannot read epymarl config on %s: %s" % (h["label"], err.strip()[-200:]))
    d = {}
    for p in parts:
        d.update(yaml.safe_load(p) or {})
    _YAML_CACHE[key] = d
    return d


def _fmt(v):
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, (int, float)):
        return repr(v)
    s = str(v)
    if re.search(r"[\s\"'$`\\]", s):
        raise ValueError("value with spaces or quotes cannot be passed safely: %r" % s)
    return '"%s"' % s


def cpu_only(h, rec):
    """この host ではこのアルゴリズムを CPU だけで学習するか (autorun: の cpu_algos: [mappo] など)."""
    algo = ((rec.get("cfg") or {}).get("name") or "").lower()
    return algo in [str(a).lower() for a in (h.get("cpu_algos") or [])]


def host_footprint(h, rec, db):
    """footprint() に、CPU だけで学習する host では GPU を使わないことを反映したもの."""
    fp = footprint(rec, db)
    if cpu_only(h, rec):
        fp = dict(fp, gpu=0.0)
    return fp


# 元実装 (filtered_reda.yaml: 1 エピソードごとに 5 エピソード分の全ステップで 1 回更新) に合わせた REDA の学習量。
# LDRP は 32 エピソード (32 env × 500 ステップ) ごとに update() が 1 回呼ばれるので、元実装と同じ量なら 2500 遷移を 32 回。
# LDRP は総ステップ数が元実装よりずっと多いので、回数は 1/4 の 8 回にする (2026-12-08 ユーザー指示。新しい遷移 16,000 個を平均 1.25 回使う)
REDA_UPD = {"reda_batch_size": 2500, "reda_updates_per_call": 8}


def build_train_command(h, rec):
    """雛形の config から、host の既定値と違う項目だけを並べた epymarl のコマンドを作る.

    既定値 + 並べた項目 = 雛形の config になることを確かめてから返す (違えば例外)。
    """
    if not h.get("python") or not h.get("train_repo"):
        # python の場所が分からないまま作ると "None src/epymarl/..." になり、起動先で即座に落ちる
        raise ValueError("%s: python / train_repo unknown (status.json not readable yet)" % h.get("label"))
    cfg, env = rec.get("cfg") or {}, rec.get("env") or {}
    algo = cfg.get("name")
    defaults = remote_defaults(h, algo)
    denv = defaults.get("env_args") or {}
    if "task_assigner" in cfg and "task_assigner" not in defaults:
        # host のコードが task_assigner キー (2026-12-03〜) より古い。tp はキーを書かなければ同じ挙動
        # (古いコードの既定 = TP) なので外す。ほかの割当器は古いコードでは選べないので止める
        if str(cfg["task_assigner"]).lower() != "tp":
            raise RuntimeError("%s's code has no task_assigner key (needed for %s); run sync-code first"
                               % (h["label"], cfg["task_assigner"]))
        cfg = dict(cfg)
        cfg.pop("task_assigner")
    if cfg.get("reda_allow_noop") is False and "reda_allow_noop" not in defaults:
        # host のコードが reda_allow_noop (2026-12-07〜) より古い。書くと sacred が止め、書かないと noop ありで学習してしまう
        raise RuntimeError("%s's code has no reda_allow_noop key (needed for the new REDA); git pull there first"
                           % h["label"])
    for k in REDA_UPD:
        if cfg.get(k) is not None and k not in defaults:
            # host のコードが REDA の更新回数のキー (2026-12-08〜) より古い。書くと sacred が止め、書かないと更新が少ないまま
            raise RuntimeError("%s's code has no %s key (needed for the REDA with more updates); git pull there first"
                               % (h["label"], k))
    skip = {"seed", "env_args", "name", "env"}
    # t_max はダッシュボードの条件判定に要るので、既定値と同じでも必ず書く
    over = [(k, v) for k, v in sorted(cfg.items())
            if k not in skip and not isinstance(v, (dict, list))
            and (k == "t_max" or k not in defaults or defaults[k] != v)]
    # env_args は train.py と同じく全部書く (ダッシュボードは書かれた値で条件を判定するため)。
    # ただし host の gymma.yaml に無い項目は、雛形が同じマシンの run のときだけ通す
    # (別のマシンのコードにしか無い引数だと、環境の生成で落ちる)
    eover = [(k, v) for k, v in sorted(env.items()) if not isinstance(v, (dict, list))]
    unknown = [k for k, _v in eover if k not in denv]
    if unknown and rec.get("machine") != h["label"]:
        raise RuntimeError("env_args %s are not in %s's gymma.yaml (template is from %s)"
                           % (", ".join(unknown), h["label"], rec.get("machine")))
    # 検算: 既定値に上書きを重ねると雛形と同じになるか
    merged = dict(defaults)
    merged.update(dict(over))
    bad = [k for k, v in cfg.items() if k not in skip and not isinstance(v, (dict, list)) and merged.get(k) != v]
    menv = dict(denv)
    menv.update(dict(eover))
    bad += ["env_args." + k for k, v in env.items() if not isinstance(v, (dict, list)) and menv.get(k) != v]
    if bad:
        raise RuntimeError("template does not round-trip on %s: %s" % (h["label"], ", ".join(bad[:5])))
    toks = ["%s=%s" % (k, _fmt(v)) for k, v in over] + ["env_args.%s=%s" % (k, _fmt(v)) for k, v in eover]
    # --beat-interval: sacred の heartbeat (既定 10 秒) と torch の計算が重なると SIGSEGV / SIGFPE で
    # 落ちることがある (GPU2 の q22, q59 で実測)。host の autorun: に beat_interval: 900 があれば間隔を広げる
    beat = " --beat-interval=%d" % int(h["beat_interval"]) if h.get("beat_interval") else ""
    cmd = "%s src/epymarl/src/main.py --config=%s --env-config=gymma%s with %s" % (
        h["python"], algo, beat, " ".join(toks))
    if cpu_only(h, rec):
        # GPU を見せずに起動する (train.py のコメントにある CPU 実行と同じ)。epymarl は GPU が無いと CPU で動く。
        # host の cpu_algos を消せば元に戻る (一時的な処置, 2026-11-12)
        cmd = 'CUDA_VISIBLE_DEVICES="" ' + cmd
    return cmd


def check_command_condition(cmd, cond, conf):
    """作ったコマンドをダッシュボードと同じ derive() に通し、依頼の条件に判定されるか."""
    rec = CR.parse_train_command(cmd)
    rec.update({"uid": "autorun:check", "machine": "autorun"})
    d = CR.derive(rec, conf.get("stale_minutes") or 90, conf.get("method_tag_by_lare_mode"),
                  conf.get("expected_t_max"), lare_chain=conf.get("lare_chain"))
    return PLAN.matches(cond, d)


def ensure_lare_model(h, env):
    """事前学習した LaRe のモデルを使う学習なら、そのファイルを host に置く (手元の models/ から送る).

    共有フォルダのマシンには直接置けないので、共有フォルダの files/ に置き、
    worker に「train_repo のどこへ写すか」を渡す。返り値: その一覧 (ssh のマシンでは空)
    """
    names = []
    if env.get("use_lare_path") and env.get("use_pretrained_lare_path"):
        names.append(env.get("pretrained_lare_path_model_name"))
    if env.get("use_lare_path") and env.get("use_finetuning_lare_path"):
        names.append(env.get("finetuning_lare_path_model_name"))
    # 環境 (drp_env) が事前学習モデルを読むのは src/lare/path/models/ だけ。checkpoints/ にあっても読まない。
    # そこで「host の models/ にある」まで揃えてから起動する (2026-11-14: 以前は checkpoints/ にあれば良しとしていた)
    #   1. host の models/ にある            → そのまま
    #   2. この Mac の models/ にある         → host の models/ へ送る
    #   3. host の checkpoints/ にだけある    → host の中で checkpoints/ から models/ へコピー
    #      (その LaRe モデルを作った学習が host で終わったばかりで、まだこの Mac に回収されていないとき)
    #   どれでもなければ、まだ使えないので投入しない (次の tick で見直す)
    attach = []
    if h.get("drop"):
        ds = drop_status(h)
        new_worker = "lare_checkpoints" in ds        # 新しい worker は models/ と checkpoints/ を分けて知らせる
        have = set(ds.get("lare_models") or []) if new_worker else set()
        ckpt = set(ds.get("lare_checkpoints") or [])
        copy = []
        for n in [x for x in names if x and x not in have]:
            local = os.path.join(REPO, "src", "lare", "path", "models", n)
            if os.path.exists(local):
                drop_put(h, "files", n, src=local)
                attach.append({"src": "files/" + n, "dest": "src/lare/path/models/" + n})
            elif n in ckpt:
                copy.append(n)
            else:
                raise RuntimeError("LaRe model %s is not in %s's models/ nor in this Mac's models/ (not ready yet)"
                                   % (n, h["label"]))
        return {"files": attach, "copy_lare_from_checkpoints": copy}
    for n in [x for x in names if x]:
        lp = "%s/src/lare/path" % h["train_repo"]
        q = shlex.quote(n)
        rc, out, _ = run_on(h, "if [ -s %s/models/%s ]; then echo models; elif [ -s %s/checkpoints/%s ]; then echo ckpt; fi"
                            % (lp, q, lp, q))
        where = out.strip()
        if where == "models":
            continue
        local = os.path.join(REPO, "src", "lare", "path", "models", n)
        if os.path.exists(local):
            rsync_to(h, [local], "%s/models/" % lp)
        elif where == "ckpt":
            rc, _, err = run_on(h, "cp -n %s/checkpoints/%s %s/models/%s" % (lp, q, lp, q))
            if rc != 0:
                raise RuntimeError("cannot copy LaRe model %s into models/ on %s: %s" % (n, h["label"], err.strip()))
        else:
            raise RuntimeError("LaRe model %s is not on %s nor in this Mac's models/ (not ready yet)" % (n, h["label"]))
    return {"files": [], "copy_lare_from_checkpoints": []}


def launch_train(h, req, cond, rec, conf, dry_run, mem_mb=None):
    cmd = build_train_command(h, rec)
    if not check_command_condition(cmd, cond, conf):
        raise RuntimeError("generated command is not judged as the requested condition")
    job_id = "%s_%s_%s" % (req["id"], h["label"], time.strftime("%m%d%H%M%S"))
    if dry_run:
        return {"cmd": cmd, "job": job_id}
    attach = ensure_lare_model(h, rec.get("env") or {})
    if h.get("drop"):
        # worker が拾って autorun_train.py で起動する (ssh のマシンと同じ ~/.ldrp/autorun/jobs/<id>.json に写す)
        drop_put(h, "inbox", job_id + ".json", {"id": job_id, "kind": "train", "commands": [cmd],
                                                "max_processes": 1, "files": attach["files"],
                                                "copy_lare_from_checkpoints": attach["copy_lare_from_checkpoints"]})
        return {"cmd": cmd, "job": job_id, "code": drop_status(h).get("train_head")}
    run_on(h, "mkdir -p ~/%s/jobs ~/%s/logs" % (REMOTE_DIR, REMOTE_DIR))
    rsync_to(h, [os.path.join(TOOLS, "autorun_train.py")], "~/%s/" % REMOTE_DIR if not h["local"]
             else os.path.expanduser("~/%s/" % REMOTE_DIR))
    job = {"id": job_id, "commands": [cmd], "max_processes": 1}
    if mem_mb is not None:
        job["mem_mb"] = round(mem_mb)       # 最後まで膨らんだときの見積もり (GPU 側の控えの worker が見る)
    rc, _, err = run_on(h, "cat > ~/%s/jobs/%s.json" % (REMOTE_DIR, job_id), stdin=json.dumps(job))
    if rc != 0:
        raise RuntimeError("cannot write job on %s: %s" % (h["label"], err.strip()))
    # { ... & } で nohup だけを背後に回す。`a && b > out &` と書くと && の列全体が背後のシェルになり、
    # そのシェルが ssh の出力をつかんだまま残るので、ssh がジョブの終わりまで戻らない (2026-11-11 GPU1 で実測)
    script = ("cd %s && { nohup %s ~/%s/autorun_train.py ~/%s/jobs/%s.json > ~/%s/logs/%s.out 2>&1 < /dev/null & }"
              % (shlex.quote(h["train_repo"]), h["python"], REMOTE_DIR, REMOTE_DIR, job_id, REMOTE_DIR, job_id))
    rc, _, err = run_on(h, script)
    if rc != 0:
        raise RuntimeError("launch failed on %s: %s" % (h["label"], err.strip()))
    rc, head, _ = run_on(h, "cd %s && git rev-parse --short HEAD 2>/dev/null; git status --porcelain 2>/dev/null | wc -l"
                         % shlex.quote(h["train_repo"]))
    return {"cmd": cmd, "job": job_id, "code": " ".join(head.split())}


# ---------------------------------------------------------------------------
# 評価ジョブ
# ---------------------------------------------------------------------------

def eval_targets(req, conds, dash):
    """評価の依頼が対象にする done の run: uid -> {map, n, assign}."""
    out = {}
    uids = set(req.get("uids") or [])
    for c in conds:
        if c["id"] not in (req.get("conds") or []) and not uids:
            continue
        for r in runs_of(c, dash):
            if r.get("state") != "done" or (uids and r["uid"] not in uids):
                continue
            out[r["uid"]] = {"map": r["map"], "n": int(r["agents"]),
                             # REDA_PRE / REDA_LOW は表示だけの印。評価の割当器名は reda (CR.assign_impl)
                             "assign": (CR.assign_impl(r.get("task_assign")) or "TP").lower()}
    return out


def eval_jobs(req, conds, dash, finished, python):
    runs = eval_targets(req, conds, dash)
    arr = req.get("arrivals") or EV.ARRIVALS
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):        # 「未公開」などの細かい表示は要らない
        return EV.make_jobs(runs, "~/LDRP_models", arrivals_by_map=arr,
                            exec_reassign=req.get("reassign"), finished=finished, python=python)


# 評価のコードの写し (2026-12-02〜)。評価のたびに手元の作業中のファイルを送ると、入力途中のコード
# (REDA の reda.py など) が評価に混ざって評価ごと落ちる (12-01 の q234・q235)。そこで評価で送るのはモデルだけにし、
# コードは `autorun.py sync-code` を実行したときにだけ、この写しを作って各マシンへ送る
CODE_FROZEN = os.path.join(STATE, "code_frozen")


def frozen_code():
    """sync-code で作った評価のコードの写しの場所。無ければ止める (黙って作業中のコードを送らない)."""
    if not os.path.exists(os.path.join(CODE_FROZEN, "test.py")):
        raise RuntimeError("no evaluation code snapshot yet; run: python tools/autorun.py sync-code")
    return CODE_FROZEN


def push_eval_code(h):
    """写し (CODE_FROZEN) を host の eval_repo に送る (sync-code のときだけ呼ぶ)."""
    root = frozen_code()
    if h["local"] and os.path.realpath(h["eval_repo"]) == os.path.realpath(REPO):
        return
    ex = []
    for e in SYNC_EXCLUDES:
        ex += ["--exclude", e]
    rsync_to(h, [root + "/"], h["eval_repo"] + "/", extra=ex)
    check_eval_code(h)


def check_eval_code(h):
    """host の eval_repo の評価のコードが、写し (sync-code で送ったもの) と同じか確かめる."""
    if h["local"] and os.path.realpath(h["eval_repo"]) == os.path.realpath(REPO):
        return
    root = frozen_code()
    local = eval_code_hashes(root)
    files = eval_code_files(root)
    rc, out, _ = run_on(h, "cd %s && md5sum %s" % (shlex.quote(h["eval_repo"]), " ".join(files)))
    remote = dict((l.split()[1], l.split()[0]) for l in out.splitlines() if len(l.split()) == 2)
    bad = [p for p in files if remote.get(p) != local[p]]
    if bad:
        raise RuntimeError("evaluation code on %s differs from the snapshot: %s "
                           "(run: python tools/autorun.py sync-code)" % (h["label"], ", ".join(bad)))


def sync_eval_code(h):
    """評価の投入時: コードは送らず、host のコードが写しと同じかだけ確かめる (2026-12-02〜)."""
    check_eval_code(h)


def eval_code_hashes(root=REPO):
    out = {}
    for p in eval_code_files(root):
        with open(os.path.join(root, p), "rb") as f:
            out[p] = hashlib.md5(f.read()).hexdigest()
    return out


def code_bundle(h):
    """評価のコード (ssh のマシンに rsync するのと同じ範囲) を tar.gz にして共有フォルダの files/ に置く.

    中身が同じなら作り直さない (名前 = 中身のハッシュ)。古い束は 2 つだけ残して消す。返り値: files/ からの名前
    """
    stage = os.path.join(STATE, "code_stage")
    ex = []
    for e in SYNC_EXCLUDES:
        ex += ["--exclude", e]
    # 作業中のファイルではなく、sync-code で作った写しから束を作る (2026-12-02〜)
    subprocess.run(["rsync", "-a", "--delete"] + ex + [frozen_code() + "/", stage + "/"], check=True,
                   capture_output=True, timeout=600)
    m = hashlib.md5()
    for dp, dns, fns in sorted(os.walk(stage)):
        dns.sort()
        for fn in sorted(fns):
            p = os.path.join(dp, fn)
            m.update(os.path.relpath(p, stage).encode("utf-8"))
            with open(p, "rb") as f:
                m.update(hashlib.md5(f.read()).digest())
    name = "code_%s.tar.gz" % m.hexdigest()[:12]
    files = os.path.join(h["drop_dir"], "files")
    if not os.path.exists(os.path.join(files, name)):
        tmp = os.path.join(STATE, name)
        # COPYFILE_DISABLE: Mac の tar が ._ で始まる属性ファイルを混ぜないようにする
        subprocess.run(["tar", "-czf", tmp, "-C", stage, "."], check=True, capture_output=True,
                       env=dict(os.environ, COPYFILE_DISABLE="1"), timeout=600)
        drop_put(h, "files", name, src=tmp)
        os.remove(tmp)
        olds = sorted(glob.glob(os.path.join(files, "code_*.tar.gz")), key=os.path.getmtime)[:-2]
        for p in olds:
            os.remove(p)
    return name


def launch_eval(h, req, jobs, n_par, dry_run):
    job_id = "%s_%s_%s" % (req["id"], h["label"], time.strftime("%m%d%H%M"))
    if dry_run:
        return {"job": job_id, "models": [j["name"] for j in jobs]}
    if h.get("drop"):
        # コードの束・モデル・ジョブを共有フォルダに置き、worker に展開と起動を任せる
        code = code_bundle(h)
        place = []
        for j in jobs:
            for (src, _d), rel in zip(j["files"], j["dirs"]):
                sub = "files/models/" + rel.replace("/", "_")
                drop_put(h, sub, j["name"], src=src)
                place.append({"src": sub + "/" + j["name"], "dest": rel + "/" + j["name"]})
        drop_put(h, "inbox", job_id + ".json", {
            "id": job_id, "kind": "eval", "code": "files/" + code, "eval_hashes": eval_code_hashes(frozen_code()),
            "files": place, "jobs": [dict(j, files=[]) for j in jobs], "n_par": n_par, "host": h["label"]})
        return {"job": job_id, "models": [j["name"] for j in jobs]}
    sync_eval_code(h)
    for j in jobs:                                          # モデルを評価側の名前のまま置く
        for (src, d), rel in zip(j["files"], j["dirs"]):
            if h["local"]:
                if not EV.place(src, os.path.join(h["eval_repo"], rel), j["name"]):
                    raise RuntimeError("a different file named %s is already in %s" % (j["name"], rel))
            else:
                # rsync は置き場の親フォルダまでは作らない (models/safe/ が無いマシンで失敗する)
                run_on(h, "mkdir -p %s" % shlex.quote("%s/%s" % (h["eval_repo"], rel)))
                rsync_to(h, [src], "%s/%s/" % (h["eval_repo"], rel))
    payload = [dict(j, files=[]) for j in jobs]
    rc, _, err = run_on(h, "mkdir -p ~/%s/jobs && cat > ~/%s/jobs/%s.json" % (REMOTE_DIR, REMOTE_DIR, job_id),
                        stdin=json.dumps(payload))
    if rc != 0:
        raise RuntimeError("cannot write job on %s: %s" % (h["label"], err.strip()))
    script = ("cd %s && mkdir -p logs && { CUDA_VISIBLE_DEVICES= nohup %s -u tools/eval_lare_factor.py "
              "--jobs-file ~/%s/jobs/%s.json -j %d --tag %s --host %s > logs/autorun_%s.out 2>&1 < /dev/null & }"
              % (shlex.quote(h["eval_repo"]), h["python"], REMOTE_DIR, job_id, n_par, job_id,
                 shlex.quote(h["label"]), job_id))
    rc, _, err = run_on(h, script)
    if rc != 0:
        raise RuntimeError("launch failed on %s: %s" % (h["label"], err.strip()))
    return {"job": job_id, "models": [j["name"] for j in jobs]}


# ---------------------------------------------------------------------------
# 所要時間の見積もり
# ---------------------------------------------------------------------------

def train_rates(dash):
    """(machine, algo, map, agents) -> steps/秒 (実績の中央値)."""
    acc = {}
    for r in dash.get("runs") or []:
        st, t = parse_dt(r.get("start_at")), r.get("t_last")
        end = parse_dt(r.get("stop_at")) if r.get("state") == "done" else parse_dt(r.get("last_seen"))
        if not st or not end or not t or (end - st).total_seconds() < 3600:
            continue
        acc.setdefault((r.get("machine"), r.get("algo"), r.get("map"), r.get("agents")), []).append(
            t / (end - st).total_seconds())
    return dict((k, statistics.median(v)) for k, v in acc.items())


def train_sec(rates, host, rec):
    cfg = rec.get("cfg") or {}
    key = (cfg.get("env_args") or rec.get("env") or {}).get("key", "")
    m = re.search(r"(\d+)agent_(map_\w+?)-v", key)
    n, mp = (int(m.group(1)), m.group(2)) if m else (None, None)
    algo, t_max = cfg.get("name"), float(cfg.get("t_max") or 0)
    r = rates.get((host, algo, mp, n))
    if r is None:                           # 同じマシン・マップの別台数 (台数に反比例とみなす)
        near = [(k[3], v) for k, v in rates.items() if k[:3] == (host, algo, mp) and k[3]]
        if near and n:
            r = statistics.median(v * k / n for k, v in near)
    if r is None:                           # 別のマシンの同じ条件
        same = [v for k, v in rates.items() if k[1:] == (algo, mp, n)]
        r = statistics.median(same) if same else DEFAULT_RATE
    return t_max / max(r, 1.0)


# ---------------------------------------------------------------------------
# tick: 依頼を見て投入する
# ---------------------------------------------------------------------------

def fits(st, fp, h):
    """1 本が使う量 fp がマシンの空きに収まるか. 測れていない資源 (None) は見ない."""
    if st["cpu_free"] is not None and st["cpu_free"] < fp["cpu"]:
        return False
    if st["mem_free_mb"] is not None and st["mem_free_mb"] < fp["mem"]:
        return False
    if st["gpu_free_mb"] is not None and fp["gpu"] and st["gpu_free_mb"] < fp["gpu"]:
        return False
    return True


def take(st, fp):
    """投入した分だけ空きを減らす (同じ tick で続けて入れるときのため)."""
    for k, f in (("cpu_free", "cpu"), ("mem_free_mb", "mem"), ("gpu_free_mb", "gpu")):
        if st.get(k) is not None:
            st[k] -= fp[f]


# ---------------------------------------------------------------------------
# 控え (standby, 2026-11-18〜): 司令塔 (白) が寝ている・外出していても、GPU が自分で次の学習を入れる
#
#   白の tick (GPU に届くとき)
#     1. GPU の ~/.ldrp/autorun/commander_seen を新しくし (= 司令塔がいる印)、
#        GPU が自分で起動した記録 (standby_started.jsonl) を読んで台帳に取り込む
#     2. 通常どおり投入する
#     3. まだ入っていない学習のうち先頭から数件を、その GPU の控え (standby.json) に書く
#        (1 つのジョブは 1 台の GPU の控えにだけ載せる)
#   GPU の autorun_standby.py (cron 5 分おき)
#     commander_seen が 30 分以上古い (= 白が来ていない) ときだけ、控えを先頭から、今の空き
#     (本数・メモリ・CPU) に入る分を 1 回に 1 本起動し、standby_started.jsonl に残す
#   二重投入を防ぐため、白から届かない GPU の控えに載っているジョブは、控えを書いてから
#   autorun_standby_lease_hours (既定 24 時間) の間は他のマシンに入れない。GPU 側もその期限を
#   過ぎた控えは起動しない
# ---------------------------------------------------------------------------
STANDBY_STATE = os.path.join(STATE, "standby.json")    # 白側の写し: label -> {"at", "jobs": [...]}
STANDBY_ABSENT_SEC = 30 * 60


def standby_hosts(conf):
    """控えを置く host (ssh で届く Linux のマシンで、autorun.standby が 1 以上)."""
    return [h for h in hosts_of(conf) if h.get("enabled") and not h.get("drop") and not h["local"]
            and int(h.get("standby") or 0) > 0]


def standby_lease_sec(conf):
    return float(conf.get("autorun_standby_lease_hours") or 24) * 3600


def _standby_shell(inner):
    """~/.ldrp/autorun で、GPU 側の worker と同じロック (standby.lock) を取って inner を実行するシェル."""
    d = "~/%s" % REMOTE_DIR
    return ("mkdir -p %s && cd %s && if command -v flock >/dev/null 2>&1; then flock standby.lock sh -c %s; "
            "else sh -c %s; fi" % (d, d, shlex.quote(inner), shlex.quote(inner)))


def standby_always(conf):
    """白は控えを配るだけで、学習の起動は各マシンが控えから行う方式か (design/standby_always.md)."""
    return bool(conf.get("autorun_standby_always"))


def _import_gpu_started(h, out, known, say):
    """GPU の standby_started.jsonl の中身 (out) のうち、台帳に無いものを取り込む. 返り値: 取り込んだジョブ id."""
    got = set()
    for line in out.splitlines():
        try:
            x = json.loads(line)
        except ValueError:
            continue
        if not isinstance(x, dict) or not x.get("job") or x["job"] in known:
            continue
        rec = {"kind": "train", "req": x.get("req"), "host": h["label"], "cond": x.get("cond"),
               "job": x["job"], "cmd": x.get("cmd"), "code": None, "est_sec": x.get("est_sec"),
               "grace": LAUNCH_GRACE_SEC, "at": x.get("at"), "by": "standby"}
        ledger_add(rec)
        known.add(x["job"])
        got.add(x["job"])
        say("[autorun] %s started %s from its standby (at %s)"
            % (h["label"], x.get("req"), fmt_dt(parse_dt(x.get("at")))))
    return got


def standby_sync(hosts, say, dry_run):
    """司令塔がいる印を GPU に付け、GPU が自分で起動した学習を台帳に取り込む. 返り値: 届いた host の label."""
    reached = set()
    known = set(x.get("job") for x in ledger())
    for h in hosts:
        inner = ("true" if dry_run else "touch commander_seen") + "; cat standby_started.jsonl 2>/dev/null; true"
        rc, out, _ = run_on(h, _standby_shell(inner), timeout=60)
        if rc != 0:
            continue
        reached.add(h["label"])
        if not dry_run:
            _import_gpu_started(h, out, known, say)
    return reached


def drop_always_ok(h):
    """共有フォルダのマシンの worker が控えの常時起動に対応しているか (status.json の standby_always).

    status.json が読めない (iCloud の同期中など) ときは、前回この方式で控えを書いていればそのまま対応とみなす。
    1 回読めなかっただけで前の方式に書き換えると、外し中の記録を失う (2026-11-29 の q193)。"""
    st = drop_status(h)
    if st:
        return bool(st.get("standby_always"))
    return bool((load_json(STANDBY_STATE, {}).get(h["label"]) or {}).get("always"))


def standby_owned(conf, sb_hosts, sb_reached, dsb_hosts):
    """控えの常時起動で、今どこかのマシンの控えに載っている (= そのマシンが起動しうる) 学習: 鍵 -> label.

    鍵は「依頼 id#何本目」。鍵の無い古い控え (前の方式で書いたもの) は「依頼 id#*」(その依頼の残りの先頭) にする。
    前の方式の控えは、白から届かない GPU のもの (留守と思って起動しうる) だけを数える。"""
    saved = load_json(STANDBY_STATE, {})
    lease = standby_lease_sec(conf)
    known = set(x.get("job") for x in ledger())
    out = {}

    def add(lab, entries):
        for j in entries:
            if j.get("job") in known:
                continue
            out.setdefault(j.get("key") or "%s#*" % j.get("req"), lab)

    for h in list(sb_hosts) + list(dsb_hosts):
        rec = saved.get(h["label"]) or {}
        at = parse_dt(rec.get("at"))
        if at is None or (now_utc() - at).total_seconds() >= lease:
            continue
        if rec.get("always"):
            add(h["label"], (rec.get("jobs") or []) + (rec.get("releasing") or []))
        else:
            add(h["label"], rec.get("releasing") or [])        # 前の方式に戻した直後の外し中
            if h in sb_hosts and h["label"] not in sb_reached:
                add(h["label"], rec.get("jobs") or [])
    return out


def standby_held(hosts, reached, conf):
    """白から届かない GPU の控えに載っていて、まだ期限内のジョブ: 依頼 id -> 本数 (他のマシンに入れない)."""
    held = {}
    saved = load_json(STANDBY_STATE, {})
    lease = standby_lease_sec(conf)
    for h in hosts:
        if h["label"] in reached:
            continue
        rec = saved.get(h["label"]) or {}
        at = parse_dt(rec.get("at"))
        if at is None or (now_utc() - at).total_seconds() >= lease:
            continue
        for j in rec.get("jobs") or []:
            held[j["req"]] = held.get(j["req"], 0) + 1
    return held


def standby_write(hosts, reached, units, conf, fpdb, rates, say, taken=None, plan=None):
    """まだ入っていない学習を、届いた GPU の控えに書く (units は順番どおり。launched のものは除く).
    返り値: 控えに載せた単位の番号 (共有フォルダのマシンの控えと重ねないため)."""
    saved = load_json(STANDBY_STATE, {})
    taken = set() if taken is None else taken      # 控えに載せた単位 (1 つの単位は 1 台にだけ)
    model_ok = {}
    always = standby_always(conf)
    order_h = sorted((h for h in hosts if h["label"] in reached),
                     key=lambda h: (int(h.get("train_priority") or 0), hosts.index(h)))
    for h in order_h:
        jobs = []
        cap = int(h.get("standby") or 0)
        # 控えの常時起動: 同じマシンに載せ続ける学習はジョブ id を変えない (GPU は起動済みを id で見分ける)
        prev_ids = dict((j.get("key") or "%s#*" % j.get("req"), j["job"])
                        for j in (saved.get(h["label"]) or {}).get("jobs") or [])
        for i, u in enumerate(units):
            if len(jobs) >= cap:
                break
            if plan is not None and i not in plan.get(h["label"], ()):
                continue                    # 控えの割り振り (standby_plan) で別のマシンに配った
            if u["kind"] != "train" or u.get("launched") or i in taken or u["req"].get("series"):
                continue
            if u["req"].get("machines") and h["label"] not in u["req"]["machines"]:
                continue
            if int(h.get("max_train") or 0) <= 0:
                continue
            fp = host_footprint(h, u["rec"], fpdb)
            try:
                cmd = build_train_command(h, u["rec"])
                if not check_command_condition(cmd, u["cond"], conf):
                    continue
                env = u["rec"].get("env") or {}
                key = (h["label"], env.get("pretrained_lare_path_model_name"),
                       env.get("finetuning_lare_path_model_name"))
                if key not in model_ok:
                    try:
                        ensure_lare_model(h, env)       # LaRe のモデルを GPU の models/ に揃えておく
                        model_ok[key] = True
                    except Exception:
                        model_ok[key] = False
                if not model_ok[key]:
                    continue
            except Exception:
                continue
            rid = u["req"]["id"]
            job_id = "%s_%s_%s_s%d" % (rid, h["label"], time.strftime("%m%d%H%M%S"), len(jobs))
            if always and u.get("owned_by") == h["label"]:
                job_id = prev_ids.get(u.get("key")) or prev_ids.get("%s#*" % rid) or job_id
            jobs.append({"job": job_id, "key": u.get("key"),
                         "req": rid, "cond": u["cond"]["id"], "cmd": cmd,
                         "algo": str((u["rec"].get("cfg") or {}).get("name") or "").lower(),
                         "mem_mb": round(fp["mem"]), "cpu": round(fp["cpu"], 2),
                         "est_sec": train_sec(rates, h["label"], u["rec"])})
            taken.add(i)
        at = now_utc().isoformat()
        body = {"at": at, "lease_sec": standby_lease_sec(conf), "absent_sec": STANDBY_ABSENT_SEC,
                "host": h["label"], "python": h["python"], "train_repo": h["train_repo"],
                "max_train": int(h.get("max_train") or 0), "mem_reserve_mb": h.get("mem_reserve_mb"),
                "cpu_target": float(h.get("cpu_target") or 0.8), "trust_max_train": bool(h.get("trust_max_train")),
                "max_train_by_algo": h.get("max_train_by_algo") or {}, "jobs": jobs}
        if always:
            body["always"] = True               # 白がいても GPU が控えから起動する
        try:
            rsync_to(h, [os.path.join(TOOLS, "autorun_train.py"), os.path.join(TOOLS, "autorun_standby.py")],
                     "~/%s/" % REMOTE_DIR)
        except Exception as e:
            say("[autorun] standby: cannot copy the worker to %s: %s" % (h["label"], e))
            continue
        if always:
            # ロックを取って「起動済みを読む → 控えを書く」を 1 回で行う (外した学習をその間に起動されないように)。
            # autorun_standby.py が自分でロックを取るので _standby_shell (ロック付き) では包まない
            rc, out, err = run_on(h, "cd ~/%s && %s autorun_standby.py --replace" % (REMOTE_DIR, h["python"]),
                                  stdin=json.dumps(body, ensure_ascii=False), timeout=60)
        else:
            inner = "cat > standby.json.tmp && mv standby.json.tmp standby.json"
            rc, out, err = run_on(h, _standby_shell(inner), stdin=json.dumps(body, ensure_ascii=False), timeout=60)
        if rc != 0:
            say("[autorun] standby: cannot write on %s: %s" % (h["label"], err.strip()[:200]))
            continue
        if always:
            started = _import_gpu_started(h, out, set(x.get("job") for x in ledger()), say)
            done = set()
            for line in out.splitlines():
                try:
                    done.add(json.loads(line).get("job"))
                except (ValueError, AttributeError):
                    pass
            jobs = [j for j in jobs if j["job"] not in done and j["job"] not in started]
        # GPU の crontab に worker を登録 (登録済みなら何もしない)。cron が動いていなければ知らせる
        line = ("*/5 * * * * %s $HOME/%s/autorun_standby.py >> $HOME/%s/standby.log 2>&1"
                % (h["python"], REMOTE_DIR, REMOTE_DIR))
        rc, out, err = run_on(h, "(crontab -l 2>/dev/null | grep -q autorun_standby.py) || "
                                 "{ (crontab -l 2>/dev/null; echo %s) | crontab - && echo installed; }; "
                                 "pgrep -x cron >/dev/null || pgrep -x crond >/dev/null || echo no-cron"
                              % shlex.quote(line), timeout=60)
        if "installed" in out:
            say("[autorun] standby: registered the worker in %s's crontab" % h["label"])
        if rc != 0 or "no-cron" in out:
            say("[autorun] standby: WARNING cron is not running on %s (the standby is never started there): %s"
                % (h["label"], (err or out).strip()[:200]))
        saved[h["label"]] = {"at": at, "jobs": [{"job": j["job"], "req": j["req"], "key": j.get("key")}
                                                for j in jobs]}
        if always:
            saved[h["label"]]["always"] = True
        if jobs:
            say("[autorun] standby on %s (%s): %s"
                % (h["label"], "the machine starts these itself as soon as a slot is free" if always
                   else "started there only if the commander is away", ", ".join(j["req"] for j in jobs)))
    save_json(STANDBY_STATE, saved)
    return taken


# ---------------------------------------------------------------------------
# 共有フォルダのマシン (黒・M2) の控え (2026-11-28〜)。GPU の控えと同じ考え方を共有フォルダで行う
#
#   白の tick
#     1. <drop_dir>/commander_seen.json を新しくする (= 司令塔がいる印。iCloud で届く)
#     2. worker が控えから自分で起動したジョブ (<drop_dir>/started/<job>.json) を台帳に取り込む
#     3. 通常どおり投入する
#     4. まだ入っていない学習のうち先頭から数件を、ジョブの形のまま <drop_dir>/standby/ に置く
#        (GPU の控えに載せたものとは重ねない)
#   worker (tools/autorun_worker.py, 5 分おき)
#     commander_seen.json が DROP_ABSENT_SEC より古い (= 白が来ていない) ときだけ、控えを先頭から見て、
#     本数 (max_train / max_train_by_algo) に入る最初の 1 本を started/ に移して起動する
#   白が留守から戻った直後は、worker が起動した記録が iCloud でまだ届いていないことがある。そこで
#   戻ってから DROP_RETURN_HOLD_SEC の間は、控えに載っていた依頼を他のマシンに入れず、控えも書き換えない
# ---------------------------------------------------------------------------
DROP_ABSENT_SEC = 60 * 60           # これより長く白の印が新しくならなければ、worker が控えを起動してよい
DROP_RETURN_HOLD_SEC = 30 * 60      # 留守から戻った直後に、控えを据え置く長さ (iCloud の同期待ち)
LAST_TICK = os.path.join(STATE, "last_tick.json")


STANDBY_MOVE_MARGIN_SEC = 3600     # 控えに載っている学習を別のマシンへ移すのは、これ以上早く空くときだけ
STANDBY_MOVE_SOON_SEC = 30 * 60    # かつ、移す先の枠がこの時間以内に空くときだけ


def _slot_times(h, st):
    """そのマシンの学習枠ごとの「空く時刻」(昇順)。動いている学習の終了予定から作る.

    枠より多く動いているときは、枠の数だけ残るところまで終わった時刻から空く。"""
    cap = int(h.get("max_train") or 0)
    now = now_utc()
    # 終了予定を過ぎてもまだ動いている学習は「あと 1 時間」とみなす。今すぐ空くと扱うと、毎 tick そのマシンへ
    # 控えを移そうとして、移す先に新しく載せない決まりのせいで控えが空のまま続く (2026-11-29 の M2 で実測)
    overdue = now + datetime.timedelta(hours=1)
    etas = sorted((e if e > now else overdue) for e in ((st or {}).get("train_eta") or []) if e is not None)
    if cap <= 0:
        return []
    if len(etas) >= cap:
        return etas[len(etas) - cap:]
    return [now] * (cap - len(etas)) + etas


def standby_plan(gpu_hosts, reached, drop_hosts, holding, units, conf, states=None, rates=None):
    """控えに載せる学習を、マシンの学習枠 (max_train) に比例するように順番に配る (2026-11-28).

    前は GPU の控えから先に埋めていたので、件数を増やすと 1 台 (GPU1) が全部取り、留守の間に
    黒・M2 が空いたままになった。先頭の学習から順に、「控えの数 / 学習枠」が一番小さいマシンへ配る
    (同じなら train_priority の小さいほう)。返り値: label -> 単位の番号の集合.

    states と rates があれば (2026-11-29〜) 進捗で配る: 各マシンの学習枠が空く時刻を、動いている学習の
    終了予定から見積もり、先頭の学習から順に「いちばん早く枠が空くマシン」へ配る。配った学習の所要時間
    (train_sec) だけ、その枠が次に空く時刻を進める。白を開いている間は tick ごとに最新の進捗で配り直す。

    控えの常時起動では、持ち主のいる単位 (u["owned_by"]) はそのマシンにしか配らない。配られなければ
    (優先度が下がって枠からあふれた等) そのマシンの控えから外れ、外し終わった次の tick から他に配れる。"""
    cand = [h for h in gpu_hosts if h["label"] in reached]
    if not holding:
        cand += drop_hosts
    load = dict((h["label"], 0) for h in cand)
    plan = dict((h["label"], set()) for h in cand)
    by_eta = states is not None and rates is not None
    slots = dict((h["label"], _slot_times(h, states.get(h["label"]))) for h in cand) if by_eta else {}
    # 移す途中の学習の行き先。この tick ではそのマシンに後ろの学習を新しく載せない (載せると、移す学習が
    # 次の tick で載るより先に、後ろの学習を起動してしまう)。すでに載っている学習はそのまま
    # (外すと、外れた学習がまた別のマシンへ移り、配り直しが連鎖して控えが落ち着かない。2026-11-29 実測)
    blocked = set()
    # 共有フォルダのマシンの控えから外し中の学習は、外し終わるまでどこにも配らない
    # (外し中のまま元のマシンに配り直すと、別の id で載せ直して控えが揺れる)
    saved_rel = load_json(STANDBY_STATE, {})
    releasing = set()
    for h in drop_hosts:
        for j in (saved_rel.get(h["label"]) or {}).get("releasing") or []:
            releasing.add(j.get("key") or "%s#*" % j.get("req"))
    for i, u in enumerate(units):
        if u["kind"] != "train" or u.get("launched") or u["req"].get("series"):
            continue
        if u.get("key") in releasing or "%s#*" % u["req"]["id"] in releasing:
            continue
        if u.get("owned_by") is not None and u["owned_by"] not in plan:
            # 持ち主が今回配り直せないマシン (白から届かない GPU・据え置き中など) の学習は、そのまま持ち主に残す。
            # 移そうとすると、外せないのに移す先を「新しく載せない」にしてしまい、控えが空のままになる (2026-11-29)
            continue
        algo = str((u["rec"].get("cfg") or {}).get("name") or "").lower()
        ok = []
        own = u.get("owned_by")
        for h in cand:
            if own is not None and h["label"] != own and not by_eta:
                continue
            if h["label"] in blocked and own != h["label"]:
                continue
            cap_t = int(h.get("max_train") or 0)
            if load[h["label"]] >= int(h.get("standby") or 0) or cap_t <= 0:
                continue
            if (h.get("max_train_by_algo") or {}).get(algo) == 0:
                continue
            if u["req"].get("machines") and h["label"] not in u["req"]["machines"]:
                continue
            try:
                if not check_command_condition(build_train_command(h, u["rec"]), u["cond"], conf):
                    continue
            except Exception:
                continue
            ok.append(h)
        if not ok:
            continue
        if by_eta:
            far = now_utc() + datetime.timedelta(days=3650)
            first = lambda x: slots[x["label"]][0] if slots[x["label"]] else far
            h = min(ok, key=lambda x: (first(x), int(x.get("train_priority") or 0),
                                       load[x["label"]] / float(int(x.get("max_train") or 1)), cand.index(x)))
            if own is not None:
                mine = [x for x in ok if x["label"] == own]
                # 持ち主のいる学習は、別のマシンのほうが MOVE_MARGIN 以上早く空くときだけ移す
                # (今の持ち主の控えから外し、外し終わった次の tick から移る)。わずかな差で行ったり来たりしない
                # さらに、移す先の枠が今すぐ (STANDBY_MOVE_SOON_SEC 以内に) 空くときだけ移す。先の見積もり同士を
                # 比べて移すと、見積もりが少し変わるたびに配り直しが起き、控えが落ち着かない (2026-11-29 実測)
                soon = (first(h) - now_utc()).total_seconds() < STANDBY_MOVE_SOON_SEC
                if mine and (h is mine[0] or not soon
                             or (first(mine[0]) - first(h)).total_seconds() < STANDBY_MOVE_MARGIN_SEC):
                    h = mine[0]
                elif h["label"] != own:
                    blocked.add(h["label"])
                    sl = slots[h["label"]]          # 移った先の枠は使う予定として進めておく (次の学習の見積もりのため)
                    if sl:
                        t0 = sl.pop(0)
                        sl.append(t0 + datetime.timedelta(seconds=train_sec(rates, h["label"], u["rec"])))
                        sl.sort()
                    continue                        # この tick ではどこにも載せない (= 持ち主の控えから外す)
            sl = slots[h["label"]]
            if sl:
                t0 = sl.pop(0)
                sl.append(t0 + datetime.timedelta(seconds=train_sec(rates, h["label"], u["rec"])))
                sl.sort()
        else:
            h = min(ok, key=lambda x: (load[x["label"]] / float(int(x.get("max_train") or 1)),
                                       int(x.get("train_priority") or 0), cand.index(x)))
        load[h["label"]] += 1
        plan[h["label"]].add(i)
    return plan


def drop_standby_hosts(conf):
    """控えを置く共有フォルダのマシン (autorun.standby が 1 以上)."""
    return [h for h in hosts_of(conf) if h.get("enabled") and h.get("drop") and int(h.get("standby") or 0) > 0]


def broken_job(job):
    """起動先で動きようのないジョブか (python の場所が None のまま作られたコマンド).

    2026-12-01: 白が留守から戻った直後に黒の status.json が読めず、"None src/epymarl/..." の
    ジョブを控えに書いた。黒はそれを起動して即座に落ちた。台帳に「実行中」として取り込むと
    二度と投入されないので、取り込まず・外し中にも残さない (依頼は未投入のまま次に回る)。
    """
    cmds = (job or {}).get("commands") or []
    return bool(cmds) and str(cmds[0]).split(" ", 1)[0] in ("None", "")


def drop_standby_begin(hosts, say, dry_run):
    """tick の最初: 司令塔がいる印を置き、留守から戻ったかを判定し、worker が起動した控えを台帳に取り込む.

    返り値: 控えを据え置く (他に入れない・書き換えない) なら True."""
    if not hosts:
        return False
    st = load_json(LAST_TICK, {})
    now = now_utc()
    prev = parse_dt(st.get("at"))
    hold_until = parse_dt(st.get("hold_until"))
    if prev is not None and (now - prev).total_seconds() > DROP_ABSENT_SEC:
        hold_until = now + datetime.timedelta(seconds=DROP_RETURN_HOLD_SEC)
        say("[autorun] back after %s away: keeping the shared-folder standby for %d min (waiting for iCloud)"
            % (fmt_dur((now - prev).total_seconds()), DROP_RETURN_HOLD_SEC // 60))
    holding = hold_until is not None and now < hold_until
    if dry_run:
        return holding
    saved = load_json(STANDBY_STATE, {})
    known = set(x.get("job") for x in ledger())
    for h in hosts:
        drop_put(h, "", "commander_seen.json", {"at": now.isoformat()})
        rec_h = saved.get(h["label"]) or {}
        # 控えの常時起動: 控えから外した学習 (releasing) は、worker が「それが無い控えを読んだ」
        # (status.json の standby_meta_at が外した時刻以降) かつ「起動していない」と言うまで誰も起動しない
        if rec_h.get("releasing"):
            ds = drop_status(h)
            seen_meta = parse_dt(ds.get("standby_meta_at"))
            started_ids = set(ds.get("standby_started") or [])
            keep = []
            for j in rec_h["releasing"]:
                since = parse_dt(j.get("since"))
                if j["job"] in known:
                    continue                                    # 起動済みとして台帳にある
                sp = os.path.join(h["drop_dir"], "started", j["job"] + ".json")
                if broken_job(load_json(sp, None)):
                    say("[autorun] %s: %s was started with a broken command (python unknown); "
                        "not counted as running, it will be placed again" % (h["label"], j["req"]))
                    continue                                    # 即座に落ちた。依頼は未投入のまま
                if j["job"] in started_ids or os.path.exists(sp):
                    keep.append(j)                              # 起動していた。下で台帳に取り込む
                elif seen_meta is not None and since is not None and seen_meta >= since:
                    continue                                    # 外し終わり
                elif since is None or (now - since).total_seconds() >= standby_lease_sec(load_conf()):
                    continue                                    # 期限切れ (worker はもうこの控えを起動しない)
                else:
                    keep.append(j)
            rec_h["releasing"] = keep
        for j in (rec_h.get("jobs") or []) + (rec_h.get("releasing") or []):
            if j["job"] in known:
                continue
            p = os.path.join(h["drop_dir"], "started", j["job"] + ".json")
            job = load_json(p, None) if os.path.exists(p) else None
            if not job or job.get("error") or broken_job(job):
                continue
            rec = {"kind": "train", "req": j["req"], "host": h["label"], "cond": j.get("cond"),
                   "job": j["job"], "cmd": (job.get("commands") or [None])[0], "code": None,
                   "est_sec": j.get("est_sec"), "grace": DROP_GRACE_SEC,
                   "at": job.get("started_at") or now.isoformat(), "by": "standby"}
            ledger_add(rec)
            known.add(j["job"])
            say("[autorun] %s started %s from its standby (at %s)"
                % (h["label"], j["req"], fmt_dt(parse_dt(rec["at"]))))
        # 安全網 (2026-11-29): 控えの記録 (jobs / releasing) から漏れていても、started/ にある学習で
        # 台帳に無いものは全部取り込む。記録が失われると、起動済みの学習を別のマシンでもう一度起動しうる
        # (q193 を M2 が起動したのに台帳に入らなかった)
        lease = standby_lease_sec(load_conf())
        for p in glob.glob(os.path.join(h["drop_dir"], "started", "*.json")):
            jid = os.path.basename(p)[:-5]
            if jid in known:
                continue
            job = load_json(p, None)
            if not isinstance(job, dict) or job.get("kind") != "train" or job.get("error") or broken_job(job):
                continue
            at = parse_dt(job.get("started_at"))
            rid = job.get("req") or jid.split("_")[0]
            if at is None or (now - at).total_seconds() > lease or not re.match(r"^q\d+$", rid):
                continue
            ledger_add({"kind": "train", "req": rid, "host": h["label"], "cond": None, "job": jid,
                        "cmd": (job.get("commands") or [None])[0], "code": None, "est_sec": None,
                        "grace": DROP_GRACE_SEC, "at": at.isoformat(), "by": "standby"})
            known.add(jid)
            say("[autorun] %s started %s (found in started/, not in the standby record; imported)"
                % (h["label"], rid))
    save_json(STANDBY_STATE, saved)
    save_json(LAST_TICK, {"at": now.isoformat(),
                          "hold_until": hold_until.isoformat() if holding else None})
    return holding


def drop_standby_held(hosts, holding):
    """据え置き中に、共有フォルダのマシンの控えに載っていて、まだ台帳に無いジョブ: 依頼 id -> 本数."""
    held = {}
    if not holding:
        return held
    saved = load_json(STANDBY_STATE, {})
    known = set(x.get("job") for x in ledger())
    for h in hosts:
        for j in (saved.get(h["label"]) or {}).get("jobs") or []:
            if j["job"] not in known:
                held[j["req"]] = held.get(j["req"], 0) + 1
    return held


def prev_jobs_all(prev):
    return list(prev.get("jobs") or [])


def drop_standby_write(hosts, units, conf, rates, say, taken, holding, plan=None):
    """まだ入っていない学習を、共有フォルダのマシンの控え (<drop_dir>/standby/) にジョブの形で置く."""
    if holding:
        return
    saved = load_json(STANDBY_STATE, {})
    for h in hosts:
        d = os.path.join(h["drop_dir"], "standby")
        os.makedirs(d, exist_ok=True)
        # 控えの常時起動 (worker が対応しているマシンだけ): 載せ続ける学習はファイルもジョブ id もそのまま。
        # 外した学習は「外し中」にして、worker の確認を待つ (drop_standby_begin)
        always = standby_always(conf) and drop_always_ok(h)
        prev = saved.get(h["label"]) or {}
        prev_jobs = (prev.get("jobs") or []) if prev.get("always") else []
        prev_ids = dict((j.get("key") or "%s#*" % j.get("req"), j) for j in prev_jobs)
        if not always:
            for p in glob.glob(os.path.join(d, "*.json")):   # 前の控えは置き直す (起動されたものは started/ にある)
                os.remove(p)
        jobs = []
        cap = int(h.get("standby") or 0)
        for i, u in enumerate(units):
            if len(jobs) >= cap:
                break
            if plan is not None and i not in plan.get(h["label"], ()):
                continue                    # 控えの割り振り (standby_plan) で別のマシンに配った
            if u["kind"] != "train" or u.get("launched") or i in taken or u["req"].get("series"):
                continue
            if u["req"].get("machines") and h["label"] not in u["req"]["machines"]:
                continue
            algo = str((u["rec"].get("cfg") or {}).get("name") or "").lower()
            if int(h.get("max_train") or 0) <= 0 or (h.get("max_train_by_algo") or {}).get(algo) == 0:
                continue
            try:
                cmd = build_train_command(h, u["rec"])
                if not check_command_condition(cmd, u["cond"], conf):
                    continue
                attach = ensure_lare_model(h, u["rec"].get("env") or {})
            except Exception:
                continue
            rid = u["req"]["id"]
            job_id = "%s_%s_%s_s%d" % (rid, h["label"], time.strftime("%m%d%H%M%S"), len(jobs))
            old = None
            if always and u.get("owned_by") == h["label"]:
                old = prev_ids.get(u.get("key")) or prev_ids.get("%s#*" % rid)
                if old is not None:
                    job_id = old["job"]
            est = train_sec(rates, h["label"], u["rec"])
            body = {"id": job_id, "kind": "train", "commands": [cmd], "max_processes": 1,
                    "files": attach["files"], "copy_lare_from_checkpoints": attach["copy_lare_from_checkpoints"],
                    "req": rid, "algo": algo, "seq": len(jobs)}
            path = os.path.join(d, job_id + ".json")
            if always and os.path.exists(os.path.join(h["drop_dir"], "started", job_id + ".json")):
                continue        # worker が起動済み (台帳への取り込みは次の tick)。置き直すと 2 回起動しうる
            # 同じ中身なら書き直さない (iCloud に同じファイルを何度も送らない)
            if not (old is not None and os.path.exists(path) and load_json(path, None) == body):
                drop_put(h, "standby", job_id + ".json", body)
            jobs.append({"job": job_id, "req": rid, "cond": u["cond"]["id"], "est_sec": est, "key": u.get("key")})
            taken.add(i)
        at = now_utc().isoformat()
        releasing = list(prev.get("releasing") or []) if always else []
        if always:
            # 外した学習: ファイルを消し、「外し中」に入れる (worker が新しい控えを読んだと確かめるまで誰も起動しない)
            ids = set(j["job"] for j in jobs)
            for j in prev_jobs:
                if j["job"] not in ids and not any(r["job"] == j["job"] for r in releasing):
                    releasing.append(dict(j, since=at))
            for p in glob.glob(os.path.join(d, "*.json")):
                if not os.path.basename(p).startswith("_") and os.path.basename(p)[:-5] not in ids:
                    os.remove(p)
        meta = {"at": at, "lease_sec": standby_lease_sec(conf), "absent_sec": DROP_ABSENT_SEC,
                "max_train": int(h.get("max_train") or 0), "max_train_by_algo": h.get("max_train_by_algo") or {}}
        if always:
            meta.update({"always": True, "jobs": [j["job"] for j in jobs]})   # worker はここに載っているものだけ起動する
        drop_put(h, "standby", "_meta.json", meta)
        saved[h["label"]] = {"at": at, "jobs": jobs}
        if always:
            saved[h["label"]].update({"always": True, "releasing": releasing})
        elif prev.get("releasing") or (prev.get("always") and prev_jobs_all(prev)):
            # 前の方式に戻すときも、外し中と、常時起動で載せていた学習は外し中として残す
            # (worker が前の控えから起動したかを、確かめるまで追う)
            rel = list(prev.get("releasing") or [])
            for j in prev.get("jobs") or []:
                if not any(r["job"] == j["job"] for r in rel):
                    rel.append(dict(j, since=at))
            saved[h["label"]]["releasing"] = rel
        if jobs:
            say("[autorun] standby on %s (%s): %s"
                % (h["label"], "the machine starts these itself as soon as a slot is free" if always
                   else "started there only if the commander is away", ", ".join(j["req"] for j in jobs)))
    save_json(STANDBY_STATE, saved)


def tick(dry_run=False, verbose=True):
    say = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    if is_client():
        say("[autorun] this machine is not the commander (%s). requests are forwarded; "
            "jobs for this machine are started by tools/autorun_worker.py." % commander_label())
        return
    if not dry_run:
        ingest_requests(say)
        drop_cancelled()
    try:
        _tick(dry_run, say)
    finally:
        if not dry_run:
            try:
                extra_evals_sync(say)       # 手で起動した別枠の評価のログを集める (例: 5000 ステップの評価)
            except Exception as e:          # ここで落ちても投入には響かせない
                say("[autorun] extra evals: %s: %s" % (type(e).__name__, e))
            publish(say)


LAST_STATES = {}        # 直近の tick で測ったマシンの状態 (publish で他のマシンに見せる)


# ---------------------------------------------------------------------------
# 手で起動した別枠の評価 (2026-12-03〜)
# 例: lare_factor の fixed を 1 エピソード 5000 ステップで評価し直す (time_limit を変えた別フォルダで回す)。
# 依頼 (queue.json) にはしない。条件名が今までの評価と同じなので、logs/ に入れると結果が混ざるため。
# extra_evals.json に「どこのログを見るか」を書いておくと、tick がログを logs_long/<id>/<マシン>/ に集め、
# ダッシュボードの依頼欄に「何条件中いくつ終わったか」を 1 行で出す。
# ---------------------------------------------------------------------------
EXTRA_EVALS = os.path.join(STATE, "extra_evals.json")
EXTRA_LOGS = os.path.join(REPO, "logs_long")


def _count_results(d):
    """d の下の評価ログにある [RESULT] の (条件名, モデル) の数 (同じものを 2 回数えない)."""
    seen = set()
    for root, _, files in os.walk(d):
        for f in files:
            if not f.endswith(".txt"):
                continue
            try:
                with open(os.path.join(root, f), encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        if line.startswith("[RESULT]"):
                            kv = dict(x.split("=", 1) for x in line.split()[1:] if "=" in x)
                            seen.add((kv.get("condition"), kv.get("model")))
            except OSError:
                pass
    return len(seen)


def extra_evals_sync(say):
    """別枠の評価のログを手元に集め、終わった条件の数を extra_evals.json に書く (tick から呼ぶ)."""
    evs = load_json(EXTRA_EVALS, [])
    changed = False
    for ev in evs:
        if ev.get("status") == "done":
            continue
        total = 0
        for src in ev.get("sources") or []:
            dest = os.path.join(EXTRA_LOGS, ev["id"], src["label"])
            os.makedirs(dest, exist_ok=True)
            remote = ("%s:%s/" % (src["ssh"], src["logs"].rstrip("/"))) if src.get("ssh") else src["logs"].rstrip("/") + "/"
            cmd = ["rsync", "-a" + ("z" if src.get("ssh") else ""), "--include", "*/", "--include", "*.txt",
                   "--exclude", "*", remote, dest + "/"]
            if src.get("ssh"):
                cmd[2:2] = ["-e", "ssh -o BatchMode=yes -o ConnectTimeout=10"]
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=120)
                if p.returncode != 0:
                    say("[autorun] extra eval %s: cannot copy logs from %s: %s"
                        % (ev["id"], src["label"], p.stderr.strip()[-200:]))
            except (subprocess.TimeoutExpired, OSError) as e:
                say("[autorun] extra eval %s: cannot copy logs from %s: %s" % (ev["id"], src["label"], e))
            n = _count_results(dest)
            if src.get("n_done") != n:
                src["n_done"] = n
                changed = True
            total += n
        if ev.get("n_done") != total:
            ev["n_done"] = total
            changed = True
        if total >= int(ev.get("n_cond") or 0) > 0:
            ev["status"] = "done"
            changed = True
            say("[autorun] extra eval %s finished (%d conditions)" % (ev["id"], total))
    if changed:
        save_json(EXTRA_EVALS, evs)


def extra_evals_summary():
    """ダッシュボードの依頼欄に出す、別枠の評価の行 (summary から呼ぶ)."""
    out = []
    for ev in load_json(EXTRA_EVALS, []):
        srcs = ev.get("sources") or []
        out.append({"id": ev["id"], "kind": "eval", "extra": True, "status": "open" if ev.get("status") != "done" else "done",
                    "title": ev.get("title"), "n_cond": ev.get("n_cond"), "n_done": ev.get("n_done") or 0,
                    "models": ev.get("models"), "created": ev.get("created"), "info": ev.get("note"),
                    "hosts": [s["label"] for s in srcs if (s.get("n_done") or 0) < int(s.get("n_cond") or 0)]
                             or [s["label"] for s in srcs],
                    "standby": [], "machines": [s["label"] for s in srcs]})
    return out


def _tick(dry_run, say):
    conf = load_conf()
    # 控え (standby): 先に GPU へ「司令塔がいる」印を付け、留守の間に GPU が自分で起動した学習を台帳に取り込む
    sb_hosts = standby_hosts(conf)
    sb_reached = standby_sync(sb_hosts, say, dry_run) if sb_hosts else set()
    dsb_hosts = drop_standby_hosts(conf)
    dsb_holding = drop_standby_begin(dsb_hosts, say, dry_run)
    if os.path.exists(PAUSE) and not dry_run:
        standby_write(sb_hosts, sb_reached, [], conf, {}, {}, say)     # 止めている間は GPU にも起動させない
        drop_standby_write(dsb_hosts, [], conf, {}, say, set(), dsb_holding)
        say("[autorun] paused (%s). nothing launched." % PAUSE)
        return
    q = load_queue()
    if not any(r.get("status") == "open" for r in q):
        if not dry_run:
            standby_write(sb_hosts, sb_reached, [], conf, {}, {}, say)
            drop_standby_write(dsb_hosts, [], conf, {}, say, set(), dsb_holding)
        say("[autorun] no open requests.")
        return
    dash = dashboard()
    conds = load_conds(dash)
    by_id = dict((c["id"], c) for c in conds)
    led = ledger()
    recs = run_records()
    hosts = [h for h in hosts_of(conf) if h.get("enabled") or dry_run]
    if not hosts:
        say("[autorun] no host has autorun.enabled: true in %s" % CONFIG)
        return
    matched = match_launches(led, dash, by_id)
    states = dict((h["label"], host_state(h, dash, led, matched)) for h in hosts)
    LAST_STATES.update(states)
    rates = train_rates(dash)
    # 測った「1 本が使う量」を記録 (投入の記録 -> その条件の雛形 config)
    recs_by_job = {}
    for x in led:
        c = by_id.get(x.get("cond"))
        if x.get("kind") == "train" and c is not None:
            r = template_for(next((y for y in q if y.get("id") == x.get("req")), {}), c, dash, recs, by_id)
            if r is not None:
                recs_by_job[x["job"]] = r
    fpdb = update_footprints(states, led, recs_by_job, dry_run)
    finished = EV.busy(os.path.join(REPO, "logs"))     # 評価済み + 他で予約中 (手で起動した評価も含む)

    # 白から届かない GPU の控えに載っている学習は、期限までは他のマシンに入れない (二重投入を防ぐ)
    always = standby_always(conf)
    owned = {}
    if always:
        # 控えの常時起動 (design/standby_always.md): どこかの控えに載っている学習は、そのマシンが起動する。
        # 白も他のマシンも起動しない (持ち主)。前の方式で書いた共有フォルダの控えだけは、今までどおり据え置きで守る
        owned = standby_owned(conf, sb_hosts, sb_reached, dsb_hosts)
        saved_sb = load_json(STANDBY_STATE, {})
        sb_held = drop_standby_held([h for h in dsb_hosts if not (saved_sb.get(h["label"]) or {}).get("always")],
                                    dsb_holding)
    else:
        sb_held = standby_held(sb_hosts, sb_reached, conf)
        for rid, n in drop_standby_held(dsb_hosts, dsb_holding).items():
            sb_held[rid] = sb_held.get(rid, 0) + n
        # 常時起動から前の方式に戻した直後: 共有フォルダのマシンが前の控えから起動したかを確かめ終わるまで
        # (外し中が残っている間) は、その学習を他に入れない
        saved_sb = load_json(STANDBY_STATE, {})
        for h in dsb_hosts:
            for j in (saved_sb.get(h["label"]) or {}).get("releasing") or []:
                sb_held[j["req"]] = sb_held.get(j["req"], 0) + 1
    # --- 依頼の状態を更新し、まだ投入していない分を「単位」にする ---
    units = []
    for req in q:
        if req.get("status") != "open":
            continue
        mine = [x for x in led if x.get("req") == req["id"]]
        if req["kind"] == "train":
            cond = by_id.get(req["cond"])
            if cond is None:
                req["status"], req["note"] = "error", "condition not found in plans"
                continue
            launched = [x for x in mine if x.get("kind") == "train"]
            got = [matched.get(x["job"]) for x in launched]
            if len(launched) >= req["count"]:
                if all(g and g.get("state") in ("done", "failed") for g in got):
                    if req.get("then_eval") and not req.get("eval_req"):
                        # 学習のマシン指定 (例: 黒だけ) をそのまま写すと、評価枠 (max_eval) が 0 のマシンしか残らず
                        # 評価がいつまでも始まらない (2026-12-08 の q283 など)。評価できるマシンだけ残し、
                        # 1 台も残らなければ指定なし (= 評価枠のある GPU) にする
                        ev_ok = set(h["label"] for h in hosts_of(conf) if int(h.get("max_eval") or 0) > 0)
                        ev_mach = [m for m in (req.get("machines") or []) if m in ev_ok] or None
                        ev = {"id": new_req_id(q), "kind": "eval", "conds": [cond["id"]],
                              "uids": [g["uid"] for g in got if g.get("state") == "done"],
                              "arrivals": req.get("arrivals"), "reassign": req.get("eval_reassign") or [False, True],
                              "machines": ev_mach, "status": "open",
                              "created": now_utc().isoformat(), "from": req["id"]}
                        q.append(ev)
                        req["eval_req"] = ev["id"]
                        say("[autorun] %s finished training -> evaluation request %s" % (req["id"], ev["id"]))
                    req["status"] = "done"
                continue
            rec = template_for(req, cond, dash, recs, by_id)
            if rec is None:
                req["note"] = ("no finished/running run of this condition to copy parameters from"
                               + (" (nor of the --like condition)" if req.get("like") else
                                  "; use --like <id> --lare-model <file> for a new LaRe model"))
                continue
            req.pop("note", None)
            n_held = min(sb_held.get(req["id"], 0), req["count"] - len(launched))
            if n_held:
                say("[autorun] %s: %d run(s) held for the standby of an unreachable GPU" % (req["id"], n_held))
            for k in range(req["count"] - len(launched) - n_held):
                u = {"kind": "train", "req": req, "cond": cond, "rec": rec,
                     "key": "%s#%d" % (req["id"], len(launched) + n_held + k)}
                if always:
                    lab = owned.get(u["key"])
                    if lab is None and "%s#*" % req["id"] in owned:
                        lab = owned.pop("%s#*" % req["id"])     # 鍵の無い古い控え (その依頼の残りの先頭)
                    if lab is not None:
                        u["owned_by"] = lab
                units.append(u)
        else:
            targets = eval_targets(req, conds, dash)
            man = EV.load_manifest(os.path.expanduser("~/LDRP_models"))
            unpublished = [u for u in targets if u not in man]
            jobs = eval_jobs(req, conds, dash, finished, None)
            inflight = set(m for x in mine if x.get("kind") == "eval"
                           and (now_utc() - parse_dt(x["at"])).total_seconds() < 2 * float(x.get("est_sec") or 86400)
                           for m in x.get("models") or [])
            todo = [j for j in jobs if j["name"] not in inflight]
            if unpublished:
                req["note"] = "%d run(s) wait for their model to be published (collect --fetch-models)" % len(unpublished)
            elif not targets:
                req["note"] = "no finished run to evaluate yet"
            else:
                req.pop("note", None)
            # 全条件の結果 ([RESULT]) が手元に揃ったら完了。投入からの経過時間 (inflight) は待たない
            # (待つと、評価が終わってもダッシュボードの依頼欄に「受付中」が見積もりの 2 倍の時間残る)
            all_done = (targets and not unpublished
                        and not eval_jobs(req, conds, dash, EV.evaluated(os.path.join(REPO, "logs")), None))
            if all_done or (not jobs and not inflight and not unpublished and targets):
                req["status"] = "done"
                continue
            if todo:
                units.append({"kind": "eval", "req": req, "jobs": todo})

    # 共有フォルダのマシンで起動に失敗したジョブは、その依頼の note に出す (上で消した note より後に書く)
    open_by_id = dict((r["id"], r) for r in q if r.get("status") == "open")
    for st in states.values():
        for e in st.get("drop_errors") or []:
            at = parse_dt(e.get("at"))
            if at is None or (now_utc() - at).total_seconds() > 86400:
                continue
            r = open_by_id.get(str(e.get("job", "")).split("_")[0])
            if r is not None:
                r["note"] = "%s: %s" % (st["label"], str(e.get("error"))[:300])

    # 順番: 依頼の並び (queue.json の順 = 頼んだ順。`autorun.py move` で並べ替えられる) のまま。
    # 前は「長いものから」並べ、先のマシンの枠まで押さえていたが、2026-11-16 から
    # 「今空いている枠に、先頭から入るものを入れる」だけにした (下の割り当てを参照)
    rank = {}                                   # まだ投入していない依頼の中での順位 (表示用)
    for u in units:
        rank.setdefault(u["req"]["id"], len(rank) + 1)

    eval_free = dict((h["label"], max(0, int(h.get("max_eval") or 0) - states[h["label"]]["n_eval"])) for h in hosts)
    n_train = dict((h["label"], len(states[h["label"]]["train_eta"])) for h in hosts)   # 今動いている学習の本数

    # 他の人と共有している GPU マシン (autorun の shared: true) では、autorun が同時に動かす学習の総数に
    # 上限を置く。占有できるマシン (黒など) は数えない
    total_cap = int(conf.get("autorun_max_train_total") or 2)
    shared = set(h["label"] for h in hosts if h.get("shared"))
    n_auto = sum(1 for x in led if x.get("kind") == "train" and x.get("host") in shared
                 and ((matched.get(x["job"]) or {}).get("state") == "running"
                      or (x["job"] not in matched
                          and (now_utc() - parse_dt(x["at"])).total_seconds() < grace_of(x))))
    # マシンの優先順位 (小さいほど先)。学習は train_priority、評価は eval_priority
    prio = lambda h, k: int(h.get(k) or 0)
    # 同じ series の依頼は、同時に 1 本だけ動かす (1 本終わったら次)。動いている / 起動待ちのものがあれば待つ
    req_series = dict((r["id"], r.get("series")) for r in q if r.get("series"))
    busy_series = set()
    for x in led:
        sname = req_series.get(x.get("req"))
        if not sname or x.get("kind") != "train":
            continue
        run = matched.get(x["job"])
        if (run is not None and run.get("state") == "running") or (
                run is None and (now_utc() - parse_dt(x["at"])).total_seconds() < grace_of(x)):
            busy_series.add(sname)
    launched_any = False
    max_wait = float(conf.get("autorun_max_wait_hours") or 12) * 3600
    kept = {}                   # マシン -> 依頼 id。長く待っている依頼のために取っておく (後ろの依頼を入れない)
    order_l = [x["label"] for x in hosts]

    # 控えの常時起動: マシンごとの、そのマシンの控えに載っている (持ち主がそのマシンの) 学習
    owned_on = {}
    for u in units:
        if u.get("owned_by"):
            owned_on.setdefault(u["owned_by"], []).append(u)

    def cannot_start(h, u):
        """このマシンで今すぐ始められないなら、その理由 (短い文字列)。始められるなら None."""
        r = _cannot_start(h, u)
        # 控えの常時起動: そのマシンの控えに今の空きで始められる学習があれば、白は入れない
        # (マシンが 5 分以内に控えから自分で入れる。白も入れると枠を超える)
        if r is None and always and u.get("owned_by") is None:
            first = next((ou for ou in owned_on.get(h["label"], []) if _cannot_start(h, ou) is None), None)
            if first is not None:
                return "%s's standby starts %s" % (h["label"], first["req"]["id"])
        return r

    def _cannot_start(h, u):
        lab = h["label"]
        st_h = states[lab]
        cap = int(h.get("max_train") or 0)
        if n_train[lab] >= cap:
            return "full %d/%d" % (n_train[lab], cap)
        # アルゴリズムごとの上限 (max_train_by_algo: {qmix: 1} など)。QMIX は 1 本でメモリを多く使う
        algo = str((u["rec"].get("cfg") or {}).get("name") or "").lower()
        cap_a = (h.get("max_train_by_algo") or {}).get(algo)
        if cap_a is not None and st_h["n_train_algo"].get(algo, 0) >= int(cap_a):
            return "%s %d/%d" % (algo, st_h["n_train_algo"].get(algo, 0), int(cap_a))
        fp = host_footprint(h, u["rec"], fpdb)
        # trust_max_train: true の host は空きの見積もりを見ず、max_train の本数だけで決める
        # (黒・M2 は MAPPO を 2 本確実に回せるが、見積もり (1 本 9.5 コア) では 1 本も入らないため)
        if not h.get("trust_max_train") and not fits(st_h, fp, h):
            if st_h["cpu_free"] is not None and st_h["cpu_free"] < fp["cpu"]:
                return "cpu %.1f free < %.1f" % (st_h["cpu_free"], fp["cpu"])
            if st_h["mem_free_mb"] is not None and st_h["mem_free_mb"] < fp["mem"]:
                return "memory %.1f GB free < %.1f" % (st_h["mem_free_mb"] / 1024, fp["mem"] / 1024)
            return "gpu memory"
        # 他の人と共有のマシンでは、動いている学習がこれから増やす分も先に取っておき、さらに
        # mem_reserve_mb を残す (他の人の学習が増えても落ちないように)
        if st_h.get("mem_free_mb") is not None and h.get("mem_reserve_mb") is not None:
            room = (st_h["mem_free_mb"] - mem_growth(st_h, recs_by_job, fpdb) - fp["mem"]
                    - float(h["mem_reserve_mb"]))
            if room < 0:
                return "memory short by %.1f GB" % (-room / 1024)
        elif h.get("mem_reserve_mb") is not None:
            return "free memory unknown"        # 空きが測れていないときは入れない
        # 他の人が GPU を使っている (使用率が高い) ときは今は入れない (CPU だけで学習するなら見ない)
        gutil, umax = st_h.get("gpu_util"), h.get("max_gpu_util")
        if umax is not None and gutil is not None and gutil > float(umax) and not cpu_only(h, u["rec"]):
            return "gpu busy %d%%" % gutil
        if lab in shared and n_auto >= total_cap:
            return "autorun total %d/%d" % (n_auto, total_cap)
        return None

    for u in units:
        allowed = [h for h in hosts if states[h["label"]]["reachable"]
                   and (not u["req"].get("machines") or h["label"] in u["req"]["machines"])]
        if u.get("owned_by"):
            # 控えに載っている学習は、そのマシンが空いたら自分で起動する (白は起動しない)
            if not dry_run:
                u["req"]["wait_reason"] = "in %s's standby (%s starts it when a slot is free)" % (
                    u["owned_by"], u["owned_by"])
                u["req"].pop("blocked_since", None)
            continue
        if u["kind"] == "train" and u["req"].get("series") in busy_series:
            continue
        if u["kind"] == "train":
            allowed = [h for h in allowed if int(h.get("max_train") or 0) > 0]    # 学習しないマシン (白) は除く
            # --- 割り当て (2026-11-16〜): 依頼の順番どおりに、今空いている枠へ入れる ---
            # 先頭の依頼が今どこにも入らなければ (メモリが足りない・枠が埋まっている)、後ろの依頼で
            # 入るものを先に入れる。先のマシンの枠を押さえて待つことはしない。
            # ただし autorun_max_wait_hours (既定 12 時間) 以上待った依頼には、いちばん早く空きそうな
            # マシンを 1 台取っておき、後ろの依頼でそのマシンを埋めない (後回しにされ続けないように)
            rid = u["req"]["id"]
            ok, why = [], {}
            for h in allowed:
                r = cannot_start(h, u)
                if r is None and kept.get(h["label"], rid) != rid:
                    r = "kept for %s" % kept[h["label"]]
                if r is None:
                    ok.append(h)
                else:
                    why[h["label"]] = r
            # 届かないマシンも理由に出す (候補から黙って消えると、マシンが空いているのに気づけない)
            for h in hosts:
                if (not states[h["label"]]["reachable"] and int(h.get("max_train") or 0) > 0
                        and (not u["req"].get("machines") or h["label"] in u["req"]["machines"])):
                    why[h["label"]] = "unreachable"
            if not ok:
                since = parse_dt(u["req"].get("blocked_since"))
                if since is None:
                    since = now_utc()
                    if not dry_run:
                        u["req"]["blocked_since"] = since.isoformat()
                waited = (now_utc() - since).total_seconds()
                if waited >= max_wait and rid not in kept.values():
                    # 空になっても入らないマシン (動いている学習が 0 本) は取っておいても無駄なので除く
                    cand = [h for h in allowed if h["label"] not in kept and n_train[h["label"]] > 0
                            and not str(why.get(h["label"], "")).startswith("gpu busy")]
                    if cand:
                        hk = min(cand, key=lambda h: (min(states[h["label"]]["train_eta"]),
                                                      order_l.index(h["label"])))
                        kept[hk["label"]] = rid
                        why[hk["label"]] += " (kept for this request)"
                msg = "; ".join("%s: %s" % kv for kv in why.items()) or "no allowed machine is reachable"
                if waited >= 3600:
                    msg += "  [waiting %.0f h]" % (waited / 3600)
                if not dry_run:
                    u["req"]["wait_reason"] = msg
                say("[autorun] %s waits (#%d in queue)  %s" % (rid, rank.get(rid, 0), msg))
                continue
            # 入れられるマシンが複数あれば、優先度の高い段 (train_priority が小さい) → 動いている学習が
            # 少ないマシン → 設定ファイルで先に書かれたマシンの順。黒と M2 を同じ段にすると
            # 黒 1 → M2 1 → 黒 2 の順に埋まる (MAPPO の CPU 学習は 1 台に 2 本より 2 台に 1 本ずつのほうが速い)
            top = min(prio(x, "train_priority") for x in ok)
            h = min((x for x in ok if prio(x, "train_priority") == top),
                    key=lambda x: (n_train[x["label"]], order_l.index(x["label"])))
            fin = now_utc() + datetime.timedelta(seconds=train_sec(rates, h["label"], u["rec"]))
            try:
                info = launch_train(h, u["req"], u["cond"], u["rec"], conf, dry_run,
                                    mem_mb=host_footprint(h, u["rec"], fpdb)["mem"])
            except Exception as e:
                u["req"]["note"] = str(e)[:300]
                say("[autorun] %s: cannot launch on %s: %s" % (rid, h["label"], e))
                continue
            u["launched"] = True
            if not dry_run:
                u["req"].pop("blocked_since", None)
                u["req"].pop("wait_reason", None)
            n_train[h["label"]] += 1
            states[h["label"]]["train_eta"].append(fin)
            if u["req"].get("series"):
                busy_series.add(u["req"]["series"])
            na = states[h["label"]]["n_train_algo"]
            a_new = str((u["rec"].get("cfg") or {}).get("name") or "").lower()
            na[a_new] = na.get(a_new, 0) + 1          # 同じ tick で同じアルゴリズムを続けて入れすぎないように
            if h["label"] in shared:
                n_auto += 1
            fp = host_footprint(h, u["rec"], fpdb)
            take(states[h["label"]], fp)
            say("[autorun] %s train %s on %s  (est. finish %s; needs %.1f cores, %.1f GB RAM, %.1f GB GPU%s)%s" % (
                rid, cond_text(u["cond"]), h["label"], fmt_dt(fin), fp["cpu"], fp["mem"] / 1024,
                fp["gpu"] / 1024, ", measured" if fp.get("measured") else ", estimated",
                "  [dry-run]" if dry_run else ""))
            if dry_run:
                say("    $ " + info["cmd"])
            else:
                ledger_add({"kind": "train", "req": rid, "host": h["label"], "cond": u["cond"]["id"],
                            "job": info["job"], "cmd": info["cmd"], "code": info.get("code"),
                            "est_sec": (fin - now_utc()).total_seconds(),
                            "grace": DROP_GRACE_SEC if h.get("drop") else LAUNCH_GRACE_SEC})
                launched_any = True
        else:
            # 評価は 1 本 = 1 コア。設定の上限 (max_eval) と CPU の空きの小さいほうまで並列にする
            # (メモリは環境 1 つ ~0.5GB で台数にほぼよらないので見ない)
            ec = EVAL_CPU
            def eval_room(h):
                st = states[h["label"]]
                room = eval_free[h["label"]]
                if st["cpu_free"] is not None:
                    room = min(room, int(st["cpu_free"] // ec))
                return max(0, room)
            cand = [h for h in allowed if eval_room(h) > 0]
            # 小さい評価はこの PC (白) で、大きい評価は GPU などで回す (2026-12-02 ユーザー指示)。
            # 大小は条件の数 (モデル数 x 到着 x 実行時 reassign) で決める。境目は collect_config.yaml の
            # autorun_eval_local_max_cond (既定 24 = 2 モデル分。白 3 並列で約 2 時間)
            n_need = sum(j["n_cond"] for j in u["jobs"])
            if n_need > int(conf.get("autorun_eval_local_max_cond") or 24):
                cand = [x for x in cand if not x["local"]]
            elif any(x["local"] for x in cand):
                cand = [x for x in cand if x["local"]]
            if not cand:
                continue
            # 優先度 (eval_priority) の最も高い段の中で、空きが多く速いマシン
            top = min(prio(x, "eval_priority") for x in cand)
            cand = [x for x in cand if prio(x, "eval_priority") == top]
            h = max(cand, key=lambda x: eval_room(x) * float(x.get("eval_speed") or 1.0))
            n_par = min(eval_room(h), len(u["jobs"]))
            jobs = [dict(j, cmd=[h["python"]] + j["cmd"][1:]) for j in u["jobs"]]
            try:
                info = launch_eval(h, u["req"], jobs, n_par, dry_run)
            except Exception as e:
                u["req"]["note"] = str(e)[:300]
                say("[autorun] %s: cannot launch evaluation on %s: %s" % (u["req"]["id"], h["label"], e))
                continue
            eval_free[h["label"]] -= n_par
            take(states[h["label"]], {"cpu": ec * n_par, "mem": 0.0, "gpu": 0.0})
            n_cond = sum(j["n_cond"] for j in jobs)
            sec = -(-len(jobs) // n_par) * max(j["n_cond"] for j in jobs) * EVAL_SEC_PER_COND / float(h.get("eval_speed") or 1.0)
            say("[autorun] %s eval %d models / %d conditions on %s (%d parallel, est. %s)%s" % (
                u["req"]["id"], len(jobs), n_cond, h["label"], n_par, fmt_dur(sec), "  [dry-run]" if dry_run else ""))
            if not dry_run:
                # n_par: 何並列で起動したか (ダッシュボードの進み具合の表示用。2026-12-06〜)
                ledger_add({"kind": "eval", "req": u["req"]["id"], "host": h["label"], "job": info["job"],
                            "models": info["models"], "n_cond": n_cond, "est_sec": sec, "n_par": n_par})
                launched_any = True
    if not dry_run:
        save_json(QUEUE, q)
        plan = standby_plan(sb_hosts, sb_reached, dsb_hosts, dsb_holding, units, conf, states=states, rates=rates)
        taken = standby_write(sb_hosts, sb_reached, units, conf, fpdb, rates, say, plan=plan) if sb_hosts else set()
        drop_standby_write(dsb_hosts, units, conf, rates, say, taken, dsb_holding, plan=plan)
    if not launched_any and not dry_run:
        say("[autorun] nothing launched this time.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def client_conds():
    conds = published("conds.json")
    if not conds:
        raise SystemExit("no conds.json from the commander yet (%s/conds.json). "
                         "has the commander run `autorun.py tick`?" % shared_dir())
    return conds


def cmd_find(args):
    if is_client():
        dash, conds = None, client_conds()
    else:
        dash = dashboard()
        conds = load_conds(dash)
    hits = find_conds(conds, args.words)
    if args.policy_only:
        hits = [c for c in hits if c.get("collect") != "lare"]
    if not hits:
        print("no condition matches: %s" % " ".join(args.words))
        return 1
    for c in hits[:args.limit]:
        if dash is None:
            k = c.get("counts") or {}
            n = (k.get("done", 0), k.get("running", 0), k.get("failed", 0))
        else:
            rs = runs_of(c, dash)
            cnt = lambda s: sum(1 for r in rs if r.get("state") == s)
            n = (cnt("done"), cnt("running"), cnt("failed") + cnt("stalled"))
        print("%s  %s  [done %d, running %d, failed %d]" % ((c["id"], cond_text(c)) + n))
    if len(hits) > args.limit:
        print("... %d more (add words to narrow down)" % (len(hits) - args.limit))
    return 0


def _arrivals_arg(text):
    """"8x5=fixed,mmpp,bernoulli:0.05;aoba00=fixed,..." -> {"map_8x5": [...], ...}."""
    out = {}
    for part in text.split(";"):
        if "=" in part:
            m, v = part.split("=", 1)
            m = m.strip()
            out[m if m.startswith("map_") else "map_" + m] = [x.strip() for x in v.split(",") if x.strip()]
    return out


# ---------------------------------------------------------------------------
# 司令塔と他のマシン (共有フォルダの _autorun/ でやり取りする)
# ---------------------------------------------------------------------------

def commander_label(conf=None):
    conf = conf if conf is not None else load_conf()
    return conf.get("autorun_commander") or conf.get("machine")


def is_client(conf=None):
    """このマシンが司令塔でないか (collect_config.yaml の autorun_commander が自分の machine と違う)."""
    conf = conf if conf is not None else load_conf()
    c = conf.get("autorun_commander")
    return bool(c) and c != conf.get("machine")


def shared_dir(conf=None):
    conf = conf if conf is not None else load_conf()
    root = conf.get("drop_root")
    return os.path.join(os.path.expanduser(root), COMMANDER_DIR) if root else None


def send_request(op):
    """司令塔への依頼 (add / cancel / pause) を共有フォルダに置く. 取り込まれるのは司令塔の次の tick."""
    conf = load_conf()
    d = shared_dir(conf)
    if not d:
        raise RuntimeError("drop_root is not set in %s" % CONFIG)
    op = dict(op, origin=conf.get("machine"), at=now_utc().isoformat())
    # 同じ秒に続けて送っても上書きしないよう、末尾に乱数を付ける (名前順 = 送った順は保つ)
    name = "%s_%s_%s.json" % (now_utc().strftime("%Y%m%d%H%M%S%f"), conf.get("machine") or "host",
                              os.urandom(3).hex())
    os.makedirs(os.path.join(d, "requests"), exist_ok=True)
    tmp = os.path.join(d, "requests", "." + name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(op, f, ensure_ascii=False)
    os.replace(tmp, os.path.join(d, "requests", name))


def published(name, default=None):
    """司令塔が書き出した写し (conds.json / summary.json / hosts.json)."""
    d = shared_dir()
    return load_json(os.path.join(d, name), default) if d else default


def ingest_requests(say):
    """他のマシンから届いた依頼を queue に取り込み、requests/done/ に結果つきで移す."""
    d = shared_dir()
    if not d:
        return
    files = sorted(glob.glob(os.path.join(d, "requests", "*.json")))
    by_id = None
    for p in files:
        op = load_json(p, None)
        if op is None:                      # 同期の途中など。次の tick でもう一度読む
            continue
        try:
            if op.get("op") == "add":
                if by_id is None:
                    by_id = dict((c["id"], c) for c in load_conds(dashboard()))
                picked = [by_id[i] for i in op.get("ids") or [] if i in by_id]
                if not picked:
                    raise RuntimeError("unknown condition id(s): %s" % ", ".join(op.get("ids") or []))
                made = add_requests(op.get("kind") or "train", picked, op.get("n") or 1, op.get("then_eval"),
                                    op.get("machines"), op.get("arrivals"), op.get("reassign"),
                                    origin=op.get("origin"), like=op.get("like"), lare_model=op.get("lare_model"),
                                    factor_version=op.get("factor_version"), series=op.get("series"),
                                    env_set=op.get("set"), assigner=op.get("assigner"),
                                    cfg_set=op.get("cfg_set"))
                result = "accepted: " + ", ".join(r["id"] for r in made)
            elif op.get("op") == "cancel":
                result = "cancelled: " + ", ".join(cancel_requests(op.get("ids") or [])) or "nothing to cancel"
            elif op.get("op") == "pause":
                set_pause(bool(op.get("on")))
                result = "paused" if op.get("on") else "resumed"
            else:
                raise RuntimeError("unknown op %r" % op.get("op"))
        except Exception as e:
            result = "error: %s" % e
        say("[autorun] request from %s: %s %s" % (op.get("origin"), op.get("op"), result))
        os.makedirs(os.path.join(d, "requests", "done"), exist_ok=True)
        with open(os.path.join(d, "requests", "done", os.path.basename(p)), "w") as f:
            json.dump(dict(op, result=result, done_at=now_utc().isoformat()), f, ensure_ascii=False)
        os.remove(p)


def drop_cancelled():
    """取り消した依頼のうち、共有フォルダのマシンがまだ拾っていないジョブを inbox から消す."""
    ids = [r["id"] for r in load_queue() if r.get("status") == "cancelled"]
    if not ids:
        return
    for h in hosts_of(load_conf()):
        if h.get("drop"):
            for i in ids:
                for p in glob.glob(os.path.join(h["drop_dir"], "inbox", i + "_*.json")):
                    os.remove(p)


def publish(say):
    """他のマシンの find / status / hosts 用に、計画の条件・依頼の要約・マシンの状態を共有フォルダに書き出す."""
    d = shared_dir()
    if not d:
        return
    try:
        os.makedirs(d, exist_ok=True)
        try:
            dash = dashboard()
            out = []
            for c in load_conds(dash):
                rs = runs_of(c, dash)
                cnt = lambda *ss: sum(1 for r in rs if r.get("state") in ss)
                out.append(dict(c, counts={"done": cnt("done"), "running": cnt("running"),
                                           "failed": cnt("failed", "stalled")}))
            save_json(os.path.join(d, "conds.json"), json.loads(json.dumps(out, default=str)))
        except Exception as e:
            say("[autorun] publish conds: %s" % e)
        save_json(os.path.join(d, "summary.json"),
                  dict(summary(), commander=commander_label(), at=now_utc().isoformat()))
        if LAST_STATES:
            keep = ("label", "reachable", "n_train", "n_eval", "cpu_free", "mem_free_mb", "gpu_free_mb", "gpu_util")
            save_json(os.path.join(d, "hosts.json"),
                      {"at": now_utc().isoformat(),
                       "hosts": [dict((k, st.get(k)) for k in keep) for st in LAST_STATES.values()]})
    except (IOError, OSError) as e:
        say("[autorun] publish: %s" % e)


def add_requests(kind, conds, n=1, then_eval=False, machines=None, arrivals=None, reassign=None, origin=None,
                 like=None, lare_model=None, factor_version=None, series=None, env_set=None, assigner=None,
                 cfg_set=None):
    """依頼を足す (コマンドとダッシュボードの両方から使う). conds: 計画の条件 (id 付き) のリスト.

    司令塔でないマシンでは、共有フォルダ経由で司令塔に送る (返り値の id は "(sent)")。
    like / lare_model: 実績の無い条件を、別の条件 (like) の設定で LaRe モデルだけ替えて学習する (template_for)
    """
    if is_client():
        send_request({"op": "add", "kind": kind, "ids": [c["id"] for c in conds], "n": int(n),
                      "then_eval": bool(then_eval), "machines": machines or None, "arrivals": arrivals,
                      "reassign": reassign, "like": like, "lare_model": lare_model,
                      "factor_version": factor_version, "series": series, "set": env_set,
                      "assigner": assigner, "cfg_set": cfg_set})
        return [{"id": "(sent)", "kind": kind, "count": int(n), "then_eval": bool(then_eval),
                 "cond_text": [cond_text(c) for c in conds] if kind == "eval" else cond_text(conds[0])}]
    q = load_queue()
    made = []
    if kind == "train":
        for c in conds:
            req = {"id": new_req_id(q), "kind": "train", "cond": c["id"], "cond_text": cond_text(c),
                   "count": int(n), "then_eval": bool(then_eval), "arrivals": arrivals,
                   "eval_reassign": reassign, "machines": machines or None, "status": "open",
                   "created": now_utc().isoformat(), "origin": origin}
            if like and (lare_model or factor_version or env_set or assigner or cfg_set):
                req.update(like=like, lare_model=lare_model, factor_version=factor_version)
                if env_set:
                    req["set"] = env_set
                if assigner:
                    req["assigner"] = assigner
                if cfg_set:
                    req["cfg_set"] = cfg_set
            if series:
                req["series"] = series
            q.append(req)
            made.append(req)
    else:
        req = {"id": new_req_id(q), "kind": "eval", "conds": [c["id"] for c in conds],
               "cond_text": [cond_text(c) for c in conds], "arrivals": arrivals,
               "reassign": reassign if reassign is not None else [False, True], "machines": machines or None,
               "status": "open", "created": now_utc().isoformat(), "origin": origin}
        q.append(req)
        made.append(req)
    save_json(QUEUE, q)
    return made


@contextlib.contextmanager
def queue_lock():
    """依頼の一覧 (queue.json) を書き換えるコマンド同士 (tick・add・cancel・move) を 1 つずつにする.

    tick は数分かかり、その間に add / cancel すると、tick が最後に古い一覧で上書きして変更が消える
    (2026-11-14 に起きた)。fcntl.flock は同じファイルを開いた別プロセスとの排他。プロセスが落ちれば自動で外れる。
    """
    import fcntl
    os.makedirs(STATE, exist_ok=True)
    f = open(os.path.join(STATE, "queue.lock"), "w")
    try:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print("waiting for another autorun command (probably a tick) to finish ...", flush=True)
            fcntl.flock(f, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(f, fcntl.LOCK_UN)
        f.close()


def move_requests(ids, where, ref=None):
    """依頼を並べ替える. where = top / bottom / before / after (before・after は ref の依頼の前・後)."""
    q = load_queue()
    by = dict((r["id"], r) for r in q)
    bad = [i for i in list(ids) + ([ref] if ref else []) if i not in by]
    if bad:
        raise ValueError("unknown request id: %s" % ", ".join(bad))
    moving = [by[i] for i in ids]
    rest = [r for r in q if r["id"] not in ids]
    if where == "top":
        opens = [i for i, r in enumerate(rest) if r.get("status") == "open"]
        pos = opens[0] if opens else len(rest)
    elif where == "bottom":
        pos = len(rest)
    else:
        if ref in ids:
            raise ValueError("%s is one of the requests being moved" % ref)
        pos = next(i for i, r in enumerate(rest) if r["id"] == ref) + (1 if where == "after" else 0)
    q = rest[:pos] + moving + rest[pos:]
    save_json(QUEUE, q)
    return [r for r in q if r.get("status") == "open"]


def cancel_requests(ids):
    if is_client():
        send_request({"op": "cancel", "ids": list(ids)})
        return list(ids)
    q = load_queue()
    hit = []
    for r in q:
        if r["id"] in ids and r.get("status") == "open":
            r["status"] = "cancelled"
            hit.append(r["id"])
    save_json(QUEUE, q)
    return hit


def set_pause(on):
    if is_client():
        send_request({"op": "pause", "on": bool(on)})
        return
    os.makedirs(STATE, exist_ok=True)
    if on:
        open(PAUSE, "w").close()
    elif os.path.exists(PAUSE):
        os.remove(PAUSE)


_COND_HDR = re.compile(r"^Condition (\d+)/(\d+)")


def _eval_job_logs(job):
    """評価ジョブ 1 つのログ (logs/*_<job>/) から、終わった条件と動いているモデルの数を数える.

    別マシンの評価のログは、ダッシュボードの「集める」(collect) のたびに手元の logs/ へ届く。
    なので、ここで数えられるのは最後に届いた時点の分 (seen = いちばん新しいログの更新時刻)。
    """
    done, running, seen = set(), 0, None
    for d in glob.glob(os.path.join(REPO, "logs", "*_" + job)):
        for root, _, files in os.walk(d):
            for f in files:
                if not f.endswith(".txt") or f in ("batch_info.txt", "reservations.txt"):
                    continue
                p = os.path.join(root, f)
                n_hdr = n_res = 0
                try:
                    seen = max(seen or 0, os.path.getmtime(p))
                    with open(p, encoding="utf-8", errors="replace") as fh:
                        for line in fh:
                            if line.startswith("[RESULT]"):
                                kv = dict(x.split("=", 1) for x in line.split()[1:] if "=" in x)
                                done.add((kv.get("condition"), kv.get("model")))
                                n_res += 1
                            elif _COND_HDR.match(line):
                                n_hdr += 1
                except OSError:
                    continue
                if n_hdr > n_res:           # 条件の見出しは出たが結果がまだ = そのモデルを評価中
                    running += 1
    return done, running, seen


def eval_progress(entries):
    """評価の依頼 1 つの進み具合 (ダッシュボードの依頼欄用. 2026-12-06〜).

    entries: その依頼の台帳 (ledger) の評価の行。1 行 = 1 回の起動 (ジョブ)。
    返す値: 全体の 終わった条件数 / 条件数 と、ジョブごとの マシン・並列数・終わった条件数・残り時間の見込み。
    残り時間は、1 条件でも終わっていれば実際の速さ (経過時間 ÷ 終わった数) から、
    まだなら投入時の見積もり (est_sec) から出す。
    """
    now = now_utc()
    jobs, per_model = [], {}
    for x in entries:
        models = x.get("models") or []
        n_cond = int(x.get("n_cond") or 0)
        for m in models:                    # 同じモデルを起動し直したときは、後の起動の条件数を使う
            per_model[m] = n_cond // max(len(models), 1)
        at = parse_dt(x.get("at"))
        est = float(x.get("est_sec") or 0)
        elapsed = (now - at).total_seconds() if at else 0.0
        done, running, seen = _eval_job_logs(x.get("job", ""))
        n_done = min(len(done), n_cond)
        if n_cond and n_done >= n_cond:
            state, left = "done", 0.0
        elif elapsed < 2 * max(est, 1.0):
            state = "running" if seen else "starting"
            if n_done and seen:
                # 終わった分の速さ (最後にログが更新された時点まで) で全条件にかかる時間を見込み、経過分を引く。
                # 「今」までの経過で割ると、ログが届くまでの遅れの分だけ遅く見えるので、ログの時刻で割る
                ran = max(seen - at.timestamp(), 1.0) if at else elapsed
                left = max(ran / n_done * n_cond - elapsed, 0.0)
            else:
                left = max(est - elapsed, 0.0)
        else:                               # 見積もりの 2 倍を過ぎても終わらない (落ちた・止めたなど)
            state, left = "stalled", None
        jobs.append({"job": x.get("job"), "host": x.get("host"), "at": x.get("at"), "n_cond": n_cond,
                     "n_done": n_done, "n_par": x.get("n_par"), "running": running, "state": state,
                     "left_sec": left, "est_sec": est,
                     "seen": datetime.datetime.fromtimestamp(seen, datetime.timezone.utc).isoformat() if seen else None,
                     "_done": done})
    # 結果が 1 つも無いまま止まったジョブは、後で起動し直した分があれば出さない (例: 白で落ちた q288)
    keep = [j for i, j in enumerate(jobs)
            if not (j["state"] == "stalled" and not j["n_done"] and i < len(jobs) - 1)]
    done_all = set()
    for j in jobs:
        done_all |= set(k for k in j.pop("_done") if k[1] in per_model)
    total = sum(per_model.values())
    lefts = [j["left_sec"] for j in keep if j["state"] in ("running", "starting") and j["left_sec"] is not None]
    return {"n_cond": total, "n_done": min(len(done_all), total), "jobs": keep,
            "left_sec": max(lefts) if lefts else None}


def summary(limit_closed=0):
    """ダッシュボード用の軽い要約 (ssh もダッシュボードの API も使わない).

    司令塔でないマシンでは、司令塔が書き出した写しを返す (remote に書き出した時刻)。
    終わった依頼 (完了・取り消し・エラー) は既定では出さない (2026-11-12 ユーザーの希望)。
    記録は queue.json に残り、`autorun.py status --all` で見られる
    """
    if is_client():
        s = published("summary.json") or {"requests": [], "paused": False, "hosts": []}
        s["remote"] = {"commander": s.get("commander"), "at": s.get("at")}
        return s
    q = load_queue()
    led = ledger()
    out = []
    # 依頼 id -> 控え (待機リスト) に載せているマシン。ダッシュボードで「まだ起動していないが、どこで回る予定か」を出す
    sb = {}
    for lab, rec in load_json(STANDBY_STATE, {}).items():
        for j in rec.get("jobs") or []:
            if lab not in sb.setdefault(j.get("req"), []):
                sb[j.get("req")].append(lab)
    # [-0:] はリスト全体になるので、0 件のときは明示的に空にする
    closed = [r for r in q if r.get("status") != "open"][-limit_closed:] if limit_closed > 0 else []
    for r in [r for r in q if r.get("status") == "open"] + closed[::-1]:
        mine = [x for x in led if x.get("req") == r["id"]]
        d = {"id": r["id"], "kind": r["kind"], "status": r.get("status"), "note": r.get("note"),
             "cond_text": r.get("cond_text"), "machines": r.get("machines"), "created": r.get("created"),
             "hosts": sorted(set(x["host"] for x in mine)), "standby": sorted(sb.get(r["id"]) or [])}
        if r["kind"] == "train":
            # cond: 計画表の条件 id (cond_id)。ダッシュボードの計画表で、まだ投入していない
            # 分を「予約済み」として枠に出すのに使う
            d.update({"count": r.get("count"), "launched": len(mine), "then_eval": r.get("then_eval"),
                      "cond": r.get("cond")})
        else:
            d.update({"models": len(set(m for x in mine for m in x.get("models") or []))})
            if r.get("status") == "open":
                d["progress"] = eval_progress([x for x in mine if x.get("kind") == "eval"])
        out.append(d)
    conf = load_conf()
    hosts = [{"label": h["label"], "enabled": bool(h.get("enabled")), "max_train": h.get("max_train"),
              "max_eval": h.get("max_eval")} for h in hosts_of(conf)]
    # 手で起動した別枠の評価 (extra_evals.json) は依頼欄には出さない (2026-12-03 ユーザー指示)。
    # 結果は学習曲線のページの評価表に、到着率の列 (例 "fixed (5000)") として出る (dashboard/app.py _curve_evals)
    return {"requests": out, "paused": os.path.exists(PAUSE), "hosts": hosts,
            "max_train_total": conf.get("autorun_max_train_total") or 2}


def cmd_add(args):
    conds = client_conds() if is_client() else load_conds(dashboard())
    by_id = dict((c["id"], c) for c in conds)
    for i in args.ids:
        if i not in by_id:
            print("unknown condition id: %s (use `find` to get ids)" % i)
            return 1
    machines = [m.strip() for m in args.machines.split(",")] if args.machines else None
    arrivals = _arrivals_arg(args.arrivals) if args.arrivals else None
    reassign = [x.strip().lower() in ("t", "true", "1") for x in args.reassign.split(",")] if args.reassign else None
    env_set, cfg_set = {}, {}
    for opt, items, out in (("--set", args.set, env_set), ("--cfg", args.cfg, cfg_set)):
        for kv in items or []:
            if "=" not in kv:
                print("%s needs NAME=VALUE (got %s)" % (opt, kv))
                return 1
            k, v = kv.split("=", 1)
            try:
                out[k.strip()] = json.loads(v)         # 数値・true/false・null は型つきで
            except ValueError:
                out[k.strip()] = v                     # それ以外は文字列
    if bool(args.like) != bool(args.lare_model or args.factor_version or env_set or args.assigner or cfg_set):
        print("--like goes with --lare-model, --factor-version, --set, --cfg and/or --assigner")
        return 1
    if args.like and (args.kind != "train" or args.like not in by_id):
        print("--like needs `add train` and a condition id from `find`")
        return 1
    made = add_requests(args.kind, [by_id[i] for i in args.ids], args.n, args.then_eval, machines,
                        arrivals, reassign, like=args.like, lare_model=args.lare_model,
                        factor_version=args.factor_version, series=args.series, env_set=env_set or None,
                        assigner=args.assigner, cfg_set=cfg_set or None)
    for r in made:
        what = ("train x%d%s" % (r["count"], " + eval" if r.get("then_eval") else "")) if r["kind"] == "train" else "eval"
        print("%s accepted: %s  %s" % (r["id"], what, r.get("cond_text")))
    if is_client():
        print("Sent to the commander (%s) through the shared folder. It is accepted at its next tick (every 5 min)."
              % commander_label())
    else:
        print("It is launched at the next tick (every 5 min), or now with: python tools/autorun.py tick")
    return 0


def cmd_status_client(args):
    s = summary()
    print("(copy written by the commander %s at %s)" % (s["remote"].get("commander"),
                                                      fmt_dt(parse_dt(s["remote"].get("at")))))
    if s.get("paused"):
        print("** paused: no new launches **")
    for r in s.get("requests") or []:
        if not args.all and r.get("status") != "open" and r["id"] not in args.ids:
            continue
        if args.ids and r["id"] not in args.ids:
            continue
        if r["kind"] == "train":
            print("%s [%s] train %d/%d launched%s on %s  %s" % (
                r["id"], r["status"], r.get("launched") or 0, r.get("count") or 0,
                " +eval" if r.get("then_eval") else "", ",".join(r.get("hosts") or []) or "-", r.get("cond_text")))
        else:
            print("%s [%s] eval %d models on %s" % (r["id"], r["status"], r.get("models") or 0,
                                                   ",".join(r.get("hosts") or []) or "-"))
        if r.get("note"):
            print("    note: %s" % r["note"])
    return 0


def cmd_status(args):
    if is_client():
        return cmd_status_client(args)
    q = load_queue()
    if not q:
        print("no requests.")
        return 0
    led = ledger()
    try:
        dash = dashboard()
    except Exception:
        dash = {"runs": []}
    try:
        by_id = dict((c["id"], c) for c in load_conds(dash))
    except Exception:
        by_id = {}
    matched = match_launches(led, dash, by_id)
    finished = EV.evaluated(os.path.join(REPO, "logs"))
    if os.path.exists(PAUSE):
        print("** paused: no new launches (python tools/autorun.py resume) **")
    for r in q:
        if not args.all and r.get("status") not in ("open",) and r["id"] not in args.ids:
            continue
        if args.ids and r["id"] not in args.ids:
            continue
        mine = [x for x in led if x.get("req") == r["id"]]
        if r["kind"] == "train":
            parts = []
            etas = []
            for x in mine:
                g = matched.get(x.get("job"))
                if g is None:
                    parts.append("%s:starting" % x["host"])
                else:
                    parts.append("%s:%s %d%% seed=%s" % (x["host"], g.get("state"),
                                                         round(100 * (g.get("progress") or 0)), g.get("seed")))
                    if g.get("state") == "running" and g.get("eta"):
                        etas.append(parse_dt(g["eta"]))
            print("%s [%s] train %d/%d launched%s  %s" % (
                r["id"], r["status"], len(mine), r["count"], " +eval" if r.get("then_eval") else "", r.get("cond_text")))
            if parts:
                print("    " + ", ".join(parts) + ("   finish ~%s" % fmt_dt(max(etas)) if etas else ""))
            if r.get("wait_reason") and r["status"] == "open" and len(mine) < r["count"]:
                print("    waits: %s" % r["wait_reason"])
        else:
            models = sorted(set(m for x in mine for m in x.get("models") or []))
            done_c = sum(1 for m in models for k in finished if k[0] == m)
            total_c = sum(x.get("n_cond") or 0 for x in mine)
            hosts = ",".join(sorted(set(x["host"] for x in mine))) or "-"
            print("%s [%s] eval %d models on %s, %d/%d conditions done" % (
                r["id"], r["status"], len(models), hosts,
                min(done_c, total_c), total_c))
        if r.get("note"):
            print("    note: %s" % r["note"])
    return 0


def cmd_order(args):
    """まだ投入していない依頼を、投入する順に出す (投入済みのものは status で見る)."""
    led = ledger()
    q = []
    for r in load_queue():
        if r.get("status") != "open":
            continue
        n = sum(1 for x in led if x.get("req") == r["id"] and x.get("kind") == r["kind"])
        if r["kind"] == "train" and n >= r["count"]:
            continue
        q.append((r, n))
    if not q:
        print("no request is waiting to be launched.")
        return 0
    sb = {}                             # 依頼 id -> 控えに載っている GPU (白が来ないときだけそこで起動される)
    for lab, rec in load_json(STANDBY_STATE, {}).items():
        for j in rec.get("jobs") or []:
            sb.setdefault(j["req"], []).append(lab)
    for i, (r, n) in enumerate(q, 1):
        state = ("%d/%d launched" % (n, r["count"])) if r["kind"] == "train" else "eval"
        mach = (" only " + ",".join(r["machines"])) if r.get("machines") else ""
        print("#%-3d %-4s %-14s %s%s" % (i, r["id"], state, r.get("cond_text") or "", mach))
        if r.get("wait_reason") and (r["kind"] != "train" or n < r["count"]):
            print("            waits: %s" % r["wait_reason"])
        if r["id"] in sb:
            print("            standby on %s (started there if the commander is away)" % ",".join(sb[r["id"]]))
    return 0


def cmd_move(args):
    where = "top" if args.top else "bottom" if args.bottom else "before" if args.before else "after"
    try:
        move_requests(args.ids, where, args.before or args.after)
    except ValueError as e:
        print(e)
        return 1
    return cmd_order(args)


def cmd_cancel(args):
    hit = cancel_requests(args.ids)
    for i in hit:
        print("%s cancelled (runs already launched keep running)" % i)
    return 0 if hit else 1


def cmd_hosts(args):
    if is_client():
        h = published("hosts.json") or {}
        print("(copy written by the commander %s at %s)" % (commander_label(), fmt_dt(parse_dt(h.get("at")))))
        f = lambda v, fmt="%d": "-" if v is None else fmt % v
        for st in h.get("hosts") or []:
            print("%-5s reachable=%s  train %d  eval %d  free: cpu %s cores, mem %s MB, gpu %s MB (util %s%%)" % (
                st["label"], st.get("reachable"), st.get("n_train") or 0, st.get("n_eval") or 0,
                f(st.get("cpu_free"), "%.1f"), f(st.get("mem_free_mb")), f(st.get("gpu_free_mb")),
                f(st.get("gpu_util"))))
        return 0
    conf = load_conf()
    dash = dashboard()
    led = ledger()
    matched = match_launches(led, dash, dict((c["id"], c) for c in load_conds(dash)))
    for h in hosts_of(conf):
        st = host_state(h, dash, led, matched)
        f = lambda v, fmt="%d": "-" if v is None else fmt % v
        print("%-5s %-8s reachable=%s  train %d/%s  eval %d/%s  free: cpu %s cores, mem %s MB, gpu %s MB (util %s%%)" % (
            h["label"], "enabled" if h.get("enabled") else "disabled", st["reachable"], st["n_train"],
            h.get("max_train"), st["n_eval"], h.get("max_eval"), f(st["cpu_free"], "%.1f"),
            f(st["mem_free_mb"]), f(st["gpu_free_mb"]), f(st.get("gpu_util"))))
    db = load_json(FOOTPRINT, {})
    if db:
        print("measured per training run (cpu cores / mem MB / gpu MB):")
        for k, v in sorted(db.items()):
            print("  %-36s %.1f / %d / %d  (n=%d)" % (k, v["cpu"], v["mem"], v["gpu"], v["n"]))
    print("autorun_max_train_total = %s (training runs autorun keeps running at once, all machines)"
          % (conf.get("autorun_max_train_total") or 2))
    return 0


def cmd_sync_code(args):
    """評価のコードの写しを作り直し、ssh の評価マシン (GPU1・GPU2) へ送る (2026-12-02〜).

    評価の投入ではモデルだけを送るので、評価に関わるコードを変えたらこれを実行する。
    写しを作る前に、手元のコードが読み込めるか (runner.py の import が通るか) を確かめ、
    通らなければ写しを更新しない (入力途中のコードを送らない)。
    共有フォルダのマシン (黒・M2) には、次の評価の投入のときにこの写しから作った束が送られる。
    """
    if is_client():
        print("sync-code works only on the commander")
        return 1
    rc = subprocess.run([sys.executable, "-c", "import runner"], cwd=REPO, capture_output=True, text=True)
    if rc.returncode != 0:
        print("the working tree does not import (snapshot not updated):\n" + rc.stderr.strip()[-1500:])
        return 1
    ex = []
    for e in SYNC_EXCLUDES:
        ex += ["--exclude", e]
    os.makedirs(CODE_FROZEN, exist_ok=True)
    subprocess.run(["rsync", "-a", "--delete"] + ex + [REPO + "/", CODE_FROZEN + "/"], check=True,
                   capture_output=True, timeout=600)
    print("snapshot updated: %s" % CODE_FROZEN)
    hosts = [h for h in hosts_of(load_conf())
             if not h.get("drop") and h.get("eval_repo") and (args.machines or int(h.get("max_eval") or 0) > 0)]
    if args.machines:
        hosts = [h for h in hosts if h["label"] in args.machines]
    ng = 0
    for h in hosts:
        try:
            push_eval_code(h)
            print("%-5s evaluation code sent" % h["label"])
        except Exception as e:
            ng += 1
            print("%-5s FAILED: %s" % (h["label"], e))
    return 1 if ng else 0


def cmd_pull(args):
    """共有フォルダのマシン (黒・M2 など) に git pull --ff-only をさせる / その結果を見る.

    worker が次に動いたとき (5 分おき) に train_repo で git pull する。動いている学習・評価は止めない。
    ssh のマシン (GPU1・GPU2) は対象外 (GPU 版のリポジトリは別に管理する)。
    """
    hosts = dict((h["label"], h) for h in hosts_of(load_conf()) if h.get("drop"))
    labels = args.machines or sorted(hosts)
    bad = [m for m in labels if m not in hosts]
    if bad:
        print("not a shared-folder machine: %s (choose from %s)" % (", ".join(bad), ", ".join(sorted(hosts))))
        return 1
    for m in labels:
        h = hosts[m]
        if args.check:
            done = sorted(glob.glob(os.path.join(h["drop_dir"], "started", "pull_*.json")))
            waiting = glob.glob(os.path.join(h["drop_dir"], "inbox", "pull_*.json"))
            last = load_json(done[-1], {}) if done else {}
            print("%-4s last: %s  %s%s  (code now: %s)" % (
                m, last.get("id", "-"), last.get("result") or "",
                ("ERROR " + last["error"]) if last.get("error") else "",
                drop_status(h).get("train_head")))
            if waiting:
                print("      waiting in inbox: %s" % ", ".join(os.path.basename(w) for w in waiting))
            continue
        job_id = "pull_%s_%s" % (m, time.strftime("%m%d%H%M%S"))
        drop_put(h, "inbox", job_id + ".json", {"id": job_id, "kind": "pull", "host": m})
        print("%s: git pull is queued (%s). The worker runs it within ~5 min; check with `autorun.py pull --check`"
              % (m, job_id))
    return 0


def cmd_stop(args):
    """評価の依頼 (qN) で起動した評価を止める. 親 (eval_lare_factor.py) だけを止め、動いている test.py は最後まで走らせる.

    共有フォルダのマシン (黒・M2) は inbox に stop の指示を置き、worker が次に動いたとき (5 分おき) に止める。
    ssh のマシン (GPU1・GPU2) はその場で止める。依頼そのものは残るので、要らなければ cancel も行う。
    """
    if is_client():
        print("stop works only on the commander")
        return 1
    hosts = dict((h["label"], h) for h in hosts_of(load_conf()))
    jobs = [x for x in ledger() if x.get("kind") == "eval" and x.get("req") in args.ids
            and (not args.machines or x.get("host") in args.machines)]
    if not jobs:
        print("no evaluation launched for %s" % ", ".join(args.ids))
        return 1
    for x in jobs:
        h = hosts.get(x.get("host"))
        if h is None:
            print("%s: unknown host %s" % (x["job"], x.get("host")))
            continue
        if h.get("drop"):
            sid = "stop_%s_%s" % (h["label"], time.strftime("%m%d%H%M%S"))
            drop_put(h, "inbox", sid + ".json", {"id": sid, "kind": "stop", "target": x["job"], "host": h["label"]})
            print("%s on %s: stop is queued (%s). The worker runs it within ~5 min; the result is in "
                  "started/%s.json" % (x["job"], h["label"], sid, sid))
        else:
            # 先頭が python の行だけ (この命令自身のシェル・awk の行は外れる)。
            # 親だけに SIGTERM を送るので子の test.py は走り続ける
            cmd = ("ps -eo pid=,args= | awk '$2 ~ /python/ && /eval_lare_factor[.]py/ && /jobs\\/%s[.]json/ {print $1}'"
                   " | xargs -r kill -TERM; echo done" % x["job"])
            rc, out, err = run_on(h, cmd)
            print("%s on %s: %s" % (x["job"], h["label"], "SIGTERM sent" if rc == 0 else "failed: " + err.strip()))
    return 0


def cmd_kill_train(args):
    """学習の依頼 (qN) のうち、学習が終わったのにプロセスが残っているものを止める (共有フォルダのマシンだけ).

    依頼が done / cancelled のときだけ指示を出す (動いている学習を誤って止めない)。
    worker が次に動いたとき (5 分おき) に止め、結果は started/<指示 id>.json に残る。
    """
    if is_client():
        print("kill-train works only on the commander")
        return 1
    hosts = dict((h["label"], h) for h in hosts_of(load_conf()))
    status = dict((r["id"], r.get("status")) for r in load_queue())
    for rid in args.ids:
        if status.get(rid) not in ("done", "cancelled"):
            print("%s: request is %s, not done; skipped (this command is only for finished training)"
                  % (rid, status.get(rid)))
            continue
        jobs = [x for x in ledger() if x.get("kind") == "train" and x.get("req") == rid
                and (not args.machines or x.get("host") in args.machines)]
        for x in jobs:
            h = hosts.get(x.get("host"))
            if h is None or not h.get("drop"):
                print("%s: %s is not a shared-folder machine; skipped" % (x["job"], x.get("host")))
                continue
            sid = "kill_%s_%s_%s" % (h["label"], rid, time.strftime("%m%d%H%M%S"))
            drop_put(h, "inbox", sid + ".json", {"id": sid, "kind": "kill_train", "target": x["job"],
                                                 "host": h["label"]})
            print("%s on %s: kill is queued (%s). The worker runs it within ~5 min; the result is in "
                  "started/%s.json" % (x["job"], h["label"], sid, sid))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description="Run LDRP training / evaluation requests on several machines.")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("find", help="find plan conditions (all words must match)")
    f.add_argument("words", nargs="+")
    f.add_argument("--limit", type=int, default=20)
    f.add_argument("--policy-only", action="store_true", help="skip the LaRe-model groups")
    a = sub.add_parser("add", help="add a request")
    a.add_argument("kind", choices=["train", "eval"])
    a.add_argument("ids", nargs="+", help="condition ids from `find`")
    a.add_argument("-n", type=int, default=1, help="number of training runs (train)")
    a.add_argument("--then-eval", action="store_true", help="evaluate the runs when training finishes (train)")
    a.add_argument("--machines", help="comma separated host labels to use (default: all enabled)")
    a.add_argument("--arrivals", help='e.g. "8x5=fixed,mmpp,bernoulli:0.05;aoba00=fixed,mmpp,bernoulli:0.01"')
    a.add_argument("--reassign", help="execution-time reassign to evaluate, e.g. F,T (default both)")
    a.add_argument("--like", metavar="ID", help="(train) copy the parameters of this condition's runs when the "
                                                "requested condition has no run yet (use with --lare-model)")
    a.add_argument("--lare-model", metavar="FILE", help="(train, with --like) LaRe-Path model file name to use "
                                                        "instead of the one in the --like runs")
    a.add_argument("--series", metavar="NAME", help="(train) requests with the same series name run one at a "
                                                    "time, in the order they were added")
    a.add_argument("--factor-version", type=int, metavar="N", help="(train, with --like) LaRe-Path evaluation "
                   "function version (env_args.lare_path_factor_version) to use instead of the --like runs' one")
    a.add_argument("--set", action="append", metavar="NAME=VALUE",
                   help="(train, with --like) override an env_args value of the --like runs, e.g. "
                        "--set key=drp_env:drp_safe-2agent_map_8x5-v2 (repeatable)")
    a.add_argument("--cfg", action="append", metavar="NAME=VALUE",
                   help="(train, with --like) override an epymarl config value of the --like runs, e.g. "
                        "--cfg reda_jumpstart_frac=0.4 (repeatable)")
    a.add_argument("--assigner", choices=("tp", "ppo", "reda", "reda_nojs", "hungarian"),
                   help="(train, with --like) task assigner used while training the policy, instead of the --like "
                        "runs' one (sets epymarl's task_assigner; reda needs the "
                        "REDA code, reda_nojs = REDA without jumpstart, hungarian = fixed Hungarian assignment, not "
                        "trained)")
    s = sub.add_parser("status", help="show requests")
    s.add_argument("ids", nargs="*")
    s.add_argument("--all", action="store_true", help="include finished / cancelled requests")
    c = sub.add_parser("cancel", help="cancel requests (launched runs keep running)")
    c.add_argument("ids", nargs="+")
    sub.add_parser("order", help="show open requests in the order they are launched")
    m = sub.add_parser("move", help="change the order of requests (launch earlier / later)")
    m.add_argument("ids", nargs="+")
    mg = m.add_mutually_exclusive_group(required=True)
    mg.add_argument("--top", action="store_true", help="move to the front")
    mg.add_argument("--bottom", action="store_true", help="move to the end")
    mg.add_argument("--before", metavar="ID", help="put just before this request")
    mg.add_argument("--after", metavar="ID", help="put just after this request")
    sub.add_parser("hosts", help="show machines and free slots")
    g = sub.add_parser("pull", help="make shared-folder machines (e.g. 黒, M2) run git pull --ff-only")
    g.add_argument("machines", nargs="*", help="host labels (default: all shared-folder machines)")
    g.add_argument("--check", action="store_true", help="show the result of the last pull instead")
    sc = sub.add_parser("sync-code", help="snapshot the working tree's code and send it to the evaluation "
                                          "machines (evaluations themselves only send models)")
    sc.add_argument("--machines", type=lambda s: [x for x in s.split(",") if x], default=None,
                    help="only these hosts (comma separated; default: ssh hosts with max_eval > 0)")
    st = sub.add_parser("stop", help="stop evaluations launched for these requests (running test.py runs finish)")
    st.add_argument("ids", nargs="+")
    st.add_argument("--machines", type=lambda s: [x for x in s.split(",") if x], default=None,
                    help="only these hosts (comma separated)")
    kt = sub.add_parser("kill-train", help="kill leftover processes of finished training requests "
                                           "(shared-folder machines only)")
    kt.add_argument("ids", nargs="+")
    kt.add_argument("--machines", type=lambda s: [x for x in s.split(",") if x], default=None,
                    help="only these hosts (comma separated)")
    sub.add_parser("pause", help="stop launching new jobs")
    sub.add_parser("resume", help="resume launching")
    t = sub.add_parser("tick", help="launch what can be launched now")
    t.add_argument("--dry-run", action="store_true", help="show what would be launched (all hosts, nothing started)")
    args = p.parse_args(argv)

    if args.cmd == "find":
        return cmd_find(args)
    if args.cmd in ("add", "cancel", "move") or (args.cmd == "tick" and not args.dry_run):
        with queue_lock():
            return _main_locked(args)
    if args.cmd == "order":
        return cmd_order(args)
    return _main_locked(args)


def _main_locked(args):
    if args.cmd == "add":
        return cmd_add(args)
    if args.cmd == "move":
        return cmd_move(args)
    if args.cmd == "status":
        return cmd_status(args)
    if args.cmd == "cancel":
        return cmd_cancel(args)
    if args.cmd == "hosts":
        return cmd_hosts(args)
    if args.cmd == "pull":
        return cmd_pull(args)
    if args.cmd == "sync-code":
        return cmd_sync_code(args)
    if args.cmd == "stop":
        return cmd_stop(args)
    if args.cmd == "kill-train":
        return cmd_kill_train(args)
    if args.cmd == "pause":
        set_pause(True)
        print(("sent to the commander: " if is_client() else "") + "paused. running jobs are not touched.")
        return 0
    if args.cmd == "resume":
        set_pause(False)
        print(("sent to the commander: " if is_client() else "") + "resumed.")
        return 0
    if args.cmd == "tick":
        tick(dry_run=args.dry_run)
        return 0


if __name__ == "__main__":
    sys.exit(main())
