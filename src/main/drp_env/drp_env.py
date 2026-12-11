import gym
import numpy as np
import sys
import copy
import os


from drp_env.state_repre import REGISTRY
from drp_env.EE_map import MapMake
from drp_env.gui_task import GUI_tasklist

sys.path.append(os.path.join(os.path.dirname(__file__), ''))

class DrpEnv(gym.Env):
	def __init__(self,
			agent_num,
			speed,
			start_ori_array,
			goal_array,
			visu_delay,
			state_repre_flag,
			time_limit,
			collision,
			map_name="map_3x3",
			reward_list={"goal": 100, "collision": -10, "wait": -10, "move": -1},
			task_flag=True,
			task_list =None,
			use_lare_path=False,
			use_lare_path_training=False,
			lare_path_factor_dim=10,
			lare_path_decoder_hidden_dim=64,
			lare_path_decoder_n_layers=3,
			lare_path_use_transformer=False,
			lare_path_transformer_heads=4,
			lare_path_transformer_depth=2,
			lare_path_buffer_capacity=1024,
			lare_path_min_buffer=256,
			lare_path_update_freq=128,
			lare_path_batch_size=256,
			lare_path_lr=5e-4,
			use_pretrained_lare_path=False,
			pretrained_lare_path_model_name="QMIX_PATH_Safe_map_8x5_2agents_5.0M_checkpoint.pth",
			use_finetuning_lare_path=False,
			finetuning_lare_path_model_name="Safe_QMIX_PATH_map_8x5_2agents_6.7M_checkpoint.pth",
			lare_path_autosave=True,
			lare_path_autosave_path=None,
			lare_path_save_dir=None,
			# --- LaRe-Task (System B) ---
			use_lare_task=False,
			use_lare_task_training=True,
			lare_task_factor_dim=10,
			lare_task_decoder_hidden_dim=64,
			lare_task_decoder_n_layers=2,
			lare_task_buffer_capacity=1024,
			lare_task_min_buffer=256,
			lare_task_update_freq=128,
			lare_task_batch_size=256,
			lare_task_lr=5e-4,
			use_pretrained_lare_task=False,
			pretrained_lare_task_model_name=None,
			use_finetuning_lare_task=False,
			finetuning_lare_task_model_name=None,
			lare_task_autosave=False,
			lare_task_autosave_path=None,
			lare_task_save_dir=None,           # deprecated: 旧 saved_models/ 用 (load の後方互換解決にのみ使用)
			# 保存間引きしきい値 (= 累積環境ステップ). デフォルト 500_000 = 0.5M ごとに保存.
			# 学習頻度 (update_freq) とは独立. 0 にすると毎更新ごとに保存.
			lare_path_save_freq_steps=500_000,
			lare_path_factor_version=1,	# LaRe-Path の評価関数の版 (src/lare/path/factor_versions.py)
			lare_path_train_start_step=0,	# デコーダを更新開始するステップ数
			lare_path_target="return",
			lare_task_save_freq_steps=500_000,
			lare_device="auto",
			# PBS 互換モード: True にすると待機分岐で current_goal を非 None に保つ
			# (PBS の path 計画で必要). False にすると SafeEnv の保護が待機 agent
			# にも効く. デフォルト False = 安全制御優先 (詳細は CLAUDE.md).
			pbs_mode=False,
			allow_reassign_before_pickup=False,
			default_task_assigner="tp",
			use_dynamic_agents = False,
			randomize_initial_active = False,
			min_active_agents = 1,
			max_active_agents = None,
			initial_active_num = None,
			# station ノードを pickup/dropoff から除外するか.
			# None (デフォルト) = use_dynamic_agents に連動 (動的なら除外, 固定なら除外しない).
			# True / False で明示指定も可能. 評価で動的と固定のタスク列を揃えるときは
			# 両条件に True を渡す (design/aamas_submission.md の DiD 比較の前提).
			exclude_station_from_tasks = None,
			task_arrival = "fixed",	# "fixed" / "bernoulli" / "mmpp"
			task_density = 0.3,
			task_p_high = 0.8,
			task_p_low = 0.1,
			task_switch_prob = 0.01,
			# --- 到着プロセスのエピソード毎ランダム化 (既定 False = 従来動作) ---
			# True にすると reset() ごとに bernoulli(p ランダム) / mmpp を引き直す.
			# 学習時に使う (1 方策を全シナリオで評価するため). 評価時は False.
			randomize_task_arrival = False,
			mmpp_ratio = 0.5,			# MMPP を引く確率 (残りが bernoulli)
			rand_p_min = 0.01,			# bernoulli p の下限
			rand_p_max = 0.10,			# bernoulli p の上限
			# --- 評価用: エピソード k の乱数を (base + k) で固定 ---
			# 条件間でタスク列・開始位置を完全に一致させ, ペア比較を可能にする.
			# None = 従来動作 (グローバル np.random を継続使用).
			episode_seed_base = None,
		  ):
		self.agent_num = agent_num
		self.n_agents = agent_num # for epymarl
		self.pbs_mode = bool(pbs_mode)
		self.state_repre_flag = state_repre_flag
		self.map_name = map_name
		self.speed = speed
		self.visu_delay = visu_delay
		self.start_ori_array = start_ori_array
		self.goal_array = goal_array

		# reward
		self.r_goal = reward_list["goal"]
		self.r_coll = reward_list["collision"]
		self.r_wait = reward_list["wait"]
		self.r_move = reward_list["move"]

		# collision machnism
		self.collision = collision

		self.time_limit = time_limit

		self.colli_distan_value = self.speed
		self.r_flag = 0
		self.flag_indicate = 0
		self.episode_account = 0

		# for tasklist
		self.task_completion = 0

		self.distance_from_start = np.zeros(self.agent_num)

		# create ee_env and pass self.variable
		self.ee_env = MapMake(self.agent_num, self.start_ori_array, self.goal_array, self.map_name)
		self.pos = self.ee_env.pos
		self.start_ori_array = self.ee_env.start_ori_array
		self.goal_array = self.ee_env.goal_array
		self.G = self.ee_env.G
		self.edge_labels = self.ee_env.edge_labels # unused

		self.current_goal  = [ None for i in range(self.agent_num)]

		self.obs_manager = REGISTRY[self.state_repre_flag](self)

		# create gym-like mdp elements
		self.n_nodes = len(self.G.nodes)
		self.n_actions = self.n_nodes
		self.action_space = gym.spaces.Tuple(tuple([gym.spaces.Discrete(self.n_nodes)] * self.agent_num))

		obs_box = self.obs_manager.get_obs_box()
		self.observation_space = gym.spaces.Tuple(tuple([obs_box] * self.agent_num))

		self.log = {}

		# flag for tasklist
		self.is_tasklist = task_flag
		self.current_tasklist=[]
		self.assigned_tasks=[]#エージェントが割り当てられたタスク(未ピックを含む)
		self.assigned_list=[]#未実行のタスクとエージェントの割り当て表
		self.task_num = 10 # for tasklist, each agent can have 2 tasks at most
		self.alltasks = task_list
		self._auto_tasks = (task_list is None)
		self.allow_reassign_before_pickup = allow_reassign_before_pickup
		if default_task_assigner not in ("tp", "hungarian"):
			raise ValueError(f"default_task_assigner must be one of 'tp' or 'hungarian', but got {default_task_assigner}")
		self.default_task_assigner = default_task_assigner
		self._reassign_event = False
		self.task_arrival = task_arrival
		self.task_density = task_density
		self.task_p_high = task_p_high
		self.task_p_low = task_p_low
		self.task_switch_prob = task_switch_prob
		self.use_dynamic_agents = bool(use_dynamic_agents)
		self.randomize_initial_active = bool(randomize_initial_active)
		self.min_active_agents = int(min_active_agents)
		self.max_active_agents = max_active_agents
		self.initial_active_num = initial_active_num
		# None なら use_dynamic_agents に連動させる (動的学習では常に station を除外).
		self.exclude_station_from_tasks = self.use_dynamic_agents if exclude_station_from_tasks is None \
			else bool(exclude_station_from_tasks)
		self.station_nodes = list(getattr(self.ee_env, "station_nodes", []))
		self.active = [True] * self.agent_num		    # エージェントがアクティブ状態ならTrue
		self.pending_off = [False] * self.agent_num   	# ステーションノードに戻るエージェントはTrue
		# 到着プロセスのランダム化 (エピソード毎に引き直す. 学習時に使う)
		self.randomize_task_arrival = bool(randomize_task_arrival)
		self.mmpp_ratio = float(mmpp_ratio)
		self.rand_p_min = float(rand_p_min)
		self.rand_p_max = float(rand_p_max)
		# 評価用のエピソード単位 seed (None なら従来動作)
		self.episode_seed_base = episode_seed_base

		if self.is_tasklist:
			self.ee_env.task_flag_on()

		# --- LaRe-Path (System A) ---
		# Mirrors Safe-TSL-DBCT's 4 modes:
		#   (1) use_lare_path=False                                                  -> baseline (no LaRe)
		#   (2) use_lare_path=True (pretrained=False, finetuning=False)              -> train online from scratch
		#   (3) use_lare_path=True, use_pretrained_lare_path=True                    -> load + freeze (inference only)
		#   (4) use_lare_path=True, use_finetuning_lare_path=True                    -> load + continue training
		# Pretrained takes precedence over finetuning if both are set.
		self.use_lare_path = bool(use_lare_path)
		self.use_lare_path_training = bool(use_lare_path_training)
		self.use_pretrained_lare_path = bool(use_pretrained_lare_path)
		self.pretrained_lare_path_model_name = pretrained_lare_path_model_name
		self.use_finetuning_lare_path = bool(use_finetuning_lare_path)
		self.finetuning_lare_path_model_name = finetuning_lare_path_model_name
		self.lare_path_autosave = bool(lare_path_autosave)
		self.lare_path_autosave_path = lare_path_autosave_path
		self.lare_path_save_dir = lare_path_save_dir
		self.lare_path_module = None
		self._lare_prev_onehot_pos = None
		self._lare_current_colliding_pairs = None
		# Cumulative step counter — saved-model filename の "{N.N}M" トークンに使う.
		# epymarl 経路では set_train_step(t_env) で外部から train step だけを反映
		# させたいので, 一度 set_train_step が呼ばれて _lare_step_externally_set が
		# True になったら以降 step() での auto-increment を停止する.
		# 呼ばれなかった場合 (test.py 等) は従来通り step() ごとに +1.
		self._lare_total_step_account = 0
		self._lare_step_externally_set = False

		# --- LaRe-Task (System B) ---
		self.use_lare_task = bool(use_lare_task)
		self.use_lare_task_training = bool(use_lare_task_training)
		self.use_pretrained_lare_task = bool(use_pretrained_lare_task)
		self.pretrained_lare_task_model_name = pretrained_lare_task_model_name
		self.use_finetuning_lare_task = bool(use_finetuning_lare_task)
		self.finetuning_lare_task_model_name = finetuning_lare_task_model_name
		self.lare_task_autosave = bool(lare_task_autosave)
		self.lare_task_autosave_path = lare_task_autosave_path
		self.lare_task_save_dir = lare_task_save_dir
		self.lare_task_module = None
		# Parallel to current_tasklist: per-task creation step (set when task added).
		self._lare_task_creation_steps = []
		# 保存間引きしきい値 (累積環境ステップ単位). LaRe-Path/Task の自動保存に適用.
		self.lare_path_save_freq_steps = int(lare_path_save_freq_steps)
		self.lare_path_factor_version = int(lare_path_factor_version)
		self.lare_path_train_start_step = int(lare_path_train_start_step)
		if lare_path_target not in ("return", "completion"):
			raise ValueError(f"lare_path_target must be one of 'return' or 'completion', but got {lare_path_target}")
		self.lare_path_target = lare_path_target
		self._lare_prev_completion = 0
		self.lare_task_save_freq_steps = int(lare_task_save_freq_steps)
		self.lare_device = lare_device  # 内部用に保存. "auto" を解決して torch.device にするのは各モジュールの初期化時.

		if self.use_lare_path:
			self._init_lare_path(
				factor_dim=lare_path_factor_dim,
				decoder_hidden_dim=lare_path_decoder_hidden_dim,
				decoder_n_layers=lare_path_decoder_n_layers,
				use_transformer=lare_path_use_transformer,
				transformer_heads=lare_path_transformer_heads,
				transformer_depth=lare_path_transformer_depth,
				buffer_capacity=lare_path_buffer_capacity,
				min_buffer=lare_path_min_buffer,
				update_freq=lare_path_update_freq,
				batch_size=lare_path_batch_size,
				learning_rate=lare_path_lr,
				lare_device=self.lare_device,
			)
		else:
			print("⚪ [LaRe-Path] Disabled - using env reward (baseline)")

		if self.use_lare_task:
			self._init_lare_task(
				factor_dim=lare_task_factor_dim,
				decoder_hidden_dim=lare_task_decoder_hidden_dim,
				decoder_n_layers=lare_task_decoder_n_layers,
				buffer_capacity=lare_task_buffer_capacity,
				min_buffer=lare_task_min_buffer,
				update_freq=lare_task_update_freq,
				batch_size=lare_task_batch_size,
				learning_rate=lare_task_lr,
				lare_device=self.lare_device,
			)
		else:
			print("⚪ [LaRe-Task] Disabled - using env reward (baseline)")

		# どの報酬モードで動いているかを1行で明示 (NoLaRe / Scratch / Pretrained / Finetuning)
		self._print_reward_mode_banner()

		#for rendering
		#if self.is_tasklist:
		#	self.taskgui=GUI_tasklist()

	# ---------------- LaRe-Path naming helpers (Safe-TSL-DBCT convention) ----------------
	def _lare_repo_root(self):
		return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

	def _lare_default_save_dir(self):
		# autosave 出力先 (= 大量に蓄積される). 固定パス. gitignore 対象.
		return os.path.join(self._lare_repo_root(), "src", "lare", "path", "checkpoints")

	def _lare_default_models_dir(self):
		# pretrained / finetuning ロード元 (= 整理済み). 固定パス. git 公開対象.
		return os.path.join(self._lare_repo_root(), "src", "lare", "path", "models")

	def _lare_legacy_saved_models_dir(self):
		# 旧 saved_models/ ディレクトリ. 後方互換のため load 解決パスに残す.
		return self.lare_path_save_dir or os.path.join(self._lare_repo_root(), "src", "lare", "path", "saved_models")

	def _lare_get_safe_prefix(self):
		"""Return "Safe" if running under SafeEnv (drp_safe-...), else ""."""
		return "Safe" if self.__class__.__name__ == "SafeEnv" else ""

	def _lare_get_algorithm_name(self):
		"""Detect algorithm name from CLI (--config=qmix etc.) — uppercased.

		Falls back to the configured path_planner-like hint, then "UNKNOWN".
		"""
		try:
			argv = list(sys.argv)
			for i, a in enumerate(argv):
				if a == "--config" and i + 1 < len(argv):
					return str(argv[i + 1]).upper()
				if a.startswith("--config="):
					return a.split("=", 1)[1].upper()
		except Exception:
			pass
		return "UNKNOWN"

	def _lare_get_steps_str(self):
		"""Format cumulative step count as "X.YM" (Safe-TSL-DBCT style)."""
		steps_in_millions = self._lare_total_step_account / 1_000_000
		return f"{steps_in_millions:.1f}M"

	def _lare_get_path_steps_str(self):
		start = self.lare_path_train_start_step / 1_000_000
		end = self._lare_total_step_account / 1_000_000
		return f"{start:.1f}M-{end:.1f}M"

	def _lare_get_source_base_name(self):
		"""For finetuning: model_name から ".pth"/"_final"/"_checkpoint"/先頭 "FT_" を除いた
		ベース名を返す (FT_ プレフィックスの多重付与を防ぐ). model_name は models/ 配下の
		ファイル名だが, 念のため os.path.basename でディレクトリ成分も剥がす."""
		model_name = self.finetuning_lare_path_model_name
		if not model_name:
			return "unknown_source"
		try:
			name = os.path.basename(str(model_name))
			if name.endswith(".pth"):
				name = name[:-4]
			name = name.replace("_final", "").replace("_checkpoint", "")
			while name.startswith("FT_"):
				name = name[3:]
			return name or "unknown_source"
		except Exception:
			return "unknown_source"

	def _lare_build_save_filename(self, suffix):
		"""Assemble filename for LaRe-Path checkpoints.

		Scratch:    "{Safe_}{ALGO}_PATH_{map}_{N}agents_{S}M_{suffix}.pth"
		Finetuning: "FT_{Safe_}{source_base}_{map}_{N}agents_{S}M_{suffix}.pth"
		The "Safe_" prefix is omitted entirely for non-Safe envs (no leading "_").
		The PATH token disambiguates path-system models from LaRe-Task ones; folders
		(src/lare/path/saved_models/ vs src/lare/task/saved_models/) provide the
		primary separation.
		"""
		safe = self._lare_get_safe_prefix()
		safe_seg = f"{safe}_" if safe else ""
		algo = self._lare_get_algorithm_name()
		map_name = getattr(self, "map_name", "unknown_map")
		agents = getattr(self, "agent_num", "?")
		steps = self._lare_get_path_steps_str()
		if self.use_finetuning_lare_path and self.finetuning_lare_path_model_name:
			source = self._lare_get_source_base_name()
			return f"FT_{source}_{safe_seg}{map_name}_{agents}agents_{steps}_{suffix}.pth"
		# 評価関数の版 1 (今まで) は付けない。2 以降は PATH の後ろに F2 のように付ける
		ver = f"F{self.lare_path_factor_version}_" if self.lare_path_factor_version != 1 else ""
		tc = "TC_" if self.lare_path_target == "completion" else ""
		return f"{algo}_PATH_{ver}{tc}{safe_seg}{map_name}_{agents}agents_{steps}_{suffix}.pth"

	def _lare_resolve_autosave_path(self):
		"""Decide the autosave path for the current run.

		Priority:
		  1. explicit `lare_path_autosave_path` (used as-is)
		  2. `lare_path_autosave=True` -> auto-generated filename under `lare_path_save_dir`
		  3. None (autosave disabled)
		"""
		if self.lare_path_autosave_path:
			return self.lare_path_autosave_path
		if self.lare_path_autosave:
			fname = self._lare_build_save_filename("checkpoint")
			return os.path.join(self._lare_default_save_dir(), fname)
		return None

	# ---------------- LaRe-Task naming helpers (Safe-TSL-DBCT convention, _LARETASK suffix) ----------------
	def _lare_task_default_save_dir(self):
		# autosave 出力先 (Task 側). 固定パス. gitignore 対象.
		return os.path.join(self._lare_repo_root(), "src", "lare", "task", "checkpoints")

	def _lare_task_default_models_dir(self):
		# pretrained / finetuning ロード元 (Task 側). 固定パス. git 公開対象.
		return os.path.join(self._lare_repo_root(), "src", "lare", "task", "models")

	def _lare_task_legacy_saved_models_dir(self):
		# 旧 saved_models/ (Task 側). load の後方互換解決パスに残す.
		return self.lare_task_save_dir or os.path.join(self._lare_repo_root(), "src", "lare", "task", "saved_models")

	def _lare_task_get_source_base_name(self):
		model_name = self.finetuning_lare_task_model_name
		if not model_name:
			return "unknown_source"
		try:
			name = os.path.basename(str(model_name))
			if name.endswith(".pth"):
				name = name[:-4]
			name = name.replace("_final", "").replace("_checkpoint", "")
			while name.startswith("FT_"):
				name = name[3:]
			return name or "unknown_source"
		except Exception:
			return "unknown_source"

	def _lare_task_build_save_filename(self, suffix):
		"""Filename for LaRe-Task models. TASK token + folder separation distinguishes from path models.

		Scratch:    "{Safe_}{ALGO}_TASK_{map}_{N}agents_{S}M_{suffix}.pth"
		Finetuning: "FT_{source_base}_{Safe_}{map}_{N}agents_{S}M_{suffix}.pth"
		"""
		safe = self._lare_get_safe_prefix()
		safe_seg = f"{safe}_" if safe else ""
		algo = self._lare_get_algorithm_name()
		map_name = getattr(self, "map_name", "unknown_map")
		agents = getattr(self, "agent_num", "?")
		steps = self._lare_get_steps_str()
		if self.use_finetuning_lare_task and self.finetuning_lare_task_model_name:
			source = self._lare_task_get_source_base_name()
			return f"FT_{source}_{safe_seg}{map_name}_{agents}agents_{steps}_{suffix}.pth"
		return f"{algo}_TASK_{safe_seg}{map_name}_{agents}agents_{steps}_{suffix}.pth"

	def _lare_task_resolve_autosave_path(self):
		if self.lare_task_autosave_path:
			return self.lare_task_autosave_path
		if self.lare_task_autosave:
			fname = self._lare_task_build_save_filename("checkpoint")
			return os.path.join(self._lare_task_default_save_dir(), fname)
		return None

	def _reward_mode_label(self, system):
		"""報酬モードの実態を絵文字付き1語で返す: NoLaRe / Scratch / Pretrained / Finetuning."""
		if system == "path":
			use, module = self.use_lare_path, self.lare_path_module
			pre = self.use_pretrained_lare_path and self.pretrained_lare_path_model_name
			fin = self.use_finetuning_lare_path and self.finetuning_lare_path_model_name
			training = self.use_lare_path_training
		else:
			use, module = self.use_lare_task, self.lare_task_module
			pre = self.use_pretrained_lare_task and self.pretrained_lare_task_model_name
			fin = self.use_finetuning_lare_task and self.finetuning_lare_task_model_name
			training = self.use_lare_task_training

		if not use or module is None:
			return "⚪ NoLaRe (env reward)"
		if pre:
			return "🧊 Pretrained (frozen / inference)"
		if fin:
			return "🔧 Finetuning (load + train)"
		return f"🌱 Scratch (online train, training={training})"

	def _print_reward_mode_banner(self):
		"""env 初期化完了時に, Path/Task 両システムの報酬モードを絵文字付きで1行表示."""
		print(
			"🎯 [REWARD MODE]  "
			f"Path: {self._reward_mode_label('path')}   |   "
			f"Task: {self._reward_mode_label('task')}"
		)

	def reset_prepick_assignments(self):
		"""Wipe pre-pickup task assignments on an event so they can be re-matched.
		Called by the runner before assign_task. No-op when the flag is OFF or no event fired.
		Agents that have already picked up (en route to dropoff) and their tasks are preserved."""
		if not self.allow_reassign_before_pickup:
			return
		if not self._reassign_event:
			return
		self._reassign_event = False
		for j in range(len(self.assigned_list)):
			self.assigned_list[j] = -1
		for i in range(self.agent_num):
			if self.assigned_tasks[i] != [] and self.goal_array[i] == self.assigned_tasks[i][0]:
				self.assigned_tasks[i] = []

	def _init_lare_path(self, factor_dim, decoder_hidden_dim, decoder_n_layers,
						use_transformer, transformer_heads, transformer_depth,
						buffer_capacity, min_buffer, update_freq, batch_size, learning_rate, lare_device="auto"):
		"""Initialize LaRe-Path module. Falls back silently to disabled mode on import failure."""
		try:
			# Resolve the LDRP repo root and add it to sys.path so `src.lare.*` imports work.
			repo_root = self._lare_repo_root()
			if repo_root not in sys.path:
				sys.path.append(repo_root)
			from src.lare.path.lare_path_module import LaRePathConfig, LaRePathModule

			# Decide effective training/frozen flags based on the mode.
			pretrained = self.use_pretrained_lare_path and self.pretrained_lare_path_model_name
			finetuning = (
				self.use_finetuning_lare_path
				and self.finetuning_lare_path_model_name
				and not pretrained
			)
			# Pretrained -> frozen; finetuning -> trainable (continues from loaded weights);
			# scratch -> trainable.
			cfg_frozen = bool(pretrained)
			# autosave only when training (scratch or finetune). When the user gives an
			# explicit path, freeze it; otherwise use a callable so the {N.N}M token
			# in the filename reflects the cumulative step count at each save time.
			if cfg_frozen:
				autosave = None
			elif self.lare_path_autosave_path:
				autosave = self.lare_path_autosave_path
			elif self.lare_path_autosave:
				autosave = self._lare_resolve_autosave_path
			else:
				autosave = None

			cfg = LaRePathConfig(
				factor_dim=factor_dim,
				factor_version=self.lare_path_factor_version,
				decoder_hidden_dim=decoder_hidden_dim,
				decoder_n_layers=decoder_n_layers,
				use_transformer=use_transformer,
				transformer_heads=transformer_heads,
				transformer_depth=transformer_depth,
				transformer_seq_length=self.time_limit,
				buffer_capacity=buffer_capacity,
				seq_length=self.time_limit,
				min_buffer=min_buffer,
				update_freq=update_freq,
				batch_size=batch_size,
				learning_rate=learning_rate,
				use_lare_training=self.use_lare_path_training,
				frozen=cfg_frozen,
				autosave_path=autosave,
				save_freq_steps=self.lare_path_save_freq_steps,
				device=lare_device,
				train_start_step=self.lare_path_train_start_step,
				target=self.lare_path_target,
			)
			self.lare_path_module = LaRePathModule(self, cfg)

			# Resolve and load weights for pretrained / finetuning modes.
			if pretrained:
				self._load_lare_path_weights(self.pretrained_lare_path_model_name, freeze=True, label="PRETRAINED")
			elif finetuning:
				self._load_lare_path_weights(self.finetuning_lare_path_model_name, freeze=False, label="FINETUNE")
			else:
				print(
					f"🌱 [LaRe-Path] Scratch (online train, training={self.use_lare_path_training}, "
					f"factors={factor_dim})"
				)
		except (FileNotFoundError, ValueError):
			# 指定したモデルが無い・読めない・評価関数の版が合わない。
			# 環境の報酬に黙って戻すと use_lare_path=False のまま学習が進み、config.json には
			# 「LaRe あり」と残るので後から見分けられない (2026-10-15 に GPU で 4 本が LaRe なしで走った)
			raise
		except Exception as e:
			print(f"[LaRe-Path] Failed to initialize, falling back to env reward: {e}")
			self.use_lare_path = False
			self.lare_path_module = None

	def _load_lare_path_weights(self, model_name, freeze, label):
		"""`model_name` (= src/lare/path/models/ 配下のファイル名) を解決して
		module.load_model(..., freeze=freeze) を呼ぶ.

		解決ルール:
		  - src/lare/path/models/ 配下のファイル名として解釈
		  - 拡張子 .pth は省略可 (自動補完)

		例: pretrained_lare_path_model_name = "Safe_QMIX_PATH_map_8x5_2agents_1.0M_checkpoint"
		    → src/lare/path/models/Safe_QMIX_PATH_map_8x5_2agents_1.0M_checkpoint.pth をロード

		ファイルが見つからない場合は scratch fallback せず, FileNotFoundError で
		プロセスを停止する (指定ミスを早期に検知するため).
		"""
		models_dir = self._lare_default_models_dir()
		resolved = os.path.join(models_dir, model_name)
		if not resolved.endswith(".pth"):
			resolved += ".pth"

		if not os.path.exists(resolved):
			msg = (
				f"[LaRe-Path][{label}] Model not found: {resolved}\n"
				f"  期待される置き場: {models_dir}/\n"
				f"  指定: pretrained_lare_path_model_name = '{model_name}'\n"
				f"  → ファイル名のタイポ, または models/ への配置忘れがないか確認."
			)
			print("⚠️ " + msg)
			raise FileNotFoundError(msg)

		try:
			self.lare_path_module.load_model(resolved, freeze=freeze)
			emoji = "🧊" if freeze else "🔧"
			mode = "frozen (inference only)" if freeze else "trainable (finetuning)"
			print(f"{emoji} [LaRe-Path][{label}] Loaded {resolved} - {mode}")
		except Exception as e:
			# 壊れたファイル・形の違うデコーダなど。scratch に切り替えて続けると、
			# 事前学習ありのつもりで事前学習なしの run になるので止める
			raise ValueError(f"[LaRe-Path][{label}] Load failed: {resolved}: {e}") from e

	# ---------------- LaRe-Task initialisation / weight-loading ----------------
	def _init_lare_task(self, factor_dim, decoder_hidden_dim, decoder_n_layers,
						buffer_capacity, min_buffer, update_freq, batch_size, learning_rate, lare_device="auto"):
		try:
			repo_root = self._lare_repo_root()
			if repo_root not in sys.path:
				sys.path.append(repo_root)
			from src.lare.task.lare_task_module import LaReTaskConfig, LaReTaskModule

			pretrained = self.use_pretrained_lare_task and self.pretrained_lare_task_model_name
			finetuning = (
				self.use_finetuning_lare_task
				and self.finetuning_lare_task_model_name
				and not pretrained
			)
			cfg_frozen = bool(pretrained)
			if cfg_frozen:
				autosave = None
			elif self.lare_task_autosave_path:
				autosave = self.lare_task_autosave_path
			elif self.lare_task_autosave:
				autosave = self._lare_task_resolve_autosave_path
			else:
				autosave = None

			cfg = LaReTaskConfig(
				factor_dim=factor_dim,
				decoder_hidden_dim=decoder_hidden_dim,
				decoder_n_layers=decoder_n_layers,
				buffer_capacity=buffer_capacity,
				min_buffer=min_buffer,
				update_freq=update_freq,
				batch_size=batch_size,
				learning_rate=learning_rate,
				use_lare_training=self.use_lare_task_training,
				frozen=cfg_frozen,
				autosave_path=autosave,
				save_freq_steps=self.lare_task_save_freq_steps,
				device=lare_device,
			)

			# Reuse LaRe-Path's graph_diameter when available (saves a Dijkstra all-pairs).
			gd = None
			if self.lare_path_module is not None:
				gd = float(getattr(self.lare_path_module, "graph_diameter", None) or 0.0) or None
			self.lare_task_module = LaReTaskModule(self, cfg, graph_diameter=gd)

			if pretrained:
				self._load_lare_task_weights(self.pretrained_lare_task_model_name, freeze=True, label="PRETRAINED")
			elif finetuning:
				self._load_lare_task_weights(self.finetuning_lare_task_model_name, freeze=False, label="FINETUNE")
			else:
				print(
					f"🌱 [LaRe-Task] Scratch (online train, training={self.use_lare_task_training}, "
					f"factors={factor_dim})"
				)
		except (FileNotFoundError, ValueError):
			# 指定したモデルが無い・読めない。環境の報酬に黙って戻すと use_lare_task=False の
			# まま学習が進み、config.json には「LaRe あり」と残るので止める (Path 側と同じ)
			raise
		except Exception as e:
			print(f"[LaRe-Task] Failed to initialize, falling back to env reward: {e}")
			self.use_lare_task = False
			self.lare_task_module = None

	def _load_lare_task_weights(self, model_name, freeze, label):
		"""Path 側と対称: src/lare/task/models/ 配下のファイル名として解釈.
		.pth は省略可. ファイル不在時は FileNotFoundError で停止する.
		"""
		models_dir = self._lare_task_default_models_dir()
		resolved = os.path.join(models_dir, model_name)
		if not resolved.endswith(".pth"):
			resolved += ".pth"

		if not os.path.exists(resolved):
			msg = (
				f"[LaRe-Task][{label}] Model not found: {resolved}\n"
				f"  期待される置き場: {models_dir}/\n"
				f"  指定: pretrained_lare_task_model_name = '{model_name}'\n"
				f"  → ファイル名のタイポ, または models/ への配置忘れがないか確認."
			)
			print("⚠️ " + msg)
			raise FileNotFoundError(msg)

		try:
			self.lare_task_module.load_model(resolved, freeze=freeze)
			emoji = "🧊" if freeze else "🔧"
			mode = "frozen (inference only)" if freeze else "trainable (finetuning)"
			print(f"{emoji} [LaRe-Task][{label}] Loaded {resolved} - {mode}")
		except Exception as e:
			# 壊れたファイル・形の違うデコーダなど。scratch に切り替えて続けると、
			# 事前学習ありのつもりで事前学習なしの run になるので止める (Path 側と同じ)
			raise ValueError(f"[LaRe-Task][{label}] Load failed: {resolved}: {e}") from e

	def _lare_compute_colliding_pairs(self, obs_prepare):
		"""Mirror MARL4DRP.get_collision_agents() — returns list of pairs [[i, j], ...]."""
		pairs = []
		for i in range(self.agent_num - 1):
			if self.use_dynamic_agents and not self.active[i]:
				continue
			for j in range(i + 1, self.agent_num):
				if self.use_dynamic_agents and not self.active[j]:
					continue
				pi = [obs_prepare[i][0], obs_prepare[i][1]]
				pj = [obs_prepare[j][0], obs_prepare[j][1]]
				import math
				if math.dist(pi, pj) < self.colli_distan_value:
					pairs.append([i, j])
		return pairs

	def _lare_capture_prev_onehot_pos(self):
		"""Snapshot the (n_agents, n_nodes) position-onehot before the action is processed."""
		prev = np.zeros((self.agent_num, self.n_nodes), dtype=np.float32)
		for i in range(self.agent_num):
			oh = np.asarray(self.obs_onehot[i]).flatten()
			if oh.size >= self.n_nodes:
				prev[i] = oh[:self.n_nodes]
		return prev

	def get_obs(self):
		return self.obs
	
	def get_task_state(self):
		return {
			"current_tasklist": copy.deepcopy(self.current_tasklist),
			"assigned_tasks": copy.deepcopy(self.assigned_tasks),
			"assigned_list": copy.deepcopy(self.assigned_list),
			"obs_onehot": copy.deepcopy(self.obs_onehot),
			"n_agents": self.n_agents,
			"task_num": self.task_num,
			"n_nodes": self.n_nodes,
			"step_account": self.step_account,
			"use_dynamic_agents": self.use_dynamic_agents,
			"active": list(self.active),
			"pending_off": list(self.pending_off),
			"goal_array": list(self.goal_array),
		}

	def get_state(self): # unused
		return self.s

	def _get_avail_agent_actions(self, agent_id, n_actions):
		if self.use_dynamic_agents and not self.active[agent_id]:
			node = int(self.current_start[agent_id])
			avail_actions_one_hot = np.zeros(n_actions)
			avail_actions_one_hot[node] = 1
			return avail_actions_one_hot, [node]
		avail_actions = self.ee_env.get_avail_action_fun(self.obs[agent_id], self.current_start[agent_id], self.current_goal[agent_id], self.goal_array[agent_id])
		avail_actions_one_hot = np.zeros(n_actions)
		if avail_actions[0] is None:
			avail_actions[0] = 0
		# numpy 2.x は float index を禁止するため, int に揃えてから fancy index する.
		avail_actions = [int(a) for a in avail_actions]
		avail_actions_one_hot[avail_actions] = 1
		return avail_actions_one_hot, avail_actions
	
	def get_avail_agent_actions(self, agent_id, n_actions):
		return self._get_avail_agent_actions(agent_id, n_actions)

	def set_train_step(self, t_env):
		"""epymarl など外部の学習ループから train step (t_env) を共有してもらい,
		LaRe-Path/Task の保存ファイル名 ({X.X}M トークン) に反映する.
		この setter が一度でも呼ばれた env では step() ごとの auto-increment を停止し,
		以降は外部から渡される値だけを使う (test step を除外できる).
		呼ばれなかった env (test.py 等) は従来通り step() で auto-increment.
		"""
		self._lare_total_step_account = int(t_env)
		self._lare_step_externally_set = True

	def seed(self, seed=None):
		"""Gym 0.21 互換シード設定. gym 0.26 で削除された API だが epymarl の
		gymma wrapper (src/epymarl/src/envs/__init__.py) が直接呼ぶため互換実装.
		drp_env は task 生成等に np.random グローバル状態を使うのでこれをシード."""
		if seed is not None:
			np.random.seed(int(seed))
		return [seed]

	def _sample_task_arrival(self):
		"""到着プロセスをエピソード毎に引き直す (randomize_task_arrival=True のときのみ).

		bernoulli : p ~ U(rand_p_min, rand_p_max) を毎エピソード引き直す.
		mmpp      : task_p_high / task_p_low / task_switch_prob を上書きしない.
		            env_args (train.py / yaml) で設定した値がそのまま使われる.
		"""
		if np.random.random() < self.mmpp_ratio:
			self.task_arrival = "mmpp"
		else:
			self.task_arrival = "bernoulli"
			self.task_density = float(np.random.uniform(self.rand_p_min, self.rand_p_max))

	def reset(self):
		# 評価時のペア比較用: エピソード index だけで乱数列を決める.
		# episode_account の +1 は下部で行われるので, ここでは前エピソードまでの回数.
		if self.episode_seed_base is not None:
			np.random.seed(int(self.episode_seed_base) + int(self.episode_account))

		# if goal and start are not assigned, randomly generate every episode
		self.start_ori_array = copy.deepcopy(self.ee_env.input_start_ori_array)
		self.goal_array = copy.deepcopy(self.ee_env.input_goal_array)
		#print("self.start_ori_array", self.start_ori_array)
		if self.start_ori_array == []:
			self.ee_env.random_start()
			self.start_ori_array = self.ee_env.start_ori_array
		if self.goal_array == []:
			self.ee_env.random_goal()
			self.goal_array = self.ee_env.goal_array
		#print("self.start_ori_array after", self.start_ori_array)

		#initialize task list
		if self.is_tasklist:
			self.goal_array = copy.deepcopy(self.start_ori_array)
			self.current_tasklist=[]
			self.assigned_list=[]
			#self.assigned_tasks[i] is a task assigned to agent i
			self.assigned_tasks=[[] for _ in range(self.agent_num)]
			self._reassign_event = False
			# LaRe-Task: per-task creation step (parallel to current_tasklist).
			self._lare_task_creation_steps = []
			if self._auto_tasks:
				if self.randomize_task_arrival:
					self._sample_task_arrival()
				self.alltasks = self.ee_env.create_tasklist(
					self.time_limit, self.agent_num, self.task_density,
					mode=self.task_arrival, p_high=self.task_p_high,
					p_low=self.task_p_low, switch_prob=self.task_switch_prob,
					exclude_nodes=self.station_nodes if self.exclude_station_from_tasks else None)

		#initialize obs
		self.active = [True] * self.agent_num
		self.pending_off = [False] * self.agent_num
		# 台数制御の発火回数. n_active_mean は「初期抽選 + 参入 - off」が混ざった値なので,
		# off / 参入が実際に起きているかを単独では判別できない. 分離用のカウンタ.
		self.off_command_count = 0   # -2 指示が受理された回数
		self.off_done_count = 0      # station に到着して非アクティブ化した回数
		self.spawn_count = 0         # 非アクティブ機が参入した回数
		if self.use_dynamic_agents:
			assert self.is_tasklist, "tasklist must be True when use_dynamic_agents is True"
			assert self.station_nodes, f"There is not station node in {self.map_name} when use_dynamic_agents is True"
			if self.randomize_initial_active:
				# ランダムに初期稼働台数を決める (station_nodes にいる agent は非稼働扱い)
				# ただし station_nodes にいる agent は非稼働扱いなので, station_nodes の数だけ
				# 稼働台数が減ることに注意.
				lo = max(1, min(self.agent_num, int(self.min_active_agents)))
				hi = self.agent_num if self.max_active_agents is None else max(lo, min(self.agent_num, int(self.max_active_agents)))
				n_active = int(np.random.randint(lo, hi + 1))
				inactive_idx = np.random.choice(
					self.agent_num, self.agent_num - n_active, replace=False)
			else:
				n_active = self.agent_num if self.initial_active_num is None \
					else max(0, min(self.agent_num, int(self.initial_active_num)))
				inactive_idx = range(n_active, self.agent_num)
			for i in inactive_idx:
				i = int(i)
				self.active[i] = False
				st = self.station_nodes[i % len(self.station_nodes)]
				self.start_ori_array[i] = st
				self.goal_array[i] = st
				
		self.obs = tuple(np.array([self.pos[self.start_ori_array[i]][0], self.pos[self.start_ori_array[i]][1], self.start_ori_array[i], self.goal_array[i]]) for i in range(self.agent_num))
		self.obs_current_chache = copy.deepcopy(self.obs)# used for calculating reward
		#initialize obs_one-hot
		self.obs_onehot = np.zeros((self.agent_num, self.n_nodes*2))
		for i in range(self.agent_num):
			self.obs_onehot[i][int(self.start_ori_array[i])] = 1 #current position
			self.obs_onehot[i][int(self.goal_array[i])+self.n_nodes] = 1 #current goal


		self.current_start = self.start_ori_array # [0,1]
		self.current_goal  = [None for _ in range(self.agent_num)]
		self.terminated    = [False for _ in range(self.agent_num)]

		self.distance_from_start = np.zeros(self.agent_num) # info
		self.wait_count = np.zeros(self.agent_num) # info

		self.reach_account = 0
		self.step_account = 0
		self.episode_account += 1

		# for tasklist
		self.task_completion = 0
		self._lare_prev_completion = 0
		# 正規化したtask_completionを計算するため
		self.active_agent_steps = 0
		# 稼働状況を可視化
		self.busy_agent_steps = 0
		self.deadhead_agent_steps = 0
		# タスク到着，タスク停滞の監視
		self.task_arrival_count = 0
		self.task_dropped_count = 0
		self.pending_len_sum = 0
		self.pending_len_max = 0
		self.saturated_steps = 0		# キューが上限だったステップ数
		self.unassigned_len_sum = 0
		# タスクの待ち時間 (発生 -> ピック / 発生 -> 配達完了)
		self.pickup_wait_sum = 0		# Σ (ピック時刻 - 発生時刻)
		self.pickup_count = 0
		self.service_time_sum = 0		# Σ (配達完了時刻 - 発生時刻)
		self.service_count = 0
		# ピック時に発生時刻を退避する (current_tasklist から pop されて失われるため)
		self._agent_task_creation = [None] * self.agent_num
		#print('Environment reset obs: \n', self.obs)
		# LaRe-Path の観測 (版 2 以降) 用の記録. 学習・報酬には使わない
		self._lare_events = [[0, 0] for _ in range(self.agent_num)]	# [ピックアップした, 配達した]
		self._lare_task_key = [None] * self.agent_num			# 今のタスク (割当が変わったかの判定)
		self._lare_assign_step = [0] * self.agent_num			# 今のタスクを割り当てたステップ
		self._lare_task_created = [0] * self.agent_num			# 今のタスクが発生したステップ
		# 版 3 の観測用
		self._lare_next = [None] * self.agent_num			# このステップで向かったノード (止まったら None)
		self._lare_ideal_len = [0.0] * self.agent_num		# 割当時の位置 → ピックアップ → 配達先 の最短の道のり
		self._lare_dropped_step = 0					# このステップで捨てたタスクの数

		obs = self.obs_manager.calc_obs()

		return obs

	def _nearest_station(self, i):
		"""Return the nearest station node to agent i's current position."""
		if len(self.station_nodes) == 1:
			return self.station_nodes[0]
		best, shortest = self.station_nodes[0], float("inf")
		for st in self.station_nodes:
			d = self.get_path_length(self.current_start[i], st)
			if d is not None and d < shortest:
				best, shortest = st, d
		return best


	def _default_task_assign_tp(self):
		"""Built-in nearest-pending-task assigner used when the caller does not
		supply a task action (e.g., epymarl's gymma wrapper passes only a path
		action list). Mirrors src/task_assign/task_policy/tp.py inline so the
		env has no runtime dependency on the task_assign package.

		Returns: list of length agent_num. Each element is -1 (no assignment)
		or an index j into self.current_tasklist (assign task j to agent i).
		"""
		assigned_local = list(self.assigned_list)
		task_assign = [-1] * self.agent_num
		for i in range(self.agent_num):
			if self.use_dynamic_agents and (not self.active[i] or self.pending_off[i]):
				continue
			if self.assigned_tasks[i] == [] and self.current_tasklist:
				shortest = float("inf")
				best = -1
				for j in range(len(self.current_tasklist)):
					if assigned_local[j] != -1:
						continue
					path_len = self.get_path_length(self.goal_array[i], self.current_tasklist[j][0])
					if path_len < shortest:
						shortest = path_len
						best = j
				if best != -1:
					assigned_local[best] = i
					task_assign[i] = best
		return task_assign

	def _default_task_assign_hungarian(self):
		"""Assigner used instead of TP when default_task_assigner="hungarian".
		Calls src/task_assign/task_policy/hungarian.py, the same assigner as test.py's "hungarian",
		so training and evaluation use identical assignments (no copy of the code here)."""
		repo_root = self._lare_repo_root()
		if repo_root not in sys.path:
			sys.path.append(repo_root)
		from src.task_assign.task_policy.hungarian import Hungarian
		return Hungarian().assign_task(self)

	def _accumulate_utilization(self):
		"""稼働状態を 1 ステップ分カウントする.

		idle     : assigned_tasks[i] == []                     (タスク無し)
		deadhead : タスク有り かつ ピック地点へ向かっている    (空車回送 = 割当が生んだ無駄)
		loaded   : タスク有り かつ ドロップ地点へ向かっている  (積載中 = 不可避な仕事)
		busy = deadhead + loaded.

		active フラグ未実装の間は全機アクティブ扱い. Phase A で active を
		導入したら本メソッドを書き換えずに正しい値へ切り替わる.
		"""
		active = getattr(self, "active", [True] * self.agent_num)
		for i in range(self.agent_num):
			if not active[i]:
				continue
			task = self.assigned_tasks[i]
			if not task:
				continue
			self.busy_agent_steps += 1
			if self.goal_array[i] == task[0]:	# goal == pickup node => deadhead
				self.deadhead_agent_steps += 1

	def step(self, joint_action):

		#print("tasks",self.current_tasklist)

		if isinstance(joint_action, dict):
			task_assign = joint_action.get("task", None)
			joint_action = joint_action.get("pass", joint_action)
		else:
			task_assign = None

		# Fallback: callers that pass only path actions (e.g., epymarl's gymma
		# wrapper, which sends list[int]) don't supply task decisions. When the
		# task system is active, use the built-in TP assigner so MARL training
		# can run with task_flag=True without an external task policy.
		if self.is_tasklist and task_assign is None:
			self.reset_prepick_assignments()
			if self.default_task_assigner == "tp":
				task_assign = self._default_task_assign_tp()
			elif self.default_task_assigner == "hungarian":
				task_assign = self._default_task_assign_hungarian()

		# LaRe-Path の観測用: このステップのピックアップ・配達の印を消す
		self._lare_events = [[0, 0] for _ in range(self.agent_num)]
		self._lare_next = [None] * self.agent_num
		self._lare_dropped_step = 0
		# LaRe-Path: snapshot per-agent onehot positions BEFORE movement.
		if self.use_lare_path and self.lare_path_module is not None:
			self._lare_prev_onehot_pos = self._lare_capture_prev_onehot_pos()
		# Advance the cumulative step counter (shared by Path & Task naming).
		# 外部 (epymarl の set_train_step) から管理されている場合は auto-increment しない.
		if (self.use_lare_path and self.lare_path_module is not None) or \
		   (self.use_lare_task and self.lare_task_module is not None):
			if not self._lare_step_externally_set:
				self._lare_total_step_account += 1

		#transite env based on joint_action
		self.step_account += 1
		self.active_agent_steps += int(sum(getattr(self, "active", [True] * self.agent_num)))
		self._accumulate_utilization()
		self.obs_current_chache = copy.deepcopy(self.obs)

		self.obs_prepare = []
		self.obs_onehot_prepare = copy.deepcopy(self.obs_onehot)
		self.current_start_prepare = copy.deepcopy(self.current_start)
		self.current_goal_prepare = copy.deepcopy(self.current_goal)
		# 1) first judge action_i whether available, to output !!!obs_prepare & obs_onehot_prepare!!!
		for i in range(self.agent_num):
			action_i = joint_action[i]
			is_unavailable_stop = self.is_tasklist and (self.assigned_tasks[i] == [])
			# 1) first judge action_i whether available, to output obs_prepare: 
			# if unavailable ⇢ obs_prepare.append( self.obs_old[i])
			#print("Avaible actions",self.get_avail_agent_actions(i, self.n_actions)[1])
			if action_i not in self._get_avail_agent_actions(i, self.n_actions)[1]:
				#print("This is not Avaible",i,action_i,self.get_avail_agent_actions(i, self.n_actions)[1])
				self.obs_prepare.append(self.obs_current_chache[i])
				#self.obs_onehot_prepare[i]= self.obs_onehot[i]
				if not is_unavailable_stop:
					self.wait_count[i] += 1

			# if action_i is current start node -> stop
			elif self.pos[int(action_i)][0]==self.obs[i][0] and self.pos[int(action_i)][1]==self.obs[i][1]:
				self.obs_prepare.append(self.obs_current_chache[i])
				if not is_unavailable_stop:
					self.wait_count[i] += 1
				# pbs_mode=True のとき: PBS が他 agent の待機予定を path 計画に反映できる
				#   ように current_goal を非 None (= action_i, = 待機ノード) に保つ.
				# pbs_mode=False のとき: SafeEnv (wrapper/safe_marl.py) の
				#   `if self.current_goal[i] == None:` ガードが待機 agent でも機能し、
				#   同一目的地衝突・head-on swap を事前回避できる.
				# デフォルトは False (安全制御優先). test.py 側で path_planner=='pbs' を
				#   検出して自動で True にする運用. 詳細は CLAUDE.md「SafeEnv と PBS の
				#   トレードオフ」を参照.
				if self.pbs_mode:
					self.current_goal_prepare[i] = action_i
			# if available ⇢ obs_prepare update by obs_i_
			else:
				#self.joint_action_old[i] = joint_action[i]
				self.current_goal_prepare[i] = joint_action[i] #update 行き先ノード when avable action is taken
				self._lare_next[i] = int(joint_action[i])	# LaRe-Path の観測用 (版 3)
				obs_i = self.obs[i]
				self.wait_count[i] = 0
		
				#calculate current distance
				current_goal = list(self.pos[int(action_i)])
				current_x1,current_y1 = obs_i[0], obs_i[1]
				x = current_goal[0] - current_x1
				y = current_goal[1] - current_y1
				dist_to_cgoal = np.sqrt(np.square(x) + np.square(y))# the distance to current goal

				if dist_to_cgoal>self.speed:# move on edge
					current_x1 = round(current_x1+(self.speed*x/dist_to_cgoal), 2)
					current_y1 = round(current_y1+(self.speed*y/dist_to_cgoal), 2)
					obs_i_ = [round(current_x1,2), round(current_y1,2), obs_i[2], obs_i[3]]
					
					# for one-hot state
					x = list(self.pos[self.current_start[i]])[0] - current_x1
					y = list(self.pos[self.current_start[i]])[1] - current_y1
					dist_to_cstart = np.sqrt(np.square(x) + np.square(y))# the distance to current goal
					dist_to_cstart_rate = round(dist_to_cstart/(dist_to_cstart+dist_to_cgoal), 2)
					
					#print("self.obs_onehot_prepare before",self.obs_onehot_prepare )
					self.obs_onehot_prepare[i] = np.zeros((1, len(list(self.G.nodes()))*2))
					self.obs_onehot_prepare[i][int(action_i)] = dist_to_cstart_rate
					self.obs_onehot_prepare[i][int(self.current_start[i])] = 1-dist_to_cstart_rate
					self.obs_onehot_prepare[i][int(self.goal_array[i])+len(list(self.G.nodes()))] = 1 #current goal
					#print("self.obs_onehot_prepare after",self.obs_onehot_prepare )
					self.distance_from_start[i] += self.speed
				# arrive at node
				else:
					obs_i_ = [round(self.pos[int(action_i)][0],2), round(self.pos[int(action_i)][1],2), obs_i[2], obs_i[3]]
					
					# for one-hot state
					self.obs_onehot_prepare[i] = np.zeros((1, len(list(self.G.nodes()))*2))
					self.obs_onehot_prepare[i][int(action_i)] = 1
					self.obs_onehot_prepare[i][int(self.goal_array[i])+len(list(self.G.nodes()))] = 1 #current goal
					
					# update current_start only when arrive at node
					self.current_start_prepare[i] = int(action_i) #update 出発ノード when　行き先ノード　has been arrived
					self.current_goal_prepare[i] = None #update 行き先ノード when it has been arrived

					self.distance_from_start[i] += dist_to_cgoal

				self.obs_prepare.append(obs_i_)
		
		# 2) !!!obs_prepare & obs_onehot_prepare!!! を持って、
		# second judge whether to !!! obs & obs_onehot !!! according to collision happen
		collision_flag = self.ee_env.collision_detect(self.obs_prepare, self.colli_distan_value, 
												active=self.active if self.use_dynamic_agents else None)
		# LaRe-Path: also compute the explicit list of colliding pairs for the encoder.
		if self.use_lare_path and self.lare_path_module is not None:
			self._lare_current_colliding_pairs = self._lare_compute_colliding_pairs(self.obs_prepare)
		info = {
			"goal": False,
			"collision": False,
			"timeup": False, # for epymarl
			"distance_from_start": None,
			"step": self.step_account,
			"wait": self.wait_count,
			"goal_account": self.reach_account,
			"1agent_goal_account": self.reach_account/self.agent_num,
			"task_completion": self.task_completion,
			"n_active_mean": self.active_agent_steps / max(1, self.step_account), # エージェント数の推移
			# n_active_mean は初期抽選・参入・off が混ざるので, 発火回数を別に出す
			"off_command": self.off_command_count, # off 指示が受理された回数
			"off_done": self.off_done_count,       # station 到着で非アクティブ化した回数
			"spawn": self.spawn_count,             # 非アクティブ機が参入した回数
			"task_completion_per_agent": self.task_completion / max(1e-8, self.active_agent_steps / max(1, self.step_account)), # 正規化したタスク完了率
			"busy_ratio": self.busy_agent_steps / max(1, self.active_agent_steps), # 稼働率
			"deadhead_ratio": self.deadhead_agent_steps / max(1, self.busy_agent_steps), # 空車回送率
			"deadhead_steps_per_task": self.deadhead_agent_steps / max(1, self.task_completion), # タスクあたりの空車回送ステップ数
			"agent_steps_per_task": self.busy_agent_steps / max(1, self.task_completion), # タスクあたりの稼働ステップ数
		}
		# happen
		if collision_flag==1:#collision
			#collision_reward=-1
			collision_reward = self.r_coll*self.speed
			if self.collision == "bounceback":
				self.terminated = [False for _ in range(self.agent_num)]
			else: # default -> self.collision == "terminated"
				self.terminated = [True for _ in range(self.agent_num)]
			info["collision"] = True
			#obs = self.obs_manager.calc_obs()
			ri_array = [collision_reward for _ in range(self.agent_num)]

			self.obs = tuple([np.array(i) for i in self.obs_prepare])
			self.obs_onehot = copy.deepcopy(self.obs_onehot_prepare)
			self.current_start = copy.deepcopy(self.current_start_prepare) 
			self.current_goal = copy.deepcopy(self.current_goal_prepare)

			
			# return obs, [collision_reward for _ in range(self.agent_num)], self.terminated, info 
			
		# not happen
		else: #non collision
			self.obs = tuple([np.array(i) for i in self.obs_prepare])
			self.obs_onehot = copy.deepcopy(self.obs_onehot_prepare)
			self.current_start = copy.deepcopy(self.current_start_prepare) 
			self.current_goal = copy.deepcopy(self.current_goal_prepare)

			team_reward = 0
			ri_array = []
			for i in range(self.agent_num):
				ri = self.reward(i)
				team_reward += ri
				ri_array.append(ri)
			
			if self.terminated == [True for _ in range(self.agent_num)]: # all reach goal
				#print("!!!all reach goal!!!")
				# info
				info["goal"] = True
			else:
				pass

			#obs = self.obs_manager.calc_obs()

		if self.is_tasklist:
			# add tasks(now, add only one task by step)
			for i in range(len(self.alltasks[self.step_account-1])):
				if len(self.current_tasklist) < self.task_num:
					new_task = self.alltasks[self.step_account-1][i]
					self.current_tasklist.append(new_task)
					self.assigned_list.append(-1) # -1 means unassigned
					# LaRe-Task: track creation step parallel to current_tasklist.
					self._lare_task_creation_steps.append(self.step_account)
					self.task_arrival_count += 1
				else:
					self.task_dropped_count += 1
					self._lare_dropped_step += 1

			# remove the task from the list if it has been completed
			for i in range(self.agent_num):
				pos_agenti = [self.obs[i][0],self.obs[i][1]]
				if self.assigned_tasks[i] != []:
					if [float(v) for v in pos_agenti] == [float(v) for v in self.pos[self.goal_array[i]]]:
						if self.goal_array[i] == self.assigned_tasks[i][1]:
							self.assigned_tasks[i] = [] # remove the task from assigned_tasks
							self.task_completion += 1
							self._lare_events[i][1] = 1
							self._lare_task_key[i] = None
							self._reassign_event = True
							# 配送時間 (発生 -> 配達完了). ピック時に退避した発生時刻を使う.
							_c = self._agent_task_creation[i]
							if _c is not None:
								self.service_time_sum += max(0, self.step_account - _c)
								self.service_count += 1
								self._agent_task_creation[i] = None
						elif self.goal_array[i] == self.assigned_tasks[i][0]:
							self._reassign_event = True

			if self.use_dynamic_agents:
				for i in range(self.agent_num):
					if task_assign[i] == -2:
						if self.active[i] and self.assigned_tasks[i] == [] and not self.pending_off[i]:
							self.goal_array[i] = self._nearest_station(i)
							self.pending_off[i] = True
							self.off_command_count += 1
						task_assign[i] = -1

			# assign tasks to agents — capture pre-assignment state for LaRe-Task.
			lare_task_decisions = []
			spawned_this_step = 0
			for i in range(self.agent_num):
				if (self.assigned_tasks[i] == [] or i in self.assigned_list) and task_assign[i] != -1:
					if self.use_dynamic_agents and not self.active[i]:
						if spawned_this_step >= 1:
							continue
						st_i = int(self.current_start[i])
						if any(self.active[k] and (int(self.current_start[k]) == st_i
			 					or (self.current_goal[k] is not None and int(self.current_goal[k]) == st_i))
			 						for k in range(self.agent_num) if k != i):
							continue
						self.active[i] = True
						self.spawn_count += 1
						spawned_this_step += 1
					if self.use_dynamic_agents and self.pending_off[i]:
						self.pending_off[i] = False
					r = task_assign[i]
					task_r = self.current_tasklist[r]
					was_idle = (self.assigned_tasks[i] == [])
					prev_goal = None if was_idle else self.goal_array[i]
					creation_step = (
						self._lare_task_creation_steps[r]
						if 0 <= r < len(self._lare_task_creation_steps)
						else self.step_account
					)
					wait_steps = max(0, self.step_account - creation_step)

					self.assigned_tasks[i] = self.current_tasklist[r]
					self.goal_array[i] = self.assigned_tasks[i][0] # update goal to pick node
					self.assigned_list[task_assign[i]] = i # update assigned_list
					# LaRe-Path の観測用: 別のタスクになったときだけ割当時刻を更新する
					# (再割当ありでは毎ステップ同じタスクが割り当て直されるため)
					if self._lare_task_key[i] != tuple(task_r):
						self._lare_task_key[i] = tuple(task_r)
						self._lare_assign_step[i] = self.step_account
						self._lare_task_created[i] = creation_step
						self._lare_ideal_len[i] = self._lare_ideal_task_length(i, task_r)

					lare_task_decisions.append({
						"agent_id": int(i),
						"pickup": int(task_r[0]),
						"dropoff": int(task_r[1]),
						"agent_prev_goal": prev_goal,
						"agent_was_idle": bool(was_idle),
						"wait_steps": int(wait_steps),
					})

			# LaRe-Task: feed the new assignments through the encoder/decoder.
			if (
				self.use_lare_task
				and self.lare_task_module is not None
				and len(lare_task_decisions) > 0
			):
				try:
					loads_after = [
						1 if len(self.assigned_tasks[k]) > 0 else 0
						for k in range(self.agent_num)
					]
					unassigned_after = sum(1 for v in self.assigned_list if v == -1)
					n_step = len(lare_task_decisions)
					full_decisions = [
						{**d,
						 "agent_loads_after": loads_after,
						 "unassigned_after": unassigned_after,
						 "n_assignments_step": n_step}
						for d in lare_task_decisions
					]
					self.lare_task_module.record_step_assignments(self, full_decisions)
				except Exception as e:
					print(f"[LaRe-Task] step hook error (no proxy this step): {e}")

			# update agent's start and goal
			for i in range(self.agent_num):
				pos_agenti = [self.obs[i][0],self.obs[i][1]]
				if len(self.assigned_tasks[i])>0:
					if [float(v) for v in pos_agenti] == [float(v) for v in self.pos[self.goal_array[i]]]:
						#when agent i reach the pick node
						if self.goal_array[i]==self.assigned_tasks[i][0]:
							self.start_ori_array[i] = self.goal_array[i]
							self.goal_array[i] = self.assigned_tasks[i][1]
							self._lare_events[i][0] = 1
							try:
								idx = self.assigned_list.index(i)
								self.current_tasklist.pop(idx)
								self.assigned_list.pop(idx)
								if 0 <= idx < len(self._lare_task_creation_steps):
									# 待ち時間 (発生 -> ピック). 台数不足だと伸びる.
									_creation = self._lare_task_creation_steps[idx]
									self.pickup_wait_sum += max(0, self.step_account - _creation)
									self.pickup_count += 1
									# 配達完了までの計測用に発生時刻をエージェント側へ退避
									self._agent_task_creation[i] = _creation
									self._lare_task_creation_steps.pop(idx)
							except ValueError:
								print("ValueError: agent ", i, " 's assigned task is not in the current_tasklist")
						#when agent i reach the drop node
						elif self.goal_array[i]==self.assigned_tasks[i][1]:
							self.start_ori_array[i] = self.goal_array[i]
							#self.goal_array[i] = self.assigned_tasks[i][0]
						else:
							print(self.goal_array[i], self.assigned_tasks[i])
							raise ValueError("Error in task execution")
						
				self.obs_prepare[i] = [self.obs[i][0], self.obs[i][1], self.start_ori_array[i], self.goal_array[i]]
				if self.pbs_mode:
					self.obs_onehot[i] = np.zeros((1, len(list(self.G.nodes()))*2))
					self.obs_onehot[i][int(self.current_start[i])] = 1
					self.obs_onehot[i][int(self.goal_array[i])+len(list(self.G.nodes()))] = 1
				else:
					self.obs_onehot[i][len(list(self.G.nodes())):len(list(self.G.nodes()))*2] = 0 # reset goal one-hot
					self.obs_onehot[i][int(self.goal_array[i])+len(list(self.G.nodes()))] = 1

			self.obs = tuple([np.array(i) for i in self.obs_prepare])

			if self.use_dynamic_agents:
				for i in range(self.agent_num):
					if self.pending_off[i] and self.active[i]:
						pos_agenti = [self.obs[i][0], self.obs[i][1]]

						if [float(v) for v in pos_agenti] == [float(v) for v in self.pos[self.goal_array[i]]]:
							self.active[i] = False
							self.off_done_count += 1
							self.pending_off[i] = False
							self.start_ori_array[i] = self.goal_array[i] # reward = 0

		obs = self.obs_manager.calc_obs()

		# Check whether time is over
		if self.step_account >= self.time_limit:
			#print("!!!time up!!!")
			info["timeup"]= True
			self.terminated = [True for _ in range(self.agent_num)]

		info["distance_from_start"] = self.distance_from_start

		if self.is_tasklist:
			pending = len(self.current_tasklist)
			unassigned = sum(1 for v in self.assigned_list if v == -1)
			self.pending_len_sum += pending
			self.pending_len_max = max(self.pending_len_max, pending)
			if pending >= self.task_num:
				self.saturated_steps += 1
			self.unassigned_len_sum += unassigned
			steps = max(1, self.step_account)

			info["task_arrival"] = self.task_arrival_count
			info["task_dropped"] = self.task_dropped_count
			info["pending_len_avg"] = self.pending_len_sum / steps
			info["pending_len_max"] = self.pending_len_max
			info["unassigned_len_avg"] = self.unassigned_len_sum / steps
			info["unassigned_len_final"] = unassigned
			info["saturated"] = 1.0 if self.pending_len_max >= self.task_num else 0.0
			info["saturated_ratio"] = self.saturated_steps / max(1, self.step_account)
			info["pickup_wait_mean"] = self.pickup_wait_sum / max(1, self.pickup_count)
			info["service_time_mean"] = self.service_time_sum / max(1, self.service_count)
			info["arrival_is_mmpp"] = 1.0 if self.task_arrival == "mmpp" else 0.0
			if self.task_arrival == "mmpp":
				info["arrival_density"] = float((self.task_p_high + self.task_p_low) / 2.0)
			elif self.task_arrival == "bernoulli":
				info["arrival_density"] = float(self.task_density)
			else:	# "fixed" は毎ステップ 1 件
				info["arrival_density"] = 1.0

		# LaRe-Path: compute factors, record the step, and (if trained + enabled) swap rewards.
		if self.use_lare_path and self.lare_path_module is not None:
			try:
				factors = self.lare_path_module.compute_factors(
					self._lare_prev_onehot_pos,
					self._lare_current_colliding_pairs,
				)
				env_reward_sum = float(sum(ri_array))
				if self.lare_path_target == "completion":
					target = float(self.task_completion - self._lare_prev_completion)
					self._lare_prev_completion = self.task_completion
				else:
					target = env_reward_sum

				self.lare_path_module.record_step(factors, target)

				if self.use_lare_path_training and self.lare_path_module.is_trained:
					proxy = self.lare_path_module.proxy_rewards(factors)
					if proxy is not None:
						ri_array = [float(x) for x in proxy]
			except Exception as e:
				print(f"[LaRe-Path] step hook error (falling back to env reward): {e}")

		# LaRe-Task: surface the (possibly trained) proxy reward for this step's assignments
		# so the PPO trainer can pick it up via info[...] without taking a hard dep on the env.
		if self.use_lare_task and self.lare_task_module is not None:
			info["lare_task_proxy_reward"] = self.lare_task_module.consume_step_proxy_reward()
			info["lare_task_is_trained"] = bool(self.lare_task_module.is_trained)

		if all(self.terminated) is True:
			self.update_log(info)
			# LaRe-Path: close out the episode and (when ready) trigger a decoder update.
			if self.use_lare_path and self.lare_path_module is not None:
				try:
					self.lare_path_module.end_episode()
				except Exception as e:
					print(f"[LaRe-Path] end_episode error: {e}")
			# LaRe-Task: episode-level training target is the task completion count.
			if self.use_lare_task and self.lare_task_module is not None:
				try:
					self.lare_task_module.end_episode(self.task_completion)
				except Exception as e:
					print(f"[LaRe-Task] end_episode error: {e}")

		return obs, ri_array, self.terminated, info
	
	def update_log(self, info):
		log_episode = {}

		if info["goal"] is True:
			log_episode["result"] = "goal"
		elif info["collision"] is True:
			log_episode["result"] = "collision"
		elif info["timeup"] is True:
			log_episode["result"] = "timeup"
		else:
			log_episode["result"] = "exception"

		log_episode["termination_time"] = info["step"]
		log_episode["distance_from_start"] = info["distance_from_start"]

		self.log[self.episode_account] = log_episode

	def get_log(self, epi):
		return self.log[epi]

	def reward(self, i):
		pre_pos_agenti = [self.obs_current_chache[i][0],self.obs_current_chache[i][1]]
		pos_agenti = [self.obs[i][0],self.obs[i][1]]

		if self.is_tasklist: #ここから
			if self.start_ori_array[i] == self.goal_array[i]:
				r_i = 0
			else:
				if [float(v) for v in pos_agenti] == [float(v) for v in self.pos[self.goal_array[i]]]: # at goal				
					if len(self.assigned_tasks[i])>0 : #first time to reach goal 
						r_i = self.r_goal
						self.reach_account += 1
					else: # stop at goal
						r_i = 0
						# self.distance_from_start[i] -= self.speed
			
				else: #at a general node 
					if pre_pos_agenti==pos_agenti: # stop at a general node 
						r_i = self.r_wait*self.speed
					else: # just move 
						r_i = self.r_move*self.speed

		else:
			if [float(v) for v in pos_agenti] == [float(v) for v in self.pos[self.goal_array[i]]]: # at goal				
				if pre_pos_agenti!=pos_agenti : #first time to reach goal 
					r_i = self.r_goal
					self.reach_account += 1
					self.terminated[i] = True
				else: # stop at goal
					r_i = 0   
					# self.distance_from_start[i] -= self.speed
			
			else: #at a general node 
				if pre_pos_agenti==pos_agenti: # stop at a general node 
					r_i = self.r_wait*self.speed
				else: # just move 
					r_i = self.r_move*self.speed
		return r_i

	def render(self, mode='human'):
		self.ee_env.plot_map_dynamic(
			self.visu_delay,self.obs_current_chache,
			self.obs,self.goal_array,
			self.agent_num,
			self.current_goal,
			self.reach_account,
			self.step_account,
			self.episode_account,
			self.current_tasklist,
			self.assigned_tasks,
		) # a must be a angle !!!list!!!

		if self.is_tasklist:
			self.taskgui.show_tasklist(
				self.agent_num, 
				self.assigned_tasks, 
				self.current_tasklist,
				self.assigned_list
				)
		

	def close(self):
		print('Environment CLOSE')
		return None
    
	def get_pos_list(self):
		pos_list = []
		all_onehot_obs = np.array(self.obs_onehot)
		onehot_obs = all_onehot_obs[:, :self.n_nodes]

		# get all agent state and position
		for i, obs_i in enumerate(onehot_obs):
			edge_or_node = tuple([i for i, o in enumerate(obs_i) if o!=0])
			if len(edge_or_node)==1:
				node = edge_or_node[0]
				pos = {"type": "n", "pos": node}
				obs_i = np.array(obs_i)*self.agent_num
			else:
				edge = edge_or_node
				pos = {"type": "e", "pos": edge, "current_goal": self.current_goal[i], "current_start": self.current_start[i], "obs": obs_i}
			pos_list.append(pos)

		return pos_list

	def get_path_length(self, start, goal):
		if start == goal:
			return 0
		else:
			return self.ee_env.get_path_length(start, goal)
		
	def _lare_ideal_task_length(self, i, task):
		"""今の位置 → ピックアップ → 配達先 の最短の道のり (LaRe-Path の観測 版 3 用).

		辺の途中にいるときは、向かっているノード (current_goal) を経由する。
		"""
		pick, drop = int(task[0]), int(task[1])
		if self.current_goal[i] is None:
			to_pick = self.get_path_length(int(self.current_start[i]), pick)
		else:
			g = int(self.current_goal[i])
			here = np.array(self.obs[i][:2], dtype=float)
			to_pick = float(np.linalg.norm(np.array(self.pos[g], dtype=float) - here)) + self.get_path_length(g, pick)
		return float(to_pick + self.get_path_length(pick, drop))

	def get_near_nodes(self, node_num):
		return self.ee_env.get_near_nodes(node_num)

	def set_1agent_info(self, pos, current_start, current_goal, goal_array):
		self.obs = tuple(np.array([pos[0], pos[1], self.obs[0][2], self.obs[0][3]]) for _ in range(1))
		self.current_start[0] = current_start
		self.current_goal[0] = current_goal
		self.goal_array[0] = goal_array
		self.step_account = 0

		return