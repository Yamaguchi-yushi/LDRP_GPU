import datetime
import os
import pprint
import time
import threading
import torch as th
from types import SimpleNamespace as SN
from utils.logging import Logger
from utils.timehelper import time_left, time_str
from os.path import dirname, abspath

from learners import REGISTRY as le_REGISTRY
from runners import REGISTRY as r_REGISTRY
from controllers import REGISTRY as mac_REGISTRY
from components.episode_buffer import ReplayBuffer
from components.transforms import OneHot


def run(_run, _config, _log):

    # check args sanity
    _config = args_sanity_check(_config, _log)

    args = SN(**_config)
    args.device = "cuda" if args.use_cuda else "cpu"

    # setup loggers
    logger = Logger(_log)

    _log.info("Experiment Parameters:")
    experiment_params = pprint.pformat(_config, indent=4, width=1)
    _log.info("\n\n" + experiment_params + "\n")

    # configure tensorboard logger
    # unique_token = "{}__{}".format(args.name, datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))

    try:
        map_name = _config["env_args"]["map_name"]
    except:
        map_name = _config["env_args"]["key"]
    unique_token = f"{_config['name']}_seed{_config['seed']}_{map_name}_{datetime.datetime.now()}"

    args.unique_token = unique_token
    if args.use_tensorboard:
        tb_logs_direc = os.path.join(
            dirname(dirname(abspath(__file__))), "results", "tb_logs"
        )
        tb_exp_direc = os.path.join(tb_logs_direc, "{}").format(unique_token)
        logger.setup_tb(tb_exp_direc)

    # sacred is on by default
    logger.setup_sacred(_run)

    # Run and train
    run_sequential(args=args, logger=logger)

    # Clean up after finishing
    print("Exiting Main")

    print("Stopping all threads")
    for t in threading.enumerate():
        if t.name != "MainThread":
            print("Thread {} is alive! Is daemon: {}".format(t.name, t.daemon))
            t.join(timeout=1)
            print("Thread joined")

    print("Exiting script")

    # Making sure framework really exits
    # os._exit(os.EX_OK)


def evaluate_sequential(args, runner):

    for _ in range(args.test_nepisode):
        runner.run(test_mode=True)

    if args.save_replay:
        runner.save_replay()

    runner.close_env()


def run_sequential(args, logger):
    _TASK_ASSIGNERS = { # （割当器を学習するか， 学習する割当器，REDAの方式，手本を外すか）
        "tp":        (False, "",     None,   False),   # 学習しない。drp_env の TP が割り当てる
        "hungarian": (False, "",     None,   False),   # 学習しない。drp_env がハンガリアン法で割り当てる
        "ppo":       (True,  "ppo",  None,   False),   # PPO を経路と一緒に学習する
        "reda":      (True,  "reda", "reda", False),   # REDA。手本は train.py の reda_jumpstart
        "reda_nojs": (True,  "reda", "reda", True),    # REDA の手本なし
        "iql":       (True,  "reda", "iql",  False),    # 独立 Q 学習 手本はREDAと同じ
    }

    _name = str(args.task_assigner).lower()

    if _name not in _TASK_ASSIGNERS:
        raise ValueError(f"task_assigner must be one of {sorted(_TASK_ASSIGNERS)} (got {args.task_assigner!r})")

    args.train_task_assigner, args.task_assigner_algo, _mode, _no_js = _TASK_ASSIGNERS[_name]
    args.env_args["default_task_assigner"] = "hungarian" if _name == "hungarian" else "tp"

    if _mode is not None:
        args.reda_mode = _mode
    if _no_js:
        args.reda_jumpstart = "none"
    logger.console_logger.info(f"[task_assigner] {_name}: train_task_assigner={args.train_task_assigner} "
                               f"task_assigner_algo={args.task_assigner_algo!r} "
                               f"default_task_assigner={args.env_args['default_task_assigner']}")

    if getattr(args, "train_task_assigner", False) and args.runner != "parallel":
        logger.console_logger.info(
            f"[joint] runner='{args.runner}' -> change to parallel for task assigner training"
            f"(batch_size_run={args.batch_size_run})")
        args.runner = "parallel"

    # Init runner so we can get env info
    runner = r_REGISTRY[args.runner](args=args, logger=logger)

    # Set up schemes and groups here
    env_info = runner.get_env_info()
    args.n_agents = env_info["n_agents"]
    args.n_actions = env_info["n_actions"]
    args.state_shape = env_info["state_shape"]

    # Default/Base scheme
    scheme = {
        "state": {"vshape": env_info["state_shape"]},
        "obs": {"vshape": env_info["obs_shape"], "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
        "avail_actions": {
            "vshape": (env_info["n_actions"],),
            "group": "agents",
            "dtype": th.int,
        },
        "reward": {"vshape": (1,)},
        "terminated": {"vshape": (1,), "dtype": th.uint8},
    }
    if "log_probs" in args.extra_in_buffer:
        scheme["log_probs"] = {"vshape": (1,), "group": "agents"}
    if "values" in args.extra_in_buffer:
        scheme["values"] = {"vshape": (1,), "group": "agents"}

    groups = {"agents": args.n_agents}
    preprocess = {"actions": ("actions_onehot", [OneHot(out_dim=args.n_actions)])}

    if "log_probs" in args.extra_in_buffer:
        scheme["log_probs"] = {"vshape": (1,), "group": "agents"}
    if "values" in args.extra_in_buffer:
        scheme["values"] = {"vshape": (1,), "group": "agents"}

    buffer = ReplayBuffer(
        scheme,
        groups,
        args.buffer_size,
        env_info["episode_limit"] + 1,
        preprocess=preprocess,
        device="cpu" if args.buffer_cpu_only else args.device,
    )

    # Setup multiagent controller here
    mac = mac_REGISTRY[args.mac](buffer.scheme, groups, args)

    # Give runner the scheme
    runner.setup(scheme=scheme, groups=groups, preprocess=preprocess, mac=mac)

    # Learner
    learner = le_REGISTRY[args.learner](mac, buffer.scheme, logger, args)
    if getattr(args, "train_task_assigner", False):
        from types import SimpleNamespace as SN
        import sys as _sys
        import yaml as _yaml

        _ldrp_root = dirname(dirname(dirname(dirname(abspath(__file__)))))
        if _ldrp_root not in _sys.path:
            _sys.path.append(_ldrp_root)
        with open(os.path.join(_ldrp_root, "src", "config", "default.yaml")) as f:
            _ta = _yaml.safe_load(f)
        _ta.update({"agent_num": args.n_agents,
                    "node_num": env_info["n_actions"],
                    "task_num": args.task_num,
                    "n_envs": runner.batch_size,
                    "path_planner": args.name,
                    "use_dynamic_agents": bool(args.env_args.get("use_dynamic_agents", False)),
                    "env_key": args.env_args.get("key", ""),
                    "seed": args.seed,})
        _algo = str(args.task_assigner_algo).lower()
        if _algo == "ppo":
            from src.task_assign.task_policy.ppo import PPOAgent
            runner.task_assigner = PPOAgent(SN(**_ta))
        elif _algo == "reda":
            from src.task_assign.task_policy.reda import REDAAgent
            if args.reda_jumpstart is not None:
                _ta["reda_jumpstart"] = str(args.reda_jumpstart)
            for _f in (args.reda_jumpstart_frac, args.reda_noise_frac):
                if _f is not None and not 0.0 < float(_f) <= 1.0:
                    raise ValueError(f"reda_jumpstart_frac / reda_noise_frac must be in (0, 1] (got {_f!r})")

            if args.reda_jumpstart_frac is not None:
                _ta["reda_jumpstart_epsilon_anneal_time"] = int(float(args.reda_jumpstart_frac) * args.t_max)
            if args.reda_noise_frac is not None:
                _ta["reda_epsilon_anneal_time"] = int(float(args.reda_noise_frac) * args.t_max)
            if args.reda_allow_noop is not None:
                _ta["reda_allow_noop"] = args.reda_allow_noop
                logger.console_logger.info(f"[joint] REDA allow_noop={_ta.get('reda_allow_noop')}")
            for _key in ("reda_batch_size", "reda_updates_per_call"):
                if getattr(args, _key, None) is not None:
                    _ta[_key] = int(getattr(args, _key))
            logger.console_logger.info(f"[joint] REDA batch_size={_ta.get('reda_batch_size')} "
                                       f"updates_per_call={_ta.get('reda_updates_per_call')}")
            logger.console_logger.info(f"[joint] REDA jumpstart={_ta.get('reda_jumpstart')} "
                                       f"jumpstart_steps={_ta.get('reda_jumpstart_epsilon_anneal_time')} "
                                       f"noise_steps={_ta.get('reda_epsilon_anneal_time')}")
            runner.task_assigner = REDAAgent(SN(**_ta))
        else:
            raise ValueError(f"task_assigner_algo must be 'ppo' or 'reda' when train_task_assigner is True (got {_algo!r})")
        runner.task_assigner.set_test_mode(False)
        logger.console_logger.info(
            f"[joint] task assigner enabled (n_envs={runner.batch_size})")

    if args.use_cuda:
        learner.cuda()

    if args.checkpoint_path != "":

        timesteps = []
        timestep_to_load = 0

        if not os.path.isdir(args.checkpoint_path):
            logger.console_logger.info(
                "Checkpoint directiory {} doesn't exist".format(args.checkpoint_path)
            )
            return

        # Go through all files in args.checkpoint_path
        for name in os.listdir(args.checkpoint_path):
            full_name = os.path.join(args.checkpoint_path, name)
            # Check if they are dirs the names of which are numbers
            if os.path.isdir(full_name) and name.isdigit():
                timesteps.append(int(name))

        if args.load_step == 0:
            # choose the max timestep
            timestep_to_load = max(timesteps)
        else:
            # choose the timestep closest to load_step
            timestep_to_load = min(timesteps, key=lambda x: abs(x - args.load_step))

        model_path = os.path.join(args.checkpoint_path, str(timestep_to_load))

        if os.path.exists(os.path.join(model_path, "path", "agent.th")):
            model_path = os.path.join(model_path, "path")

        logger.console_logger.info("Loading model from {}".format(model_path))
        learner.load_models(model_path)
        runner.t_env = timestep_to_load

        if args.evaluate or args.save_replay:
            runner.log_train_stats_t = runner.t_env
            evaluate_sequential(args, runner)
            logger.log_stat("episode", runner.t_env, runner.t_env)
            logger.print_recent_stats()
            logger.console_logger.info("Finished Evaluation")
            return

    # start training
    episode = 0
    last_test_T = -args.test_interval - 1
    last_log_T = 0
    model_save_time = 0

    start_time = time.time()
    last_time = start_time

    logger.console_logger.info("Beginning training for {} timesteps".format(args.t_max))

    while runner.t_env <= args.t_max:

        # Run for a whole episode at a time
        episode_batch = runner.run(test_mode=False)
        buffer.insert_episode_batch(episode_batch)

        if buffer.can_sample(args.batch_size):
            episode_sample = buffer.sample(args.batch_size)

            # Truncate batch to only filled timesteps
            max_ep_t = episode_sample.max_t_filled()
            episode_sample = episode_sample[:, :max_ep_t]

            if episode_sample.device != args.device:
                episode_sample.to(args.device)

            learner.train(episode_sample, runner.t_env, episode)

            if getattr(args, "train_task_assigner", False):
                # task_assignerの学習
                runner.task_assigner.process_end_episode()
                if runner.task_assigner.update_ready():
                    ta_stats = runner.task_assigner.update()
                    if isinstance(ta_stats, dict):
                        for k, v in ta_stats.items():
                            logger.log_stat(f"task/{k}", v, runner.t_env)
        # Execute test runs once in a while
        n_test_runs = max(1, args.test_nepisode // runner.batch_size)
        if (runner.t_env - last_test_T) / args.test_interval >= 1.0:

            logger.console_logger.info(
                "t_env: {} / {}".format(runner.t_env, args.t_max)
            )
            logger.console_logger.info(
                "Estimated time left: {}. Time passed: {}".format(
                    time_left(last_time, last_test_T, runner.t_env, args.t_max),
                    time_str(time.time() - start_time),
                )
            )
            last_time = time.time()

            last_test_T = runner.t_env
            for _ in range(n_test_runs):
                runner.run(test_mode=True)

        if args.save_model and (
            runner.t_env - model_save_time >= args.save_model_interval
            or model_save_time == 0
        ):
            model_save_time = runner.t_env
            save_path = os.path.join(
                args.local_results_path, "models", args.unique_token, str(runner.t_env)
            )
            # "results/models/{}".format(unique_token)
            os.makedirs(os.path.join(save_path, "path"), exist_ok=True)
            logger.console_logger.info("Saving models to {}".format(save_path))

            # learner should handle saving/loading -- delegate actor save/load to mac,
            # use appropriate filenames to do critics, optimizer states
            learner.save_models(os.path.join(save_path, "path"))
            if getattr(args, "train_task_assigner", False):
                runner.task_assigner.set_total_steps(runner.t_env)
                runner.task_assigner.save_models(os.path.join(save_path, "task"))

        episode += args.batch_size_run

        if (runner.t_env - last_log_T) >= args.log_interval:
            logger.log_stat("episode", episode, runner.t_env)
            logger.print_recent_stats()
            last_log_T = runner.t_env

    runner.close_env()
    logger.console_logger.info("Finished Training")


def args_sanity_check(config, _log):

    # set CUDA flags
    # config["use_cuda"] = True # Use cuda whenever possible!
    if config["use_cuda"] and not th.cuda.is_available():
        config["use_cuda"] = False
        _log.warning(
            "CUDA flag use_cuda was switched OFF automatically because no CUDA devices are available!"
        )

    if config["test_nepisode"] < config["batch_size_run"]:
        config["test_nepisode"] = config["batch_size_run"]
    else:
        config["test_nepisode"] = (
            config["test_nepisode"] // config["batch_size_run"]
        ) * config["batch_size_run"]

    return config
