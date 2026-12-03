# NOTICE: Code derived from REDA

The code in this directory (`src/task_assign/reda/`) is a modified version of code from the following repository, adapted for LDRP.

- Original repository: [Rainlabuw/rl-enabled-distributed-assignment](https://github.com/Rainlabuw/rl-enabled-distributed-assignment)
- Commit: `e41a70c36e44c47e7f1503158a46fde38e46b7c2`
- License: Apache License 2.0 ([LICENSE](LICENSE) in this directory is a copy of the original repository's LICENSE)
- Paper: Holder, Jaques, Mesbahi, *Multi-Agent Reinforcement Learning for Sequential Satellite Assignment Problems*, AAAI-25

## Derived files and changes

| File in this directory | Original file | Main changes |
|---|---|---|
| `agent.py` | `src/modules/agents/agent.py` | Removed the RNN branch and the hidden state. Takes (input_dim, hidden_dim, n_out) instead of args |
| `selectors.py` | `REDASelector` in `src/action_selectors/action_selectors.py`, `DecayThenFlatSchedule` in `src/components/epsilon_schedules.py` | Takes a single benefit matrix. Unavailable pairs are set to a large negative value after adding noise. Linear decay only |
| `sap_q.py` | TD target in `src/learners/sap_q_learner.py`, `RunningMeanStd` in `src/components/standarize_stream.py` | Semi-MDP: rewards between consecutive decisions are discounted and summed. `RunningMeanStd` rewritten in numpy so it can be updated one step at a time |

Each file also states its original file and the changes in its header.

The glue code on the LDRP side (`src/task_assign/task_policy/reda.py`) is original LDRP code and lives outside this directory.
