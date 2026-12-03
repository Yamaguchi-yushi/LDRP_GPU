import numpy as np
import scipy.optimize

class Hungarian:
    def __init__(self):
        pass

    def assign_task(self, env):
        task_assign = [-1] * env.agent_num
        free_agents = []

        for i in range(env.agent_num):
            if getattr(env, "use_dynamic_agents", False) and (not env.active[i] or env.pending_off[i]):
                continue
            if env.assigned_tasks[i] == []:
                free_agents.append(i)

        free_tasks = [j for j in range(len(env.current_tasklist))
                      if env.current_tasklist[j][0] != -1 and env.assigned_list[j] == -1]

        if not free_agents or not free_tasks:
            return task_assign

        cost = np.zeros((len(free_agents), len(free_tasks)))
        for a, i in enumerate(free_agents): # aは行の番号，iはエージェントの番号
            for b, j in enumerate(free_tasks):  # bは列の番号，jはタスクの番号
                d = env.get_path_length(env.goal_array[i], env.current_tasklist[j][0])
                cost[a, b] = 1e9 if d is None else d

        rows, cols = scipy.optimize.linear_sum_assignment(cost)
        for a, b in zip(rows, cols):
            if cost[a, b] < 1e9:
                task_assign[free_agents[a]] = free_tasks[b]
        return task_assign
        
