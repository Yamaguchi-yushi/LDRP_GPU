# Copyright 2025 Holder, Jaques, Mesbahi (Rainlabuw/rl-enabled-distributed-assignment)
# Licensed under the Apache License, Version 2.0 (see LICENSE in this directory).
#
# Derived from: src/modules/agents/agent.py (commit e41a70c)
# Modified for LDRP (2026-11-30):
#   - Removed the RNN branch (the original config dictator_reda.yaml also uses use_rnn: False)
#   - Takes (input_dim, hidden_dim, n_out) instead of args
#   - Removed passing of the hidden state

import torch.nn as nn
import torch.nn.functional as F

class Agent(nn.Module):
    """ エージェント１台分のQ値を出す２層のMLP (全エージェントで重みを共有する). """

    def __init__(self, input_dim, hidden_dim, n_out):
        super(Agent, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_out = n_out
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.rnn = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, n_out)

    def forward(self, inputs):
        x = F.relu(self.fc1(inputs))
        h = F.relu(self.rnn(x))
        return self.fc2(h)