from torch import nn

from core.layers import DNNs
from core.multitask import SharedFeatures, expert_gate, mix_experts


class CGC(nn.Module):
    def __init__(self, input_dim, tasks, config, last):
        super().__init__()
        task_count = config.get("task_expert_num", 4)
        shared_count = config.get("shared_expert_num", 2)
        task_units = config.get("task_expert_dnn_units", [128, 64])
        shared_units = config.get("shared_expert_dnn_units", [128, 64])
        task_gate = config.get("task_gate_dnn_units", [128, 64])
        shared_gate = config.get("shared_gate_dnn_units", [128, 64])
        self.task_experts = nn.ModuleList(
            nn.ModuleList(DNNs(task_units, input_dim=input_dim) for _ in range(task_count))
            for _ in tasks
        )
        self.shared_experts = nn.ModuleList(
            DNNs(shared_units, input_dim=input_dim) for _ in range(shared_count)
        )
        self.task_gates = nn.ModuleList(
            expert_gate(input_dim, task_gate, task_count + shared_count) for _ in tasks
        )
        self.shared_gate = None if last else expert_gate(
            input_dim, shared_gate, len(tasks) * task_count + shared_count
        )

    def forward(self, streams):
        shared = [expert(streams[-1]) for expert in self.shared_experts]
        private = [
            [expert(stream) for expert in experts]
            for stream, experts in zip(streams, self.task_experts)
        ]
        outputs = [
            mix_experts(experts + shared, gate(stream))
            for stream, experts, gate in zip(streams, private, self.task_gates)
        ]
        if self.shared_gate is not None:
            experts = [expert for group in private for expert in group]
            outputs.append(mix_experts(experts + shared, self.shared_gate(streams[-1])))
        return outputs


class PLE(SharedFeatures):
    def __init__(self, feature_columns, model_config):
        super().__init__(feature_columns, "ple")
        self.task_names = model_config.get("task_names", ["is_click", "long_view", "is_like"])
        levels = model_config.get("ple_level_nums", 2)
        expert_dim = model_config.get("task_expert_dnn_units", [128, 64])[-1]
        dimensions = [self.input_dim] + [expert_dim] * (levels - 1)
        self.levels = nn.ModuleList(
            CGC(dimension, self.task_names, model_config, last=(level == levels - 1))
            for level, dimension in enumerate(dimensions)
        )
        tower_units = model_config.get("task_tower_dnn_units", [128, 64])
        dropout = model_config.get("dropout_rate", 0.1)
        self.towers = nn.ModuleList(
            DNNs([*tower_units, 1], dropout_rate=dropout, input_dim=expert_dim)
            for _ in self.task_names
        )

    def score(self, inputs):
        streams = [self.encode(inputs)] * (len(self.task_names) + 1)
        for level in self.levels:
            streams = level(streams)
        return tuple(tower(stream).sigmoid() for tower, stream in zip(self.towers, streams))


def build_ple_model(feature_columns, model_config):
    return PLE(feature_columns, model_config), None, None
