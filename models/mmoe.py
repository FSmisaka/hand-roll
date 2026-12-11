from torch import nn

from core.layers import DNNs
from core.multitask import SharedFeatures, expert_gate, mix_experts


class MMoE(SharedFeatures):
    def __init__(self, feature_columns, model_config):
        super().__init__(feature_columns, "mmoe")
        self.task_names = model_config.get("task_names", ["is_click", "long_view", "is_like"])
        count = model_config.get("expert_nums", 4)
        expert_units = model_config.get("expert_dnn_units", [128, 64])
        gate_units = model_config.get("gate_dnn_units", [128, 64])
        tower_units = model_config.get("task_tower_dnn_units", [128, 64])
        dropout = model_config.get("dropout_rate", 0.1)
        self.experts = nn.ModuleList(
            DNNs(expert_units, dropout_rate=dropout, input_dim=self.input_dim) for _ in range(count)
        )
        self.gates = nn.ModuleList(expert_gate(self.input_dim, gate_units, count, dropout) for _ in self.task_names)
        self.towers = nn.ModuleList(
            DNNs([*tower_units, 1], dropout_rate=dropout, input_dim=expert_units[-1]) for _ in self.task_names
        )

    def score(self, inputs):
        encoded = self.encode(inputs)
        experts = [expert(encoded) for expert in self.experts]
        return tuple(tower(mix_experts(experts, gate(encoded))).sigmoid()
                     for gate, tower in zip(self.gates, self.towers))


def build_mmoe_model(feature_columns, model_config):
    return MMoE(feature_columns, model_config), None, None
