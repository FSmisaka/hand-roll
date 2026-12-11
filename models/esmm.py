from core.layers import DNNs
from core.multitask import SharedFeatures


class ESMM(SharedFeatures):
    def __init__(self, feature_columns, model_config):
        super().__init__(feature_columns, "dnn")
        self.task_names = model_config.get("task_names", ["is_click", "click_and_like"])
        units = model_config.get("task_tower_dnn_units", [128, 64])
        dropout = model_config.get("dropout_rate", 0.1)
        self.ctr = DNNs([*units, 1], dropout_rate=dropout, input_dim=self.input_dim)
        self.cvr = DNNs([*units, 1], dropout_rate=dropout, input_dim=self.input_dim)

    def score(self, inputs):
        encoded = self.encode(inputs)
        ctr = self.ctr(encoded).sigmoid()
        cvr = self.cvr(encoded).sigmoid()
        return ctr, ctr * cvr


def build_esmm_model(feature_columns, model_config):
    return ESMM(feature_columns, model_config), None, None
