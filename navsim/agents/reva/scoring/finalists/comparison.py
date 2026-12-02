import torch


from navsim.agents.reva.scoring.finalists.base import CandidateComparisonBase

from navsim.agents.reva.scoring.finalists.base import factor


class StructureScorer(CandidateComparisonBase):
    """使用已验证的 GRU 配方比较两条推荐，保留原始参数命名。"""

    def __init__(self, mean, std, config):
        if config["recipe"] != "gru":
            raise ValueError("发布流程只支持 GRU 比较器")
        base = dict(
            config, bev="old", layers=1, relation=False, temporal="gru", keytime=None
        )
        super().__init__(len(mean), mean, std, base)
        self.recipe = "gru"

    def forward(self, inputs):
        output = super().forward(inputs)
        probability = output["logits"].sigmoid()
        output["score"] = factor(
            torch.cat([probability[..., :4], inputs["numeric"][..., 18:19].float()], -1)
        )
        return output
