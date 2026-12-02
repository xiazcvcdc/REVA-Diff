from torch import nn
from navsim.agents.reva.scoring.candidates.classification import (
    ClassificationSelector,
)


class SafetyScratchSelector(ClassificationSelector):
    def __init__(self, config):
        super().__init__(config)
        drop = config["dropout"]
        attention = config["attention_dropout"]
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.p = drop
            if isinstance(module, nn.MultiheadAttention):
                module.dropout = attention

        for layer in self.decoder.layers:
            layer.ffn = nn.Sequential(
                layer.ffn[0], layer.ffn[1], nn.Dropout(drop), layer.ffn[2]
            )
        self.encoder = nn.Sequential(
            *list(self.encoder.children())[:-1],
            nn.Dropout(drop),
            list(self.encoder.children())[-1],
        )
        for name, head in self.heads.items():
            self.heads[name] = nn.Sequential(
                *list(head.children())[:-1], nn.Dropout(drop), list(head.children())[-1]
            )

        for layer in [self.time_proj, self.context_out]:
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)
        self.bev_channel_dropout = nn.Dropout2d(config["feature_dropout"])
        self.agent_channel_dropout = nn.Dropout1d(config["feature_dropout"])

    def regularize_scene(self, scene):

        return dict(
            scene,
            bev=self.bev_channel_dropout(scene["bev"]),
            agents=self.agent_channel_dropout(
                scene["agents"].transpose(1, 2)
            ).transpose(1, 2),
        )
