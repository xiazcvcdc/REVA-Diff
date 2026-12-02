import numpy as np
import torch


class ModelEMA:

    def __init__(self, module, decay):
        if not 0 <= decay < 1:
            raise ValueError("EMA decay must be in [0,1)")
        self.decay = decay
        self.updates = 0
        self.shadow = {k: v.detach().clone() for k, v in module.state_dict().items()}

    @torch.no_grad()
    def update(self, module):
        self.updates += 1
        for key, value in module.state_dict().items():
            if value.is_floating_point():
                self.shadow[key].lerp_(value.detach(), 1 - self.decay)
            else:
                self.shadow[key].copy_(value)

    def state_dict(self):
        return {"decay": self.decay, "updates": self.updates, "shadow": self.shadow}

    def load_state_dict(self, state):
        if state["decay"] != self.decay:
            raise ValueError("EMA decay changed")
        if set(state["shadow"]) != set(self.shadow):
            raise ValueError("EMA model keys changed")
        self.updates = state["updates"]
        self.shadow = {
            k: v.to(self.shadow[k].device) for k, v in state["shadow"].items()
        }
