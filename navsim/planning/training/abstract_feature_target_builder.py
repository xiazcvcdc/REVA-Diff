from abc import abstractmethod
from typing import Dict

from torch import Tensor

from navsim.common.dataclasses import AgentInput


class AbstractFeatureBuilder:

    def __init__(self):
        pass

    @abstractmethod
    def get_unique_name(self) -> str:

        pass

    @abstractmethod
    def compute_features(self, agent_input: AgentInput) -> Dict[str, Tensor]:

        pass
