

from .common import bootstrap

bootstrap()
from navsim.agents.reva.runtime.planner import PlannerEngine


class REVAPlanner(PlannerEngine):
    model_name = "REVA_diff"

    def __init__(self, cpu_workers=32, optimized=True):
        super().__init__(cpu_workers=cpu_workers, optimized=optimized)

    def initialize(self):

        import navsim.agents.reva as components
        from navsim.agents.reva.perception import route

        components.sensor_route_from_map = route
        super().initialize()
        from navsim.agents.reva.runtime.cuda import install

        options = dict(
            motion_device_resident=True,
            encoder_launch="graph",
            scorer_launch="graph",
        )
        install(self, options)
        from navsim.agents.reva.runtime.schedule import (
            install as schedule,
        )

        schedule(self, options)
        return self

    def close(self):

        for name in ("coordinator", "pool", "table_pool"):
            executor = getattr(self, name, None)
            if executor is not None:
                executor.shutdown(wait=True)


REVA_diff = REVAPlanner
