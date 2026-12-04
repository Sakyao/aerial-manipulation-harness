"""Planner registry: the single place that maps a config kind to a planner module."""


class PlannerFactory:
    @staticmethod
    def normalizeKind(kind):
        key = (kind or "egoplanner").strip().lower()
        if key == "kino":
            return "fastplanner"
        return key

    @staticmethod
    def build(kind, cfg, esdf):
        key = PlannerFactory.normalizeKind(kind)
        if key == "fastplanner":
            from amg.core.planning.planners.fastplanner import FastPlanner

            return FastPlanner(cfg, esdf)
        if key == "egoplanner":
            from amg.core.planning.planners.egoplanner import EgoPlanner

            return EgoPlanner(cfg, esdf)
        if key == "grid":
            from amg.core.planning.planners.fastplanner import GridPlanner

            return GridPlanner(cfg, esdf)
        raise ValueError("Unknown planner kind: {} (expected fastplanner, egoplanner or grid)".format(kind))