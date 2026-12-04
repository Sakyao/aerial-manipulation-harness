from amg.runtime.factory.configfactory import AmgConfigFactory


class AmgEngineFactory:
    @classmethod
    def create(cls, root, cfgname, syscfg=None):
        from amg.config.sysconf import AmgSysConfig

        syscfg = syscfg if syscfg is not None else AmgSysConfig()
        if syscfg.cfgopsOverwrite is not None:
            cfgname = syscfg.cfgopsOverwrite
        cfg = AmgConfigFactory.loadConfig(root, cfgname)
        return cls.createFromConfig(cfg)

    @classmethod
    def createFromConfig(cls, cfg):
        if cfg.engineName == "grasp":
            from amg.runtime.grasp_engine import GraspEngine

            return GraspEngine(cfg)
        if cfg.engineName == "shelf":
            from amg.runtime.shelf_engine import ShelfEngine

            return ShelfEngine(cfg)
        if cfg.engineName == "track":
            from amg.runtime.track_engine import TrackEngine

            return TrackEngine(cfg)
        if cfg.engineName == "collect":
            from amg.runtime.collect_engine import CollectEngine

            return CollectEngine(cfg)
        if cfg.engineName == "avoid":
            from amg.runtime.avoid_engine import AvoidEngine

            return AvoidEngine(cfg)
        if cfg.engineName == "explore":
            from amg.runtime.explore_engine import ExploreEngine

            return ExploreEngine(cfg)
        raise ValueError("Engine not registered: {}".format(cfg.engineName))
