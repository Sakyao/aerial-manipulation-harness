from amg.config.loader import ConfigLoader


class AmgConfigFactory:
    @staticmethod
    def loadConfig(root, cfgname):
        module, modulePath, tags = ConfigLoader.getModule(prefix="amg.cfgops", modulePath=cfgname)
        try:
            config = module.mcfg(tags)
            return config.finalize(root, cfgname, tags)
        except Exception as exc:
            raise ValueError(
                "Failed to load cfgop <{}> (modulePath={}, tags={}): {}".format(cfgname, modulePath, tags, exc)
            )