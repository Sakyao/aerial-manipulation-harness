"""Dynamic loader for cfgops modules: resolves a dotted config path plus @tags."""

import importlib


class ConfigLoader:
    @staticmethod
    def getModule(prefix, modulePath):
        # Resolve "grasp.hil.livestream@2" into (module cfgops.grasp.hil, tags ["livestream@2"]):
        # import the dotted prefix greedily until a token is no longer a sub-module. An inline
        # tag on the last module token ("explore.warehouse@hard") is split before the import so
        # both "explore.warehouse@hard" and "explore.warehouse.hard" select the same module.
        module = importlib.import_module(prefix)
        tokens = modulePath.split(".")
        tags = []
        flip = False
        for token in tokens:
            if flip:
                tags.append(token)
                continue
            parts = token.split("@", 1)
            moduleToken = parts[0]
            inlineTag = parts[1] if len(parts) > 1 else None
            try:
                module = importlib.import_module(".{}".format(moduleToken), package=prefix)
                prefix = "{}.{}".format(prefix, moduleToken)
                if inlineTag is not None:
                    tags.append(inlineTag)
                    flip = True
            except ModuleNotFoundError:
                tags.append(token)
                flip = True
        return module, prefix, tags