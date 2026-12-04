import os
import sys


class AmgSysConfig:
    # Only the configuration selector (and a couple of system toggles) come from the
    # command line. Every task/run parameter lives in a cfgops Python file.
    def __init__(self):
        self.cfgopsOverwrite = os.environ.get("AMG_CFG")

        argv = sys.argv
        for i in range(len(argv)):
            arg = argv[i]
            if arg in ("--cfg", "--c"):
                if i + 1 >= len(argv):
                    raise ValueError("Missing value for {}".format(arg))
                self.cfgopsOverwrite = argv[i + 1]