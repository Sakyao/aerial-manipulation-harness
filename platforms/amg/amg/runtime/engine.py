import os
import warnings

from amg.runtime.seed import Seed


class AmgEngine:
    # Base orchestrator: owns the resolved config, prepares the external run directory and
    # seeds the process, then delegates to a task-specific execute().
    def __init__(self, cfg):
        self.cfg = cfg
        self.root = cfg.root
        self.cfgname = cfg.cfgname

    def initialize(self):
        warnings.filterwarnings("ignore", category=FutureWarning)
        Seed.setSeedGlobal(self.cfg.seed)
        os.makedirs(self.cfg.layout.tmpDir, exist_ok=True)
        os.environ["TMPDIR"] = self.cfg.layout.tmpDir
        os.chdir(self.cfg.layout.runDir)
        print("[amg] engine<{}> cfg=<{}> runDir=<{}>".format(type(self).__name__, self.cfgname, self.cfg.layout.runDir))

    def run(self):
        self.initialize()
        self.execute()
        print("[amg] engine done")

    def execute(self):
        raise NotImplementedError