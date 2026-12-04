import os


class DirLayout:
    # Every generated artifact (acados codegen, compiled solvers, ros2 build, results,
    # livestream temp files, logs) lives under `root`, never inside the source tree.
    def __init__(self, root, cfgname):
        self.root = root
        self.cfgname = cfgname
        self.runDir = None
        self.buildDir = None
        self.acadosDir = None
        self.ros2BuildDir = None
        self.ros2InstallDir = None
        self.ros2LogDir = None
        self.resultsDir = None
        self.logsDir = None
        self.tmpDir = None
        self.dataDir = None

    def finalize(self):
        if not isinstance(self.root, str) or len(self.root) == 0:
            raise ValueError("Invalid root: {}".format(self.root))
        os.makedirs(self.root, exist_ok=True)

        self.runDir = os.path.join(self.root, self.cfgname)
        self.buildDir = os.path.join(self.runDir, "build")
        self.acadosDir = os.path.join(self.buildDir, "acados")
        self.ros2BuildDir = os.path.join(self.buildDir, "ros2", "build")
        self.ros2InstallDir = os.path.join(self.buildDir, "ros2", "install")
        self.ros2LogDir = os.path.join(self.buildDir, "ros2", "log")
        self.resultsDir = os.path.join(self.runDir, "results")
        self.logsDir = os.path.join(self.runDir, "logs")
        self.tmpDir = os.path.join(self.runDir, "tmp")
        self.dataDir = os.path.join(self.runDir, "data")

        for dirpath in (
            self.runDir,
            self.buildDir,
            self.acadosDir,
            self.ros2BuildDir,
            self.ros2InstallDir,
            self.ros2LogDir,
            self.resultsDir,
            self.logsDir,
            self.tmpDir,
            self.dataDir,
        ):
            os.makedirs(dirpath, exist_ok=True)
        return self

    def acadosModelDir(self, modelName):
        return os.path.join(self.acadosDir, modelName)

    def resultPath(self, name):
        return os.path.join(self.resultsDir, name)

    def logPath(self, name):
        return os.path.join(self.logsDir, name)