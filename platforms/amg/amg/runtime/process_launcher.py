import os
import time
import signal
import subprocess
from pathlib import Path


class ProcessLauncher:
    # Manages the external ROS 2 processes (MicroXRCE-DDS agent + allocator bridge) that the
    # live-PX4 pipeline needs. Everything is launched as a subprocess from the engine, so no
    # shell orchestration script is required.
    repoRoot = str(Path(__file__).resolve().parents[2])
    cleanPath = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

    def __init__(self, cfg):
        self.cfg = cfg
        self.processes = []

    def start(self):
        proc = self.cfg.process
        if not proc.launchAgent and not proc.launchBridge:
            return
        self.killStale()
        if proc.launchBridge:
            self.ensureRos2Built()
        if proc.launchAgent:
            self.startAgent()
            time.sleep(2.0)
        if proc.launchBridge:
            self.startBridge()
            time.sleep(2.0)

    def killStale(self):
        # pkill never matches its own process; the patterns are not present in the engine cmdline.
        for pattern in self.cfg.process.stalePatterns:
            try:
                subprocess.run(["pkill", "-9", "-f", pattern], env=self.buildEnv(), timeout=10)
            except Exception:
                pass
        time.sleep(1.0)

    def buildEnv(self):
        return {
            "HOME": os.environ.get("HOME", "/root"),
            "PATH": self.cleanPath,
            "LANG": "C.UTF-8",
        }

    def rosCommand(self, inner):
        proc = self.cfg.process
        install = proc.ros2Install or self.cfg.layout.ros2InstallDir
        return "source {} && source {}/setup.bash && exec {}".format(proc.ros2Setup, install, inner)

    def rosBuildCommand(self, inner):
        # Only the ROS base is sourced here: the workspace install does not exist before the build.
        return "source {} && {}".format(self.cfg.process.ros2Setup, inner)

    def startAgent(self):
        proc = self.cfg.process
        cmd = "{} {}".format(proc.agentExecutable, " ".join(str(a) for a in proc.agentArgs))
        self.spawn(cmd, self.cfg.layout.logPath(proc.agentLogName))

    def startBridge(self):
        proc = self.cfg.process
        inner = "ros2 run {} {} --ros-args -p setpointPort:={} -p recvHost:={} -p publishRate:={}".format(
            proc.bridgePackage,
            proc.bridgeExecutable,
            proc.bridgeSetpointPort,
            proc.bridgeRecvHost,
            proc.bridgePublishRate,
        )
        self.spawn(self.rosCommand(inner), self.cfg.layout.logPath(proc.bridgeLogName))

    def spawn(self, cmd, logPath):
        handle = open(logPath, "w")
        process = subprocess.Popen(
            ["/bin/bash", "-c", cmd],
            cwd=self.repoRoot,
            env=self.buildEnv(),
            stdout=handle,
            stderr=subprocess.STDOUT,
            preexec_fn=os.setsid,
        )
        self.processes.append((process, handle))
        return process

    def ros2Src(self):
        source = self.cfg.process.ros2Src
        if source:
            return source
        return os.path.join(self.repoRoot, "ros2_ws")

    def ensureRos2Built(self):
        install = self.cfg.process.ros2Install or self.cfg.layout.ros2InstallDir
        if os.path.exists(os.path.join(install, "setup.bash")):
            return
        inner = (
            "cd {src} && colcon --log-base {log} build --packages-up-to {pkg} "
            "--build-base {build} --install-base {install}"
        ).format(
            src=self.ros2Src(),
            pkg=self.cfg.process.bridgePackage,
            build=self.cfg.layout.ros2BuildDir,
            install=install,
            log=self.cfg.layout.ros2LogDir,
        )
        logPath = self.cfg.layout.logPath("colcon_build.log")
        handle = open(logPath, "w")
        process = subprocess.Popen(
            ["/bin/bash", "-c", self.rosBuildCommand(inner)],
            cwd=self.repoRoot,
            env=self.buildEnv(),
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        process.wait()
        handle.close()
        if not os.path.exists(os.path.join(install, "setup.bash")):
            raise RuntimeError("ROS 2 build failed; see {}".format(logPath))

    def stop(self):
        for process, handle in reversed(self.processes):
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGTERM)
            except Exception:
                try:
                    process.terminate()
                except Exception:
                    pass
            try:
                process.wait(timeout=5.0)
            except Exception:
                try:
                    os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                except Exception:
                    pass
            try:
                handle.close()
            except Exception:
                pass
        self.processes = []