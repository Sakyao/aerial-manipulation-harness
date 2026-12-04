import argparse
import os


class IsaacSession:
    # Drives IsaacLab without exposing launcher options as command-line flags: a full default
    # launcher namespace is built from the config and handed to launch_simulation.
    def __init__(self, cfg):
        self.cfg = cfg

    def launcherArgs(self):
        from isaaclab.app import add_launcher_args

        parser = argparse.ArgumentParser()
        add_launcher_args(parser)
        args = parser.parse_args([])
        view = self.cfg.view
        args.device = self.cfg.control.device
        args.visualizer = list(view.visualizer)
        args.livestream = int(view.livestream)
        args.enable_cameras = bool(view.enableCameras)
        return args

    def visualizerCfgs(self):
        # The Kit visualizer's own eye/lookat drives the recorded/streamed viewport camera;
        # sim.set_camera_view alone is overridden by it.
        view = self.cfg.view
        if "kit" not in view.visualizer:
            return []
        from isaaclab_visualizers.kit import KitVisualizerCfg

        return [KitVisualizerCfg(eye=tuple(view.cameraEye), lookat=tuple(view.cameraTarget))]

    def run(self, body):
        from isaaclab.app import launch_simulation
        from isaaclab.sim import SimulationCfg, SimulationContext

        view = self.cfg.view
        if view.headless and view.livestream <= 0:
            os.environ["HEADLESS"] = "1"

        args = self.launcherArgs()
        simCfg = SimulationCfg(
            dt=self.cfg.control.physicsDt,
            device=self.cfg.control.device,
            gravity=(0.0, 0.0, -9.81),
            enable_scene_query_support=True,
            visualizer_cfgs=self.visualizerCfgs(),
        )
        with launch_simulation(simCfg, args):
            sim = SimulationContext(simCfg)
            return body(sim)