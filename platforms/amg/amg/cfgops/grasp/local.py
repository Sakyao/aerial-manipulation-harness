from amg.cfgops.base import graspConfig


def mcfg(tags):
    # Offline pick-and-place: the control-allocation replica runs locally, no PX4/ROS processes.
    return graspConfig("grasp")