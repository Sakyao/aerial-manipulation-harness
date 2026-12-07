"""Resolve public experiment choices to supported benchmark implementations."""

AM_BENCH_PROFILES = {
    "fa_hexa": {
        "mpc": "FAHexa-Abs-MPC",
        "ik_pid": "FAHexa-Abs-PID",
        "ik_l1": "FAHexa-Abs-L1",
        "base_joint_pid": "FAHexa-BaseJoint-Abs-PID",
        "base_joint_l1": "FAHexa-BaseJoint-Abs-L1",
    },
    "ua_hexa": {"ik_pid": "UAHexa-Abs-PID"},
    "ua_quad": {"ik_pid": "UAQuad-Abs-PID"},
    "omni_hexa": {"ik_pid": "OmniHexa-Abs-PID"},
    "ee_only": {"pose_pid": "EE-Abs-PID", "pose_l1": "EE-Abs-L1"},
    "amg": {"mpc": "AMGHexa-Abs-MPC"},
}
PROFILE_CHOICES = {
    profile: (platform, controller)
    for platform, controllers in AM_BENCH_PROFILES.items()
    for controller, profile in controllers.items()
}
CONTROLLERS = tuple(dict.fromkeys(controller for _, controller in PROFILE_CHOICES.values()))
PLATFORMS = (*AM_BENCH_PROFILES, "quad_panda")
METHOD_KEYS = {"detection": "locate", "segmentation": "segment", "grasp_pose": "grasp"}


def ambench_profile(platform, controller, profile):
    if platform == "ee":
        platform = "ee_only"
    if profile is not None:
        if profile not in PROFILE_CHOICES:
            raise ValueError(f"Unknown AM-Bench environment profile: {profile}")
        selected_platform, selected_controller = PROFILE_CHOICES[profile]
        if platform not in (None, selected_platform) or controller not in (None, selected_controller):
            raise ValueError("Platform or controller conflicts with the explicit AM-Bench environment profile")
        return selected_platform, selected_controller, profile
    platform = platform or "fa_hexa"
    options = AM_BENCH_PROFILES.get(platform)
    if not options:
        raise ValueError(f"AM-Bench does not provide platform={platform}")
    controller = controller or next(iter(options))
    if controller not in options:
        raise ValueError(f"AM-Bench platform={platform} supports: {', '.join(options)}")
    return platform, controller, options[controller]
