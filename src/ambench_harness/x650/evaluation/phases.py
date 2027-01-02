"""Five Harness capabilities. Keep trusted scoring and public policy interfaces separate."""
from dataclasses import asdict, dataclass
from typing import Protocol

from ...stage_report import PHASES as HARNESS_PHASES


@dataclass(frozen=True)
class Capability:
    title: str
    public_input: str
    output: str
    criterion: str
    available: str
    missing: str


# Keys are stable CLI identifiers. Labels must stay aligned with the original Harness.
PHASES = {
    "search": Capability(
        "建图与搜索", "指令、局部观测、已走路径和剩余预算", "换视角动作或候选视点",
        "预算内找到正确目标并交接可用视图", "", "独立搜索起点、建图与视点裁判"),
    "perception": Capability(
        "识别、分割与三维定位", "目标描述、标定及近景 RGB-D", "目标像素、掩码或三维位置",
        "指点命中率、掩码 IoU、三维误差", "九任务冻结近景指点与分割", "独立三维定位误差"),
    "navigation": Capability(
        "导航、抵近与对齐", "公开目标估计、本体状态、现场深度和剩余预算", "抵近轨迹和交接姿态",
        "到位、安全、稳定且近景可用", "", "独立抵近起点、动态交接验收和安装对齐单测"),
    "operation": Capability(
        "抓取或接触操作", "近场观测、本体状态与允许的操作方向", "抓取、接触或交付动作",
        "物理抓稳、取出、运输、放置或装配、撤离", "九任务逐目标独立抓取",
        "通用独立运输、放置、装配与撤离起点"),
    "recovery": Capability(
        "核验与恢复", "观测历史、执行反馈、剩余预算和合法动作", "继续、观察、重规划或停止",
        "配对救回、干预致败、正常误触发与额外动作", "K1、A1 正常/抵近中断配对",
        "九任务通用故障起点及多类故障独立核验"),
}
if tuple(p.title for p in PHASES.values()) != tuple(HARNESS_PHASES):
    raise RuntimeError("X650 capabilities must match the Harness phase catalog")


def catalog():
    return {key: dict(asdict(spec), tools=list(HARNESS_PHASES[spec.title])) for key, spec in PHASES.items()}


@dataclass(frozen=True)
class Observation:
    """Only public values. The simulator adapter must copy sensor arrays before dispatch."""
    instruction: str
    rgb: object
    depth: object
    intrinsics: object
    camera_pose: object
    proprioception: object
    remaining_s: float


class SearchPolicy(Protocol):
    def __call__(self, observation: Observation, history: tuple) -> dict:
        """Request a view change, submit a candidate view or stop. No truth-based search."""
        ...


class NavigationPolicy(Protocol):
    def __call__(self, observation: Observation, estimate: tuple[float, float, float]) -> dict:
        """Use a public estimate, never a private object pose. Return a motion or stop."""
        ...


def evaluate_search(policy: SearchPolicy, *, initial: Observation):
    """TODO: register starts outside the target view and a private visibility/coverage judge.

    The current fixed survey exposure has no search action or map. A valid exposure cannot
    be used as a successful search. Future trials must bound time and retain every stop.
    """
    raise NotImplementedError(PHASES["search"].missing)


def evaluate_navigation(policy: NavigationPolicy, *, initial: Observation, estimate: tuple[float, float, float]):
    """TODO: reset a physics start, fly with ARC and audit the first handoff independently.

    Keep the agent's estimate separate from judge geometry. Crossing the close-up camera
    boundary alone is insufficient evidence of a stable and collision-free approach.
    """
    raise NotImplementedError(PHASES["navigation"].missing)


def unavailable(stages):
    return [f"{key}（{PHASES[key].missing}）" for key in stages if not PHASES[key].available]
