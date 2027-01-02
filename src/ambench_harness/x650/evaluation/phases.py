"""Five Harness capabilities. Keep trusted scoring and public policy interfaces separate."""
from dataclasses import asdict, dataclass
from typing import Protocol

from ...agent.observation import Observation
from ..agent_tools import REGISTRY
from ..stages import STAGES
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
        STAGES["search"].title, STAGES["search"].public_input, STAGES["search"].output,
        "预算内覆盖目标并交接可用视图", "局部双向换视、深度表面地图及目标视图覆盖", "开放环境全局探索和语义确认"),
    "perception": Capability(
        STAGES["perception"].title, STAGES["perception"].public_input, STAGES["perception"].output,
        "指点命中率、掩码 IoU、三维误差", "冻结近景指点、分割与可见表面三维中心误差", "完整物体姿态和远景多目标识别"),
    "navigation": Capability(
        STAGES["navigation"].title, STAGES["navigation"].public_input, STAGES["navigation"].output,
        "到位、腕部路径检查、稳定且近景可用", "独立抵近，已给视点及偏移视点的交接验收", "全机避障、远程规划和末端装配对齐"),
    "operation": Capability(
        STAGES["operation"].title, STAGES["operation"].public_input, STAGES["operation"].output,
        "物理抓稳、取出、运输、放置或装配、撤离", "九任务逐目标独立抓取",
        "通用独立运输、放置、装配与撤离起点"),
    "recovery": Capability(
        STAGES["recovery"].title, STAGES["recovery"].public_input, STAGES["recovery"].output,
        "配对救回、干预致败、正常误触发与额外动作", "K1、A1 正常/抵近中断配对",
        "九任务通用故障起点及多类故障独立核验"),
}
if tuple(p.title for p in PHASES.values()) != tuple(HARNESS_PHASES):
    raise RuntimeError("X650 capabilities must match the Harness phase catalog")


def catalog():
    menu = REGISTRY.catalog()
    return {key: dict(asdict(spec), tools=list(menu[key]), backends=menu[key]) for key, spec in PHASES.items()}


class SearchPolicy(Protocol):
    def __call__(self, observation: Observation, history: tuple) -> dict:
        """Request a view change, submit a candidate view or stop. No truth-based search."""
        ...


class NavigationPolicy(Protocol):
    def __call__(self, observation: Observation, estimate: tuple[float, float, float]) -> dict:
        """Use a public estimate, never a private object pose. Return a motion or stop."""
        ...


def evaluate_search(policy: SearchPolicy, *, initial: Observation, history=()):
    """Evaluate one public view request. The physical runner owns motion and scoring."""
    if not callable(policy) or not isinstance(initial, Observation):
        raise ValueError("Expected a policy and calibrated search observation")
    result = policy(initial, tuple(dict(h) for h in history))
    if result.get("action") not in ("move", "submit", "stop"):
        raise ValueError("Unknown view request")
    return result


def evaluate_navigation(policy: NavigationPolicy, *, initial: Observation, estimate: tuple[float, float, float]):
    """The assigned waypoint is distinct from the private view and settlement judge."""
    if not callable(policy) or not isinstance(initial, Observation):
        raise ValueError("Expected a policy and calibrated transit observation")
    result = policy(initial, tuple(estimate))
    if result.get("action") not in ("move", "stop"):
        raise ValueError("Unknown approach request")
    return result


def unavailable(stages):
    return [f"{key}（{PHASES[key].missing}）" for key in stages if not PHASES[key].available]
