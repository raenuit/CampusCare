"""角色实例运行统计、健康度评分、故障冷却与单请求恢复探测。"""
from collections import deque
import math
from time import monotonic


def record_agent_stats(
    stats: dict, agent_type: str, status: str, elapsed_ms: float
) -> None:
    """记录单个角色实例一次执行的状态（success/partial/failed）与耗时。"""
    if status not in ("success", "partial", "failed"):
        raise ValueError("不支持的执行状态")
    if isinstance(elapsed_ms, bool) or not isinstance(elapsed_ms, (int, float)) or not math.isfinite(elapsed_ms) or elapsed_ms < 0:
        raise ValueError("耗时必须是大于等于0的有限数字")

    agent_stats = stats.setdefault(agent_type, {
        "total": 0,
        "success": 0,
        "partial": 0,
        "failed": 0,
        "total_ms": 0.0,
    })
    agent_stats["total"] += 1
    agent_stats[status] += 1
    agent_stats["total_ms"] += elapsed_ms
    samples = agent_stats.setdefault("samples", deque(maxlen=50))
    samples.append((monotonic(), status, elapsed_ms))


def get_recent_agent_stats(stats: dict, agent_type: str) -> dict:
    """读取最近 5 分钟（最多 50 次）滑动窗口内的成功率与平均耗时。"""
    samples = stats.get(agent_type, {}).get("samples")
    cutoff = monotonic() - 300
    if samples is not None:
        while samples and samples[0][0] < cutoff:
            samples.popleft()
    if not samples:
        return {"total": 0, "success_rate": 0.0, "average_ms": 0.0}

    total = len(samples)
    success = sum(status == "success" for _, status, _ in samples)
    total_ms = sum(elapsed_ms for _, _, elapsed_ms in samples)
    return {
        "total": total,
        "success_rate": success / total,
        "average_ms": total_ms / total,
    }


def calculate_agent_penalty(stats: dict, agent_type: str) -> float:
    """根据近期滑动窗口成功率（<90%）与耗时（>3000ms）计算实例健康惩罚分。"""
    recent = get_recent_agent_stats(stats, agent_type)
    if recent["total"] < 5:
        return 0.0

    penalty = 0.0
    if recent["success_rate"] < 0.90:
        penalty += min(0.5, (0.90 - recent["success_rate"]) * 2)
    if recent["average_ms"] > 3000:
        penalty += min(0.4, (recent["average_ms"] - 3000) / 10000)
    return min(penalty, 0.9)


def calculate_agent_health_score(stats: dict, agent_type: str) -> float:
    """综合累计成功率、平均耗时与近期惩罚分，计算角色实例运行健康度评分（用于同角色多实例择优）。"""
    entry = stats.get(agent_type, {})
    total = entry.get("total", 0)
    success_rate = entry["success"] / total if total else 1.0
    average_ms = entry["total_ms"] / total if total else 0.0
    latency_score = 1.0 / (1.0 + average_ms / 1000)
    base_score = 0.7 * success_rate + 0.3 * latency_score
    penalty = calculate_agent_penalty(stats, agent_type)
    return base_score * max(0.0, 1.0 - penalty)


def is_agent_available(stats: dict, agent_type: str) -> bool:
    """判断角色实例当前是否可被调度（未处于冷却期且无恢复探测占用）。"""
    agent_stats = stats.get(agent_type, {})
    if agent_stats.get("probe_running", False):
        return False
    retry_at = agent_stats.get("retry_at", 0.0)
    return monotonic() >= retry_at


def get_agent_recovery_status(stats: dict, agent_type: str) -> str:
    """返回人类可读的角色实例恢复状态文本。"""
    agent_stats = stats.get(agent_type, {})
    if agent_stats.get("probe_running", False):
        return "恢复测试中"

    retry_at = agent_stats.get("retry_at", 0.0)
    if not retry_at:
        return "正常"

    remaining = retry_at - monotonic()
    if remaining > 0:
        return f"冷却中（剩余{math.ceil(remaining)}秒）"
    return "冷却已结束，等待下一次请求测试恢复"


def set_agent_cooldown(
    stats: dict, agent_type: str, seconds: float = 60.0
) -> None:
    """让指定角色实例进入冷却期（默认 60 秒）。"""
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("冷却秒数必须是大于0的有限数字")

    agent_stats = stats.setdefault(agent_type, {
        "total": 0,
        "success": 0,
        "partial": 0,
        "failed": 0,
        "total_ms": 0.0,
    })
    agent_stats["retry_at"] = monotonic() + seconds


def try_acquire_agent(stats: dict, agent_type: str, request_id: str) -> bool:
    """尝试获取角色执行准入资格；冷却刚结束时仅放行单个请求做恢复探测。"""
    if not is_agent_available(stats, agent_type):
        return False

    agent_stats = stats.get(agent_type, {})
    if agent_stats.get("retry_at", 0.0):
        agent_stats["probe_running"] = True
        agent_stats["probe_owner"] = request_id
    return True


def finish_agent_probe(
    stats: dict, agent_type: str, request_id: str, status: str
) -> None:
    """结束单次恢复探测：完整成功则解除冷却，否则重新进入冷却期。"""
    if status not in ("success", "partial", "failed"):
        raise ValueError("不支持的执行状态")

    agent_stats = stats.get(agent_type, {})
    if not agent_stats.get("probe_running", False):
        return
    if agent_stats.get("probe_owner") != request_id:
        return

    agent_stats["probe_running"] = False
    agent_stats["probe_owner"] = None
    if status == "success":
        agent_stats["retry_at"] = 0.0
        if "samples" in agent_stats:
            agent_stats["samples"].clear()
    else:
        set_agent_cooldown(stats, agent_type)
