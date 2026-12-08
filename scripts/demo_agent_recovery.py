"""角色熔断冷却与单请求探测恢复机制独立演示脚本（零外部网络调用）。"""
from pathlib import Path
import sys
from time import sleep

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from campuscare.execution.stats import (
    calculate_agent_penalty,
    finish_agent_probe,
    get_agent_recovery_status,
    record_agent_stats,
    set_agent_cooldown,
    try_acquire_agent,
)


def demo_agent_recovery() -> None:
    """用模拟执行状态演示专业角色从连续失败、冷却熔断、单请求探测到恢复正常的全过程。"""
    stats: dict = {}
    role = "symptom"

    for number in range(1, 6):
        record_agent_stats(stats, role, "failed", 100)
        penalty = calculate_agent_penalty(stats, role)
        print(f"模拟第{number}次失败，惩罚分：{penalty:.1f}")

    if penalty >= 0.5:
        set_agent_cooldown(stats, role, seconds=1)
    print("当前状态：", get_agent_recovery_status(stats, role))
    print("请求A能否执行：", try_acquire_agent(stats, role, "demo-A"))

    sleep(1.1)
    print("等待后状态：", get_agent_recovery_status(stats, role))
    acquired = try_acquire_agent(stats, role, "demo-B")
    print("请求B能否执行：", acquired)
    print("当前状态：", get_agent_recovery_status(stats, role))
    print("请求C能否执行：", try_acquire_agent(stats, role, "demo-C"))

    if acquired:
        finish_agent_probe(stats, role, "demo-B", "success")
        record_agent_stats(stats, role, "success", 200)
    print("B模拟成功后状态：", get_agent_recovery_status(stats, role))
    print("请求D能否执行：", try_acquire_agent(stats, role, "demo-D"))


if __name__ == "__main__":
    demo_agent_recovery()
