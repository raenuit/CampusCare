"""CampusCare 交互式终端入口：管理校园健康求助会话、知识库同步与四层记忆持久化。"""
import argparse
import asyncio
from copy import deepcopy
from functools import partial
import json
from pathlib import Path
import re
from time import monotonic, perf_counter

from campuscare.execution.skill_loader import load_skills
from campuscare.execution.stats import (
    calculate_agent_health_score,
    get_agent_recovery_status,
    get_recent_agent_stats,
)
from campuscare.knowledge.rag_pipeline import (
    load_knowledge_documents,
    split_knowledge_documents,
)
from campuscare.knowledge.vector_store import (
    create_knowledge_client,
    import_knowledge_chunks,
    query_knowledge_collection,
)
from campuscare.llm_client import create_model_client, load_model_config
from campuscare.memory.episodic_memory import (
    clear_memory_episodes,
    create_memory_collection,
    search_memory_episodes,
    store_memory_episode,
)
from campuscare.memory.history_summary import (
    append_turn,
    load_memory,
    save_memory,
    update_memory,
)
from campuscare.memory.user_profile import (
    MAX_PROFILE_INPUT_MESSAGES,
    clear_user_profile,
    create_profile_collection,
    has_explicit_profile_preference,
    has_profile_preference_signal,
    load_user_profile,
    should_update_profile,
    update_user_profile,
)
from campuscare.routing.orchestrator import AgentOrchestrator
from campuscare.routing.session import AgentSession

MAX_HISTORY_TURNS = 60
MAX_STORED_HISTORY_TURNS = 200
LOCAL_USER_ID = "local-user"


def read_message() -> str:
    """读取终端用户输入并去除首尾空白。"""
    return input("你：").strip()


def is_valid_message(message: str) -> bool:
    """校验输入消息长度是否在 1–12000 字符有效范围内。"""
    return 1 <= len(message.strip()) <= 12000


def memory_path_for_session(session_name: str, user_id: str = LOCAL_USER_ID) -> Path:
    """根据用户编号与会话名定位本地 JSON 记忆文件路径。"""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", session_name):
        raise ValueError("会话名必须为1到64个英文字母、数字、下划线或连字符")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", user_id):
        raise ValueError("用户编号必须为1到40个英文字母、数字、下划线或连字符")
    session_name = session_name.lower()
    user_id = user_id.lower()
    filename = "session.json" if session_name == "default" else f"session-{session_name}.json"
    directory = Path(__file__).resolve().parent / "memory_data"
    if user_id != LOCAL_USER_ID:
        directory = directory / f"user-{user_id}"
    return directory / filename


async def run_chat(
    session_name: str = "default",
    *,
    user_id: str = LOCAL_USER_ID,
    symptom_models: list[str] | None = None,
    technical_models: list[str] | None = None,
) -> None:
    """启动交互式校园健康求助会话，处理终端指令与多轮对话并维护持久化记忆。"""
    try:
        memory_path = memory_path_for_session(session_name, user_id)
        config = load_model_config()
    except ValueError as error:
        print(error)
        return
    session_name = session_name.lower()
    user_id = user_id.lower()

    try:
        memory = load_memory(memory_path)
    except (OSError, ValueError) as error:
        print("读取记忆失败，请检查记忆文件后重试。错误类型：", type(error).__name__)
        return

    project_root = Path(__file__).resolve().parent
    knowledge_path = project_root / "knowledge"
    knowledge_store_path = project_root / "knowledge_data" / "chroma"
    try:
        documents = load_knowledge_documents(knowledge_path)
        chunks = split_knowledge_documents(documents)
        knowledge_client = create_knowledge_client(knowledge_store_path)
        print("正在同步ChromaDB知识库，首次导入可能需要下载向量模型。")
        collection = await asyncio.to_thread(import_knowledge_chunks, knowledge_client, chunks)
    except Exception as error:
        print("ChromaDB知识库初始化失败。错误类型：", type(error).__name__)
        print("错误详情：", str(error))
        return
    knowledge_retriever = partial(query_knowledge_collection, collection) if chunks else None

    try:
        memory_collection = await asyncio.to_thread(create_memory_collection, knowledge_client, user_id)
    except Exception as error:
        memory_collection = None
        print("历史归档初始化失败，本次仅使用近期历史和摘要。错误类型：", type(error).__name__)
    memory_archiver = (
        partial(store_memory_episode, memory_collection, session_name=session_name)
        if memory_collection is not None else None
    )
    memory_retriever = (
        partial(search_memory_episodes, memory_collection, session_name=session_name)
        if memory_collection is not None else None
    )

    try:
        profile_collection = await asyncio.to_thread(create_profile_collection, knowledge_client)
        profile = await asyncio.to_thread(load_user_profile, profile_collection, user_id)
    except Exception as error:
        profile_collection = None
        profile = {}
        print("用户画像读取失败，本次不使用画像。错误类型：", type(error).__name__)

    skills_path = project_root / "skills"
    try:
        skills = load_skills(skills_path)
    except OSError as error:
        skills = []
        print("技能目录加载失败。错误类型：", type(error).__name__)

    client = create_model_client(config)
    extra_symptom_models = symptom_models if symptom_models is not None else technical_models
    orchestrator = AgentOrchestrator(
        client,
        config["model"],
        knowledge_retriever=knowledge_retriever,
        agent_models={"symptom": [model.strip() for model in (extra_symptom_models or []) if model.strip()]},
    )
    session = AgentSession(
        orchestrator,
        memory["history"],
        memory["summary"],
        memory_retriever=memory_retriever,
        user_profile=profile,
        conversation_state=memory.get("conversation_state"),
    )
    last_profile_update = None
    profile_task = None
    pending_profile_history = None
    unprocessed_profile_messages: list[dict] = []
    pending_profile_flagged = False

    async def refresh_profile() -> None:
        nonlocal last_profile_update, pending_profile_history
        while pending_profile_history is not None:
            history_snapshot = pending_profile_history
            pending_profile_history = None
            try:
                session.user_profile = await update_user_profile(
                    profile_collection, user_id, history_snapshot, client, config["model"]
                )
                last_profile_update = monotonic()
            except Exception as error:
                print("用户画像更新失败，继续使用旧画像。错误类型：", type(error).__name__)
                unprocessed_profile_messages[:0] = history_snapshot
                del unprocessed_profile_messages[:-MAX_PROFILE_INPUT_MESSAGES]

    print(f"当前用户：{user_id}，当前会话：{session_name}")
    print("提示：CampusCare 仅提供日常健康科普与就医参考，不替代医生诊断；急危重症请立即拨打 120，心理危机请拨打 12356。")
    print("输入 /new 清空近期历史和摘要，/quit 退出。")
    print("历史归档跨会话保留；输入 /forget-history 仅清空历史归档。")
    print("输入 /skills 查看技能，/reload-skills 重新加载技能。")
    print("输入 /reload-knowledge 重新加载知识文档并清空检索缓存。")
    print("输入 /stats 查看本次运行的Agent统计。")
    print("输入 /profile 查看数据库中已保存的用户画像，/forget-profile 清空当前用户的画像。")

    try:
        while True:
            try:
                message = await asyncio.to_thread(read_message)
            except EOFError:
                break

            if message == "/quit":
                print("再见！")
                break

            if message == "/forget-profile":
                if profile_collection is None:
                    print("用户画像功能未初始化，本次无法清空。")
                else:
                    try:
                        if profile_task is not None:
                            await profile_task
                        await asyncio.to_thread(clear_user_profile, profile_collection, user_id)
                    except Exception as error:
                        print("用户画像清空失败，内存画像保持不变。错误类型：", type(error).__name__)
                    else:
                        session.user_profile = {}
                        unprocessed_profile_messages.clear()
                        pending_profile_flagged = False
                        last_profile_update = monotonic()
                        print("数据库和当前会话的画像已清空。清空前的旧对话不会再被重新提炼。")
                continue

            if message == "/profile":
                if profile_collection is None:
                    print("用户画像功能未初始化，本次无法读取。")
                else:
                    try:
                        profile = await asyncio.to_thread(load_user_profile, profile_collection, user_id)
                    except Exception as error:
                        print("读取用户画像失败。错误类型：", type(error).__name__)
                    else:
                        print("已保存的用户画像：")
                        print(json.dumps(profile, ensure_ascii=False, indent=2))
                continue

            if message == "/forget-history":
                if memory_collection is None:
                    print("历史归档未初始化，本次无法清空。")
                else:
                    try:
                        await asyncio.to_thread(clear_memory_episodes, memory_collection)
                    except Exception as error:
                        print("历史归档清空未完成，部分片段可能已删除。错误类型：", type(error).__name__)
                    else:
                        print("历史归档已清空；近期历史、摘要和知识库保持不变。")
                continue

            if message == "/reload-knowledge":
                try:
                    documents = load_knowledge_documents(knowledge_path)
                    chunks = split_knowledge_documents(documents)
                    orchestrator.knowledge_cache = {}
                    collection = await asyncio.to_thread(
                        import_knowledge_chunks, knowledge_client, chunks
                    )
                except Exception as error:
                    print("知识库重新加载失败，部分写入可能已完成。错误类型：", type(error).__name__)
                else:
                    orchestrator.knowledge_retriever = (
                        partial(query_knowledge_collection, collection) if chunks else None
                    )
                    orchestrator.knowledge_cache = {}
                    print(f"已同步 {len(chunks)} 个知识片段，检索缓存已清空。")
                continue

            if message == "/stats":
                if not orchestrator.agent_stats:
                    print("尚无Agent执行记录。")
                for role, stats in orchestrator.agent_stats.items():
                    success_rate = stats["success"] / stats["total"] if stats["total"] else 0.0
                    average_ms = stats["total_ms"] / stats["total"] if stats["total"] else 0.0
                    health_score = calculate_agent_health_score(orchestrator.agent_stats, role)
                    print(
                        f"{role}：执行{stats['total']}次，成功{stats['success']}次，"
                        f"部分完成{stats['partial']}次，失败{stats['failed']}次，"
                        f"成功率{success_rate:.1%}，平均耗时{average_ms:.0f} ms，健康度评分{health_score:.3f}"
                    )
                    recent = get_recent_agent_stats(orchestrator.agent_stats, role)
                    if recent["total"]:
                        print(
                            f"  最近5分钟（最多50次）：{recent['total']}次，"
                            f"成功率{recent['success_rate']:.1%}，"
                            f"平均耗时{recent['average_ms']:.0f} ms"
                        )
                    else:
                        print("  最近5分钟暂无执行记录。")
                    if role.split(":", 1)[0] in ("symptom", "medication", "clinic"):
                        recovery_status = get_agent_recovery_status(orchestrator.agent_stats, role)
                        print(f"  恢复状态：{recovery_status}")
                    else:
                        print("  恢复状态：未启用冷却机制。")
                for tool_name, stats in orchestrator.tool_stats.items():
                    average_ms = stats["total_ms"] / stats["total"]
                    print(
                        f"工具 {tool_name}：调用{stats['total']}次，失败{stats['failed']}次，"
                        f"其中执行失败{stats['execution_failed']}次，"
                        f"平均耗时{average_ms:.0f} ms"
                    )
                continue

            if message == "/skills":
                print(f"已加载技能 {len(skills)} 份。")
                for skill in skills:
                    status = "启用" if skill["enabled"] else "停用"
                    agents = "、".join(skill["agents"]) or "所有角色"
                    keywords = "、".join(skill["keywords"]) or "不限关键词"
                    print(f"- {skill['name']}（{status}）")
                    print(f"  适用角色：{agents}。关键词：{keywords}")
                continue

            if message == "/reload-skills":
                try:
                    skills = load_skills(skills_path)
                except OSError as error:
                    print("技能目录重新加载失败，继续使用原有技能。错误类型：", type(error).__name__)
                else:
                    print(f"已重新加载技能文件，读取成功 {len(skills)} 份。")
                continue

            if message == "/new":
                session.history.clear()
                session.summary = ""
                session.conversation_state = {}
                try:
                    save_memory(
                        memory_path,
                        session.history,
                        session.summary,
                        conversation_state=session.conversation_state,
                    )
                except OSError as error:
                    print("内存记忆已清空，但文件更新失败，重启可能恢复旧记录。错误类型：", type(error).__name__)
                else:
                    print("已开始新会话，近期历史和摘要已清空；历史归档保留。")
                continue

            if not is_valid_message(message):
                print("消息去掉首尾空白后须为1到12000个字符，请调整后重新输入。")
                continue

            if len(session.history) >= MAX_HISTORY_TURNS * 2:
                try:
                    session.summary = await update_memory(
                        session.history,
                        session.summary,
                        client,
                        config["model"],
                        memory_archiver=memory_archiver,
                    )
                    save_memory(
                        memory_path,
                        session.history,
                        session.summary,
                        conversation_state=session.conversation_state,
                    )
                except Exception as error:
                    print("记忆维护失败。错误类型：", type(error).__name__)
                if len(session.history) >= MAX_HISTORY_TURNS * 2:
                    print(
                        f"历史摘要维护暂未恢复（已积压 {len(session.history) // 2} 轮），"
                        f"本轮将使用最近 {session.max_model_turns} 轮对话、已有摘要和业务状态继续为您回答。"
                    )

            started_at = perf_counter()
            result = await session.chat(message, skills)
            elapsed_ms = (perf_counter() - started_at) * 1000
            print(f"本轮处理耗时：{elapsed_ms:.0f} ms")
            if result is None:
                continue

            print("CampusCare：", result["content"])
            print("本轮执行状态：", result["status"])
            if result.get("escalated"):
                print("紧急预警/就医建议：本轮触发了紧急就医或危机援助提示。")
            if "routing_reason" in result:
                print("路由理由：", result["routing_reason"])
            if "routing_confidence" in result:
                print("路由置信度：", result["routing_confidence"])
            if result.get("partial_reason"):
                print("未完整完成的原因：", result["partial_reason"])
            if result.get("tools_used"):
                print("成功调用的工具：", "、".join(result["tools_used"]))
            for entry in result.get("tool_trace", []):
                print("工具调用明细：", json.dumps(entry, ensure_ascii=False))
            for agent_result in result.get("agent_results", [result]):
                instance = agent_result.get("agent_instance")
                if instance and instance != agent_result["agent_type"]:
                    print("执行实例：", instance)
                if "fallback_from" in agent_result:
                    print("角色回退：", agent_result["fallback_from"], "→", agent_result["agent_type"])
                if agent_result.get("fallback_reason"):
                    original_role = agent_result.get("fallback_from", agent_result["agent_type"])
                    print(f"回退原因（{original_role}）：", agent_result["fallback_reason"])
                if agent_result.get("fallback_error"):
                    print("通用角色回退也失败。错误类型：", agent_result["fallback_error"])
            if "composition_source" in result:
                print("回复整理方式：", result["composition_source"])
            if result.get("composition_error"):
                print("合成模型异常，已改用原文拼接。错误类型：", result["composition_error"])
            if result["status"] != "success":
                print("回复未完整完成，本轮不写入历史。")
                continue

            append_turn(session.history, message, result["content"])
            try:
                session.summary = await update_memory(
                    session.history,
                    session.summary,
                    client,
                    config["model"],
                    memory_archiver=memory_archiver,
                )
            except Exception as error:
                print("摘要或历史归档更新失败，保留原始历史和已有摘要。错误类型：", type(error).__name__)
                if len(session.history) > MAX_STORED_HISTORY_TURNS * 2:
                    del session.history[:-MAX_STORED_HISTORY_TURNS * 2]
            try:
                save_memory(
                    memory_path,
                    session.history,
                    session.summary,
                    conversation_state=session.conversation_state,
                )
            except OSError as error:
                print("本轮记忆仍在内存中，但写入文件失败。错误类型：", type(error).__name__)

            if profile_collection is not None:
                unprocessed_profile_messages.extend([
                    {"role": "user", "content": message},
                    {"role": "assistant", "content": result["content"]},
                ])
                del unprocessed_profile_messages[:-MAX_PROFILE_INPUT_MESSAGES]
                if has_profile_preference_signal(message):
                    pending_profile_flagged = True

                if profile_task is not None and not profile_task.done():
                    if has_explicit_profile_preference(message):
                        pending_profile_history = deepcopy(unprocessed_profile_messages)
                        unprocessed_profile_messages.clear()
                        pending_profile_flagged = False
                elif should_update_profile(message, last_profile_update):
                    pending_profile_history = deepcopy(unprocessed_profile_messages)
                    unprocessed_profile_messages.clear()
                    pending_profile_flagged = False
                    profile_task = asyncio.create_task(refresh_profile())
                else:
                    print("画像更新间隔未到，本轮复用已有画像。")
            print("当前历史：", session.history)
    finally:
        try:
            if profile_task is not None:
                await profile_task
            if profile_collection is not None and pending_profile_flagged and unprocessed_profile_messages:
                pending_profile_history = deepcopy(unprocessed_profile_messages)
                unprocessed_profile_messages.clear()
                pending_profile_flagged = False
                await refresh_profile()
        finally:
            await client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="运行 CampusCare 校园健康求助终端 Agent")
    parser.add_argument("--session", default="default", help="要打开的本地会话名，默认 default")
    parser.add_argument("--user", default=LOCAL_USER_ID, help="要打开的本地用户编号，默认 local-user")
    parser.add_argument("--symptom-model", "--technical-model", dest="symptom_model", action="append", help="增加一个症状评估角色使用的模型，可重复指定")
    args = parser.parse_args()
    asyncio.run(run_chat(args.session, user_id=args.user, symptom_models=args.symptom_model))
