"""CampusCare 应用服务层：统一管理资源生命周期、会话并发锁、多轮对话与运维能力。"""
from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
import logging
from pathlib import Path
import re
from time import monotonic, perf_counter
from typing import Any

from campuscare.auth.auth_store import (
    MemoryAuthTokenStore,
    RedisAuthTokenStore,
    create_user_store,
)
from campuscare.cache.redis_store import (
    LocalSessionLockManager,
    NoopRateLimiter,
    RateLimitExceededError,
    RedisJSONCache,
    RedisRateLimiter,
    RedisSessionCache,
    RedisSessionLockManager,
    create_redis_client,
    load_redis_config,
)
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
    update_memory,
)
from campuscare.memory.session_store import (
    LOCAL_USER_ID,
    SESSION_NAME_PATTERN,
    USER_ID_PATTERN,
    create_session_store,
    load_mysql_config,
    memory_path_for_session,
    validate_session_key,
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

logger = logging.getLogger(__name__)

MAX_HISTORY_TURNS = 60
MAX_STORED_HISTORY_TURNS = 200


def validate_message(message: str) -> str:
    """校验并返回去除首尾空白后的用户消息。"""
    cleaned = message.strip()
    if not (1 <= len(cleaned) <= 12000):
        raise ValueError("消息去掉首尾空白后须为1到12000个字符")
    return cleaned


@dataclass
class _SessionRuntime:
    session: AgentSession
    memory_collection: Any = None
    memory_archiver: Any = None
    memory_retriever: Any = None


@dataclass
class _UserProfileRuntime:
    last_profile_update: float | None = None
    profile_task: asyncio.Task | None = None
    pending_profile_history: list[dict] | None = None
    unprocessed_profile_messages: list[dict] = field(default_factory=list)
    pending_profile_flagged: bool = False


class CampusCareService:
    """面向 FastAPI 等长驻后端的 CampusCare 服务封装，提供按会话加锁的并发安全调用。"""

    def __init__(
        self,
        *,
        project_root: Path | None = None,
        client: Any = None,
        model: str | None = None,
        knowledge_client: Any = None,
        session_store: Any = None,
        mysql_config: dict[str, Any] | None = None,
        redis_client: Any = None,
        redis_config: dict[str, Any] | None = None,
        rate_limit_per_minute: int | None = None,
        symptom_models: list[str] | None = None,
        technical_models: list[str] | None = None,
        enable_knowledge: bool = True,
        enable_episodic_memory: bool = True,
        enable_user_profile: bool = True,
    ) -> None:
        self._custom_project_root = project_root is not None
        self.project_root = (
            Path(project_root) if project_root is not None else Path(__file__).resolve().parent.parent
        )
        self.memory_dir = self.project_root / "memory_data"
        self.knowledge_path = self.project_root / "knowledge"
        self.knowledge_store_path = self.project_root / "knowledge_data" / "chroma"
        self.skills_path = self.project_root / "skills"

        self._injected_client = client
        self._injected_model = model
        self._injected_knowledge_client = knowledge_client
        self._injected_session_store = session_store
        self._injected_mysql_config = mysql_config
        self._injected_redis_client = redis_client
        self._injected_redis_config = redis_config
        self._injected_rate_limit = rate_limit_per_minute
        merged_symptom_models = symptom_models if symptom_models is not None else technical_models
        self._symptom_models = [
            item.strip() for item in (merged_symptom_models or []) if item and item.strip()
        ]
        self._enable_knowledge = enable_knowledge
        self._enable_episodic_memory = enable_episodic_memory
        self._enable_user_profile = enable_user_profile

        self.client: Any = None
        self._owns_client: bool = False
        self.model: str = ""
        self.knowledge_client: Any = None
        self.profile_collection: Any = None
        self.session_store: Any = None
        self.user_store: Any = None
        self.token_store: RedisAuthTokenStore | MemoryAuthTokenStore = MemoryAuthTokenStore()
        self.redis_client: Any = None
        self._owns_redis_client: bool = False
        self.cache_backend: str = "memory"
        self.session_cache: RedisSessionCache | None = None
        self.lock_manager: LocalSessionLockManager | RedisSessionLockManager = LocalSessionLockManager()
        self.rate_limiter: NoopRateLimiter | RedisRateLimiter = NoopRateLimiter()
        self.skills: list[dict] = []
        self.orchestrator: AgentOrchestrator | None = None
        self.knowledge_chunks_count: int = 0
        self._started: bool = False

        self._sessions: dict[tuple[str, str], _SessionRuntime] = {}
        self._user_profiles: dict[str, _UserProfileRuntime] = {}
        self._knowledge_reload_lock = asyncio.Lock()

    @property
    def is_started(self) -> bool:
        return self._started

    def _require_started(self) -> AgentOrchestrator:
        if not self._started or self.orchestrator is None:
            raise RuntimeError("CampusCareService 尚未初始化，请先调用 startup()")
        return self.orchestrator

    def _get_profile_runtime(self, user_id: str) -> _UserProfileRuntime:
        runtime = self._user_profiles.get(user_id)
        if runtime is None:
            runtime = _UserProfileRuntime()
            self._user_profiles[user_id] = runtime
        return runtime

    async def startup(self) -> None:
        """初始化模型客户端、知识库、画像集合、技能与总编排器。"""
        if self._started:
            return

        if self._injected_client is not None:
            self.client = self._injected_client
            self._owns_client = False
            self.model = self._injected_model or "mock-model"
        else:
            config = load_model_config()
            self.client = create_model_client(config)
            self._owns_client = True
            self.model = self._injected_model or config["model"]

        mysql_cfg = self._injected_mysql_config
        env_path = (self.project_root / ".env") if self._custom_project_root else None
        if mysql_cfg is None:
            mysql_cfg = load_mysql_config(env_path=env_path)

        if self._injected_session_store is not None:
            self.session_store = self._injected_session_store
        else:
            self.session_store = create_session_store(
                memory_dir=self.memory_dir,
                mysql_config=mysql_cfg,
            )
        await asyncio.to_thread(self.session_store.init_schema)

        self.user_store = create_user_store(
            memory_dir=self.memory_dir,
            mysql_config=mysql_cfg if self._injected_session_store is None else None,
        )
        await asyncio.to_thread(self.user_store.init_schema)

        redis_cfg = self._injected_redis_config
        if self._injected_redis_client is not None:
            self.redis_client = self._injected_redis_client
            self._owns_redis_client = False
        else:
            if redis_cfg is None:
                redis_cfg = load_redis_config(env_path=env_path)
            if redis_cfg is not None:
                self.redis_client = create_redis_client(redis_cfg)
                self._owns_redis_client = True
                await asyncio.to_thread(self.redis_client.ping)

        if self.redis_client is not None:
            self.cache_backend = "redis"
            self.session_cache = RedisSessionCache(self.redis_client)
            self.lock_manager = RedisSessionLockManager(self.redis_client)
            self.token_store = RedisAuthTokenStore(self.redis_client)
            limit = (
                self._injected_rate_limit
                if self._injected_rate_limit is not None
                else (redis_cfg.get("rate_limit_per_minute", 30) if redis_cfg else 30)
            )
            self.rate_limiter = RedisRateLimiter(self.redis_client, limit_per_minute=limit)
        else:
            self.cache_backend = "memory"
            self.session_cache = None
            self.lock_manager = LocalSessionLockManager()
            self.token_store = MemoryAuthTokenStore()
            self.rate_limiter = NoopRateLimiter()

        if self._injected_knowledge_client is not None:
            self.knowledge_client = self._injected_knowledge_client
        elif self._enable_knowledge or self._enable_episodic_memory or self._enable_user_profile:
            self.knowledge_client = create_knowledge_client(self.knowledge_store_path)

        knowledge_retriever = None
        if self._enable_knowledge and self.knowledge_client is not None and self.knowledge_path.exists():
            documents = load_knowledge_documents(self.knowledge_path)
            chunks = split_knowledge_documents(documents)
            self.knowledge_chunks_count = len(chunks)
            if chunks:
                collection = await asyncio.to_thread(
                    import_knowledge_chunks, self.knowledge_client, chunks
                )
                knowledge_retriever = partial(query_knowledge_collection, collection)

        if self._enable_user_profile and self.knowledge_client is not None:
            try:
                self.profile_collection = await asyncio.to_thread(
                    create_profile_collection, self.knowledge_client
                )
            except Exception as error:
                logger.warning("用户画像集合初始化失败: %s", type(error).__name__)
                self.profile_collection = None

        if self.skills_path.exists():
            try:
                self.skills = load_skills(self.skills_path)
            except OSError as error:
                logger.warning("技能目录加载失败: %s", type(error).__name__)
                self.skills = []
        else:
            self.skills = []

        self.orchestrator = AgentOrchestrator(
            self.client,
            self.model,
            knowledge_retriever=knowledge_retriever,
            agent_models={"symptom": self._symptom_models},
        )
        if self.redis_client is not None:
            self.orchestrator.intent_cache = RedisJSONCache(
                self.redis_client, prefix="campuscare:intent:", default_ttl_seconds=300
            )
            self.orchestrator.knowledge_cache = RedisJSONCache(
                self.redis_client, prefix="campuscare:knowledge:", default_ttl_seconds=600
            )
        self._started = True

    async def shutdown(self) -> None:
        """等待未完成的异步画像任务并释放底层模型客户端资源。"""
        if not self._started:
            return

        try:
            for user_id, profile_rt in list(self._user_profiles.items()):
                if profile_rt.profile_task is not None:
                    await profile_rt.profile_task
                if (
                    self.profile_collection is not None
                    and profile_rt.pending_profile_flagged
                    and profile_rt.unprocessed_profile_messages
                ):
                    profile_rt.pending_profile_history = deepcopy(
                        profile_rt.unprocessed_profile_messages
                    )
                    profile_rt.unprocessed_profile_messages.clear()
                    profile_rt.pending_profile_flagged = False
                    await self._refresh_user_profile(user_id)
        finally:
            if self._owns_client and self.client is not None:
                await self.client.close()
            if self._owns_redis_client and self.redis_client is not None:
                try:
                    await asyncio.to_thread(self.redis_client.close)
                except Exception:
                    pass
                self.redis_client = None
            self._sessions.clear()
            self._started = False

    def health(self) -> dict[str, Any]:
        """返回服务健康与资源就绪状态。"""
        return {
            "status": "ok" if self._started else "starting",
            "started": self._started,
            "model": self.model,
            "storage_backend": getattr(self.session_store, "backend_name", "uninitialized"),
            "cache_backend": self.cache_backend,
            "skills_count": len(self.skills),
            "knowledge_ready": bool(self.orchestrator and self.orchestrator.knowledge_retriever is not None),
            "knowledge_chunks": self.knowledge_chunks_count,
            "profile_ready": self.profile_collection is not None,
            "active_sessions": len(self._sessions),
        }

    async def _load_session_memory(self, user_id: str, session_name: str) -> dict[str, Any]:
        """Cache-Aside 读取会话：开启 Redis 时先查 Redis，未命中再查 MySQL/JSON 并回填 Redis。"""
        if self.session_cache is not None:
            cached = await asyncio.to_thread(self.session_cache.get, user_id, session_name)
            if cached is not None:
                return cached
        memory = await asyncio.to_thread(self.session_store.load, user_id, session_name)
        if self.session_cache is not None:
            await asyncio.to_thread(
                self.session_cache.set,
                user_id,
                session_name,
                memory["history"],
                memory["summary"],
                conversation_state=memory.get("conversation_state"),
            )
        return memory

    async def _save_session_memory(
        self,
        user_id: str,
        session_name: str,
        history: list[dict[str, str]],
        summary: str,
        *,
        conversation_state: dict[str, Any] | None = None,
    ) -> None:
        """先落盘 MySQL/JSON（真相源），成功后再同步刷新 Redis 缓存。"""
        await asyncio.to_thread(
            self.session_store.save,
            user_id,
            session_name,
            history,
            summary,
            conversation_state=conversation_state,
        )
        if self.session_cache is not None:
            await asyncio.to_thread(
                self.session_cache.set,
                user_id,
                session_name,
                history,
                summary,
                conversation_state=conversation_state,
            )

    async def _get_or_load_session(self, user_id: str, session_name: str) -> _SessionRuntime:
        orchestrator = self._require_started()
        key = (user_id, session_name)
        runtime = self._sessions.get(key)
        if runtime is not None:
            # 开启 Redis 共享缓存时，每次进锁同步最新 Redis/MySQL 状态，保证多实例部署不读到旧内存
            if self.session_cache is not None:
                latest = await self._load_session_memory(user_id, session_name)
                runtime.session.history = latest["history"]
                runtime.session.summary = latest["summary"]
                runtime.session.conversation_state = deepcopy(latest.get("conversation_state") or {})
            return runtime

        memory = await self._load_session_memory(user_id, session_name)

        memory_collection = None
        memory_archiver = None
        memory_retriever = None
        if self._enable_episodic_memory and self.knowledge_client is not None:
            try:
                memory_collection = await asyncio.to_thread(
                    create_memory_collection, self.knowledge_client, user_id
                )
                memory_archiver = partial(
                    store_memory_episode, memory_collection, session_name=session_name
                )
                memory_retriever = partial(
                    search_memory_episodes, memory_collection, session_name=session_name
                )
            except Exception as error:
                logger.warning("历史归档初始化失败(%s): %s", user_id, type(error).__name__)

        profile: dict[str, Any] = {}
        if self.profile_collection is not None:
            try:
                profile = await asyncio.to_thread(
                    load_user_profile, self.profile_collection, user_id
                )
            except Exception as error:
                logger.warning("用户画像读取失败(%s): %s", user_id, type(error).__name__)

        session = AgentSession(
            orchestrator,
            memory["history"],
            memory["summary"],
            memory_retriever=memory_retriever,
            user_profile=profile,
            conversation_state=memory.get("conversation_state"),
        )
        runtime = _SessionRuntime(
            session=session,
            memory_collection=memory_collection,
            memory_archiver=memory_archiver,
            memory_retriever=memory_retriever,
        )
        self._sessions[key] = runtime
        return runtime

    async def _refresh_user_profile(self, user_id: str) -> None:
        if self.profile_collection is None:
            return
        profile_rt = self._get_profile_runtime(user_id)
        while profile_rt.pending_profile_history is not None:
            history_snapshot = profile_rt.pending_profile_history
            profile_rt.pending_profile_history = None
            try:
                updated_profile = await update_user_profile(
                    self.profile_collection,
                    user_id,
                    history_snapshot,
                    self.client,
                    self.model,
                )
                profile_rt.last_profile_update = monotonic()
                for (sess_user, _), sess_rt in self._sessions.items():
                    if sess_user == user_id:
                        sess_rt.session.user_profile = deepcopy(updated_profile)
            except Exception as error:
                logger.warning("用户画像更新失败(%s): %s", user_id, type(error).__name__)
                profile_rt.unprocessed_profile_messages[:0] = history_snapshot
                del profile_rt.unprocessed_profile_messages[:-MAX_PROFILE_INPUT_MESSAGES]

    def _schedule_profile_update(self, user_id: str, message: str, reply_content: str) -> None:
        if self.profile_collection is None:
            return
        profile_rt = self._get_profile_runtime(user_id)
        profile_rt.unprocessed_profile_messages.extend([
            {"role": "user", "content": message},
            {"role": "assistant", "content": reply_content},
        ])
        del profile_rt.unprocessed_profile_messages[:-MAX_PROFILE_INPUT_MESSAGES]
        if has_profile_preference_signal(message):
            profile_rt.pending_profile_flagged = True

        if profile_rt.profile_task is not None and not profile_rt.profile_task.done():
            if has_explicit_profile_preference(message):
                profile_rt.pending_profile_history = deepcopy(
                    profile_rt.unprocessed_profile_messages
                )
                profile_rt.unprocessed_profile_messages.clear()
                profile_rt.pending_profile_flagged = False
        elif should_update_profile(message, profile_rt.last_profile_update):
            profile_rt.pending_profile_history = deepcopy(
                profile_rt.unprocessed_profile_messages
            )
            profile_rt.unprocessed_profile_messages.clear()
            profile_rt.pending_profile_flagged = False
            profile_rt.profile_task = asyncio.create_task(self._refresh_user_profile(user_id))

    async def chat(
        self,
        message: str,
        *,
        user_id: str = LOCAL_USER_ID,
        session_name: str = "default",
    ) -> dict[str, Any]:
        """按 (user_id, session_name) 加锁执行单轮对话并维护持久化记忆。"""
        self._require_started()
        cleaned_message = validate_message(message)
        norm_user, norm_session = validate_session_key(user_id, session_name)
        await asyncio.to_thread(self.rate_limiter.check, norm_user)

        async with self.lock_manager.acquire(norm_user, norm_session):
            runtime = await self._get_or_load_session(norm_user, norm_session)
            session = runtime.session

            if len(session.history) >= MAX_HISTORY_TURNS * 2:
                try:
                    session.summary = await update_memory(
                        session.history,
                        session.summary,
                        self.client,
                        self.model,
                        memory_archiver=runtime.memory_archiver,
                    )
                    await self._save_session_memory(
                        norm_user,
                        norm_session,
                        session.history,
                        session.summary,
                        conversation_state=session.conversation_state,
                    )
                except Exception as error:
                    logger.warning("超长历史预压缩失败(%s/%s): %s", norm_user, norm_session, type(error).__name__)

            started_at = perf_counter()
            result = await session.chat(cleaned_message, self.skills)
            elapsed_ms = round((perf_counter() - started_at) * 1000, 1)

            if result is None:
                return {
                    "status": "failed",
                    "content": "本轮处理失败，请稍后重试。",
                    "user_id": norm_user,
                    "session_name": norm_session,
                    "elapsed_ms": elapsed_ms,
                    "history_turns": len(session.history) // 2,
                }

            if result.get("status") == "success":
                append_turn(session.history, cleaned_message, result["content"])
                try:
                    session.summary = await update_memory(
                        session.history,
                        session.summary,
                        self.client,
                        self.model,
                        memory_archiver=runtime.memory_archiver,
                    )
                except Exception as error:
                    logger.warning("摘要或历史归档更新失败(%s/%s): %s", norm_user, norm_session, type(error).__name__)
                    if len(session.history) > MAX_STORED_HISTORY_TURNS * 2:
                        del session.history[:-MAX_STORED_HISTORY_TURNS * 2]

                try:
                    await self._save_session_memory(
                        norm_user,
                        norm_session,
                        session.history,
                        session.summary,
                        conversation_state=session.conversation_state,
                    )
                except Exception as error:
                    logger.warning("记忆落盘失败(%s/%s): %s", norm_user, norm_session, type(error).__name__)

                self._schedule_profile_update(norm_user, cleaned_message, result["content"])

            return {
                "status": result.get("status", "failed"),
                "content": result.get("content", ""),
                "user_id": norm_user,
                "session_name": norm_session,
                "intent": result.get("intent"),
                "entities": result.get("entities", {}),
                "primary_agent": result.get("primary_agent"),
                "supporting_agents": result.get("supporting_agents", []),
                "routing_reason": result.get("routing_reason"),
                "routing_confidence": result.get("routing_confidence"),
                "escalated": bool(result.get("escalated", False)),
                "partial_reason": result.get("partial_reason"),
                "tools_used": result.get("tools_used", []),
                "tool_trace": result.get("tool_trace", []),
                "citations": result.get("citations", []),
                "removed_invalid_citations": result.get("removed_invalid_citations", []),
                "composition_source": result.get("composition_source"),
                "elapsed_ms": elapsed_ms,
                "history_turns": len(session.history) // 2,
            }

    async def chat_stream(
        self,
        message: str,
        *,
        user_id: str = LOCAL_USER_ID,
        session_name: str = "default",
        chunk_size: int = 8,
        chunk_delay_seconds: float = 0.02,
    ):
        """流式对话生成器：依次产出 status（阶段进度）、delta（正文分片）与 done（完整元信息）。"""
        self._require_started()
        cleaned_message = validate_message(message)
        norm_user, norm_session = validate_session_key(user_id, session_name)

        yield {"event": "status", "data": {"stage": "routing", "message": "正在识别意图并调度角色与知识库..."}}

        result = await self.chat(
            cleaned_message,
            user_id=norm_user,
            session_name=norm_session,
        )

        yield {
            "event": "status",
            "data": {
                "stage": "streaming",
                "message": "正在输出回复...",
                "primary_agent": result.get("primary_agent"),
                "intent": result.get("intent"),
            },
        }

        content = result.get("content", "")
        step = max(1, int(chunk_size))
        for start in range(0, len(content), step):
            yield {"event": "delta", "data": {"content": content[start : start + step]}}
            if chunk_delay_seconds > 0:
                await asyncio.sleep(chunk_delay_seconds)

        yield {"event": "done", "data": result}

    async def register_user(self, username: str, password: str) -> dict[str, Any]:
        """注册新用户并自动签发登录态 Token。"""
        self._require_started()
        user_id = await asyncio.to_thread(self.user_store.create_user, username, password)
        token = await asyncio.to_thread(self.token_store.issue_token, user_id)
        return {"status": "ok", "user_id": user_id, "token": token}

    async def login_user(self, username: str, password: str) -> dict[str, Any]:
        """校验用户名和密码，成功后签发登录态 Token。"""
        self._require_started()
        user_id = await asyncio.to_thread(self.user_store.authenticate, username, password)
        if user_id is None:
            raise PermissionError("用户名或密码错误")
        token = await asyncio.to_thread(self.token_store.issue_token, user_id)
        return {"status": "ok", "user_id": user_id, "token": token}

    async def get_user_by_token(self, token: str | None) -> str | None:
        """根据 Token 从 Redis/内存查询当前登录的 user_id。"""
        self._require_started()
        if not token:
            return None
        return await asyncio.to_thread(self.token_store.get_user_id, token)

    async def logout_user(self, token: str | None) -> dict[str, Any]:
        """注销登录态 Token，使其立刻失效。"""
        self._require_started()
        if token:
            await asyncio.to_thread(self.token_store.revoke_token, token)
        return {"status": "ok", "message": "已退出登录"}

    async def list_user_sessions(self, user_id: str) -> dict[str, Any]:
        """列出指定用户的全部历史会话列表（按最近更新时间倒序）。"""
        self._require_started()
        norm_user, _ = validate_session_key(user_id, "default")
        sessions = await asyncio.to_thread(self.session_store.list_sessions, norm_user)
        return {"user_id": norm_user, "count": len(sessions), "sessions": sessions}

    async def get_session_history(
        self, *, user_id: str = LOCAL_USER_ID, session_name: str = "default"
    ) -> dict[str, Any]:
        """读取指定会话当前的近期历史、摘要与业务状态（供前端切换/刷新会话时回显）。"""
        self._require_started()
        norm_user, norm_session = validate_session_key(user_id, session_name)
        async with self.lock_manager.acquire(norm_user, norm_session):
            memory = await self._load_session_memory(norm_user, norm_session)
            return {
                "user_id": norm_user,
                "session_name": norm_session,
                "history": memory["history"],
                "summary": memory["summary"],
                "conversation_state": memory.get("conversation_state", {}),
                "history_turns": len(memory["history"]) // 2,
            }

    async def reset_session(
        self, *, user_id: str = LOCAL_USER_ID, session_name: str = "default"
    ) -> dict[str, Any]:
        """清空指定会话的近期历史、摘要与业务状态（保留跨会话归档）。"""
        self._require_started()
        norm_user, norm_session = validate_session_key(user_id, session_name)

        async with self.lock_manager.acquire(norm_user, norm_session):
            key = (norm_user, norm_session)
            runtime = self._sessions.get(key)
            if runtime is not None:
                runtime.session.history.clear()
                runtime.session.summary = ""
                runtime.session.conversation_state = {}
            await asyncio.to_thread(self.session_store.reset, norm_user, norm_session)
            if self.session_cache is not None:
                await asyncio.to_thread(self.session_cache.delete, norm_user, norm_session)
            return {
                "status": "ok",
                "user_id": norm_user,
                "session_name": norm_session,
                "message": "已清空近期历史、摘要和业务状态；历史归档保留。",
            }

    async def get_profile(self, user_id: str = LOCAL_USER_ID) -> dict[str, Any]:
        """读取指定用户的持久化画像。"""
        self._require_started()
        norm_user, _ = validate_session_key(user_id, "default")
        if self.profile_collection is None:
            return {"user_id": norm_user, "enabled": False, "profile": {}}
        profile = await asyncio.to_thread(load_user_profile, self.profile_collection, norm_user)
        return {"user_id": norm_user, "enabled": True, "profile": profile}

    async def clear_profile(self, user_id: str = LOCAL_USER_ID) -> dict[str, Any]:
        """清空指定用户的持久化画像及内存状态。"""
        self._require_started()
        norm_user, _ = validate_session_key(user_id, "default")
        if self.profile_collection is None:
            return {"status": "skipped", "user_id": norm_user, "message": "用户画像功能未初始化"}

        profile_rt = self._get_profile_runtime(norm_user)
        if profile_rt.profile_task is not None:
            await profile_rt.profile_task
        await asyncio.to_thread(clear_user_profile, self.profile_collection, norm_user)
        profile_rt.unprocessed_profile_messages.clear()
        profile_rt.pending_profile_flagged = False
        profile_rt.last_profile_update = monotonic()
        for (sess_user, _), sess_rt in self._sessions.items():
            if sess_user == norm_user:
                sess_rt.session.user_profile = {}
        return {"status": "ok", "user_id": norm_user, "message": "用户画像已清空"}

    async def clear_episodes(self, user_id: str = LOCAL_USER_ID) -> dict[str, Any]:
        """清空指定用户的跨会话历史归档。"""
        self._require_started()
        norm_user, _ = validate_session_key(user_id, "default")
        if not self._enable_episodic_memory or self.knowledge_client is None:
            return {"status": "skipped", "user_id": norm_user, "message": "历史归档功能未初始化"}

        memory_collection = await asyncio.to_thread(
            create_memory_collection, self.knowledge_client, norm_user
        )
        await asyncio.to_thread(clear_memory_episodes, memory_collection)
        return {"status": "ok", "user_id": norm_user, "message": "跨会话历史归档已清空"}

    def list_skills(self) -> list[dict[str, Any]]:
        """返回当前已加载技能的摘要列表。"""
        self._require_started()
        return [
            {
                "name": skill["name"],
                "enabled": skill["enabled"],
                "agents": skill["agents"],
                "keywords": skill["keywords"],
            }
            for skill in self.skills
        ]

    async def reload_skills(self) -> dict[str, Any]:
        """热重载技能目录。"""
        self._require_started()
        skills = await asyncio.to_thread(load_skills, self.skills_path)
        self.skills = skills
        return {"status": "ok", "skills_count": len(skills)}

    async def reload_knowledge(self) -> dict[str, Any]:
        """重新加载知识库文档并清空检索缓存。"""
        orchestrator = self._require_started()
        if not self._enable_knowledge or self.knowledge_client is None:
            return {"status": "skipped", "chunks_count": 0, "message": "知识库功能未启用"}

        async with self._knowledge_reload_lock:
            documents = await asyncio.to_thread(load_knowledge_documents, self.knowledge_path)
            chunks = split_knowledge_documents(documents)
            await asyncio.to_thread(orchestrator.knowledge_cache.clear)
            if chunks:
                collection = await asyncio.to_thread(
                    import_knowledge_chunks, self.knowledge_client, chunks
                )
                orchestrator.knowledge_retriever = partial(query_knowledge_collection, collection)
            else:
                orchestrator.knowledge_retriever = None
            await asyncio.to_thread(orchestrator.knowledge_cache.clear)
            self.knowledge_chunks_count = len(chunks)
            return {"status": "ok", "chunks_count": len(chunks)}

    def get_stats(self) -> dict[str, Any]:
        """返回 Agent 执行健康度与工具调用统计。"""
        orchestrator = self._require_started()
        agents_summary: dict[str, Any] = {}
        for role, stats in orchestrator.agent_stats.items():
            total = stats["total"]
            success_rate = stats["success"] / total if total else 0.0
            average_ms = stats["total_ms"] / total if total else 0.0
            health_score = calculate_agent_health_score(orchestrator.agent_stats, role)
            recent = get_recent_agent_stats(orchestrator.agent_stats, role)
            recovery_status = (
                get_agent_recovery_status(orchestrator.agent_stats, role)
                if role.split(":", 1)[0] in ("symptom", "medication", "clinic")
                else "未启用冷却机制"
            )
            agents_summary[role] = {
                "total": total,
                "success": stats["success"],
                "partial": stats["partial"],
                "failed": stats["failed"],
                "success_rate": round(success_rate, 4),
                "average_ms": round(average_ms, 1),
                "health_score": round(health_score, 3),
                "recent": recent,
                "recovery_status": recovery_status,
            }

        tools_summary: dict[str, Any] = {}
        for tool_name, stats in orchestrator.tool_stats.items():
            total = stats["total"]
            average_ms = stats["total_ms"] / total if total else 0.0
            tools_summary[tool_name] = {
                "total": total,
                "failed": stats["failed"],
                "execution_failed": stats["execution_failed"],
                "average_ms": round(average_ms, 1),
            }

        return {"agents": agents_summary, "tools": tools_summary}
