"""Redis 缓存、分布式会话锁与限流封装（支持 .env 双模式切换，未配置时平滑回退本地内存）。"""
from __future__ import annotations

import asyncio
from collections.abc import Iterator, MutableMapping
from contextlib import asynccontextmanager
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import time
from typing import Any
from uuid import uuid4

from dotenv import dotenv_values, load_dotenv

from campuscare import PROJECT_ROOT

logger = logging.getLogger(__name__)

# 安全释放锁的 Lua 脚本：只有当锁里存的 token 等于当前请求自己的 token 时才删除，防止误删别人刚抢到的锁
_RELEASE_LOCK_LUA = """
if redis.call("get", KEYS[1]) == ARGV[1] then
    return redis.call("del", KEYS[1])
else
    return 0
end
"""

# 原子计数 + 首次设置过期时间的限流 Lua 脚本
_RATE_LIMIT_LUA = """
local current = redis.call("incr", KEYS[1])
if current == 1 then
    redis.call("expire", KEYS[1], tonumber(ARGV[1]))
end
local ttl = redis.call("ttl", KEYS[1])
return {current, ttl}
"""


class RateLimitExceededError(Exception):
    """用户请求频率超过限流阈值时抛出。"""

    def __init__(self, user_id: str, limit: int, retry_after_seconds: int = 60) -> None:
        self.user_id = user_id
        self.limit = limit
        self.retry_after_seconds = max(1, int(retry_after_seconds))
        super().__init__(
            f"用户 {user_id} 请求过于频繁（每分钟上限 {limit} 次），请 {self.retry_after_seconds} 秒后再试"
        )


def load_redis_config(env_path: str | Path | None = None) -> dict[str, Any] | None:
    """读取 Redis 配置；未填写 REDIS_HOST 时返回 None（自动回退本地内存模式）。"""
    if env_path is not None:
        target_env = Path(env_path)
        values = dotenv_values(target_env) if target_env.exists() else {}
        get_val = lambda key, default="": (values.get(key) or default)
    else:
        target_env = PROJECT_ROOT / ".env"
        if target_env.exists():
            load_dotenv(target_env, override=False)
        get_val = lambda key, default="": os.getenv(key, default)

    host = str(get_val("REDIS_HOST", "")).strip()
    if not host:
        return None

    port_raw = str(get_val("REDIS_PORT", "6379")).strip() or "6379"
    db_raw = str(get_val("REDIS_DB", "0")).strip() or "0"
    rate_raw = str(get_val("RATE_LIMIT_PER_MINUTE", "30")).strip() or "30"
    try:
        port = int(port_raw)
        db = int(db_raw)
        rate_limit = int(rate_raw)
    except ValueError as error:
        raise ValueError("REDIS_PORT、REDIS_DB 和 RATE_LIMIT_PER_MINUTE 必须是整数") from error

    password = str(get_val("REDIS_PASSWORD", "")) or None
    return {
        "host": host,
        "port": port,
        "db": db,
        "password": password,
        "rate_limit_per_minute": max(0, rate_limit),
    }


def create_redis_client(config: dict[str, Any]):
    """创建同步 Redis 客户端（配合线程池或轻量缓存读写使用，启用连接池与短超时防卡死）。"""
    import redis

    return redis.Redis(
        host=config["host"],
        port=int(config.get("port", 6379)),
        db=int(config.get("db", 0)),
        password=config.get("password"),
        decode_responses=True,
        socket_connect_timeout=2.0,
        socket_timeout=2.0,
    )


class RedisJSONCache(MutableMapping):
    """兼容 dict 接口的 Redis JSON 缓存，可直接替代 intent_cache 和 knowledge_cache。

    自动将内部进程单调时钟 expires_at 转为 Redis 原生 TTL，支持跨进程/重启共享，
    并在 Redis 短暂不可用时静默降级为未命中，不拖垮主对话流程。
    """

    def __init__(
        self,
        redis_client: Any,
        *,
        prefix: str,
        default_ttl_seconds: int = 300,
    ) -> None:
        self._redis = redis_client
        self._prefix = prefix if prefix.endswith(":") else f"{prefix}:"
        self._default_ttl = max(1, int(default_ttl_seconds))

    def _encode_key(self, key: Any) -> str:
        if isinstance(key, str) and len(key) <= 128 and " " not in key:
            suffix = key
        else:
            raw = json.dumps(key, ensure_ascii=False, sort_keys=True, default=str)
            suffix = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return f"{self._prefix}{suffix}"

    def _prepare_value_and_ttl(self, value: Any) -> tuple[str, int]:
        ttl = self._default_ttl
        payload = value
        if isinstance(value, dict) and isinstance(value.get("expires_at"), (int, float)):
            remaining = value["expires_at"] - time.monotonic()
            ttl = max(1, int(math.ceil(remaining))) if remaining > 0 else 1
            payload = {k: v for k, v in value.items() if k != "expires_at"}
            payload["_managed_ttl"] = True
        return json.dumps(payload, ensure_ascii=False), ttl

    def _restore_value(self, raw: str, redis_key: str) -> Any:
        data = json.loads(raw)
        if isinstance(data, dict) and data.pop("_managed_ttl", False):
            try:
                remaining = self._redis.ttl(redis_key)
                if not isinstance(remaining, (int, float)) or remaining <= 0:
                    remaining = self._default_ttl
            except Exception:
                remaining = self._default_ttl
            data["expires_at"] = time.monotonic() + remaining
        return data

    def __getitem__(self, key: Any) -> Any:
        redis_key = self._encode_key(key)
        try:
            raw = self._redis.get(redis_key)
        except Exception as error:
            logger.warning("Redis 缓存读取降级(%s): %s", self._prefix, type(error).__name__)
            raise KeyError(key) from error
        if raw is None:
            raise KeyError(key)
        return self._restore_value(raw, redis_key)

    def get(self, key: Any, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def __setitem__(self, key: Any, value: Any) -> None:
        redis_key = self._encode_key(key)
        encoded, ttl = self._prepare_value_and_ttl(value)
        try:
            self._redis.set(redis_key, encoded, ex=ttl)
        except Exception as error:
            logger.warning("Redis 缓存写入降级(%s): %s", self._prefix, type(error).__name__)

    def __delitem__(self, key: Any) -> None:
        redis_key = self._encode_key(key)
        try:
            self._redis.delete(redis_key)
        except Exception as error:
            logger.warning("Redis 缓存删除降级(%s): %s", self._prefix, type(error).__name__)

    def __contains__(self, key: object) -> bool:
        redis_key = self._encode_key(key)
        try:
            return bool(self._redis.exists(redis_key))
        except Exception:
            return False

    def __iter__(self) -> Iterator[str]:
        try:
            for full_key in self._redis.scan_iter(match=f"{self._prefix}*"):
                yield full_key[len(self._prefix):]
        except Exception:
            return

    def __len__(self) -> int:
        # 容量淘汰由 Redis TTL 接管，返回 0 避免上层触发全量扫描式内存淘汰
        return 0

    def clear(self) -> None:
        """按前缀批量清理当前命名空间下的所有 Redis 缓存键。"""
        try:
            keys = list(self._redis.scan_iter(match=f"{self._prefix}*"))
            if keys:
                self._redis.delete(*keys)
        except Exception as error:
            logger.warning("Redis 缓存清空降级(%s): %s", self._prefix, type(error).__name__)


class RedisSessionCache:
    """活跃会话的 Redis 旁路缓存（Cache-Aside），与 MySQL/JSON 持久化层同步。"""

    def __init__(
        self,
        redis_client: Any,
        *,
        prefix: str = "campuscare:session:",
        ttl_seconds: int = 1800,
    ) -> None:
        self._redis = redis_client
        self._prefix = prefix
        self._ttl = max(60, int(ttl_seconds))

    def _key(self, user_id: str, session_name: str) -> str:
        return f"{self._prefix}{user_id}:{session_name}"

    def get(self, user_id: str, session_name: str) -> dict[str, Any] | None:
        """命中时返回缓存会话并续期 TTL；未命中或异常返回 None（交由上层回查 MySQL）。"""
        key = self._key(user_id, session_name)
        try:
            raw = self._redis.get(key)
            if raw is None:
                return None
            self._redis.expire(key, self._ttl)
            data = json.loads(raw)
            if isinstance(data, dict) and isinstance(data.get("history"), list):
                return {
                    "history": data["history"],
                    "summary": data.get("summary", ""),
                    "conversation_state": data.get("conversation_state", {}),
                }
        except Exception as error:
            logger.warning("Redis 会话缓存读取失败(%s/%s): %s", user_id, session_name, type(error).__name__)
        return None

    def set(
        self,
        user_id: str,
        session_name: str,
        history: list[dict[str, str]],
        summary: str,
        *,
        conversation_state: dict[str, Any] | None = None,
    ) -> None:
        """在 MySQL 写入成功后同步刷新 Redis 会话缓存。"""
        key = self._key(user_id, session_name)
        payload = json.dumps(
            {
                "history": history,
                "summary": summary,
                "conversation_state": conversation_state or {},
            },
            ensure_ascii=False,
        )
        try:
            self._redis.set(key, payload, ex=self._ttl)
        except Exception as error:
            logger.warning("Redis 会话缓存写入失败(%s/%s): %s", user_id, session_name, type(error).__name__)

    def delete(self, user_id: str, session_name: str) -> None:
        """重置或失效会话时删除 Redis 缓存，避免读到旧数据。"""
        key = self._key(user_id, session_name)
        try:
            self._redis.delete(key)
        except Exception as error:
            logger.warning("Redis 会话缓存删除失败(%s/%s): %s", user_id, session_name, type(error).__name__)


class RedisSessionLockManager:
    """基于 Redis SET NX EX + Lua 安全释放的分布式会话锁管理器。"""

    def __init__(
        self,
        redis_client: Any,
        *,
        prefix: str = "campuscare:lock:",
        ttl_seconds: int = 30,
        acquire_timeout_seconds: float = 30.0,
        retry_interval_seconds: float = 0.05,
    ) -> None:
        self._redis = redis_client
        self._prefix = prefix
        self._ttl = max(5, int(ttl_seconds))
        self._acquire_timeout = max(1.0, float(acquire_timeout_seconds))
        self._retry_interval = max(0.01, float(retry_interval_seconds))

    def _try_acquire(self, key: str, token: str) -> bool:
        return bool(self._redis.set(key, token, nx=True, ex=self._ttl))

    def _release(self, key: str, token: str) -> None:
        try:
            self._redis.eval(_RELEASE_LOCK_LUA, 1, key, token)
        except Exception as error:
            logger.warning("Redis 分布式锁释放失败(%s): %s", key, type(error).__name__)

    @asynccontextmanager
    async def acquire(self, user_id: str, session_name: str):
        key = f"{self._prefix}{user_id}:{session_name}"
        token = uuid4().hex
        deadline = time.monotonic() + self._acquire_timeout
        acquired = False
        while time.monotonic() < deadline:
            if await asyncio.to_thread(self._try_acquire, key, token):
                acquired = True
                break
            await asyncio.sleep(self._retry_interval)

        if not acquired:
            raise TimeoutError(f"获取会话锁超时({user_id}/{session_name})，请稍后重试")

        try:
            yield
        finally:
            await asyncio.to_thread(self._release, key, token)


class LocalSessionLockManager:
    """本地单机 asyncio.Lock 会话锁管理器（未启用 Redis 时的默认实现）。"""

    def __init__(self) -> None:
        self._locks: dict[tuple[str, str], asyncio.Lock] = {}

    @asynccontextmanager
    async def acquire(self, user_id: str, session_name: str):
        key = (user_id, session_name)
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        async with lock:
            yield


class RedisRateLimiter:
    """基于 Redis 原子计数器（INCR + EXPIRE）的用户级聊天限流器。"""

    def __init__(
        self,
        redis_client: Any,
        *,
        limit_per_minute: int = 30,
        window_seconds: int = 60,
        prefix: str = "campuscare:ratelimit:",
    ) -> None:
        self._redis = redis_client
        self._limit = max(0, int(limit_per_minute))
        self._window = max(1, int(window_seconds))
        self._prefix = prefix

    def check(self, user_id: str) -> None:
        """检查是否超限；超限时抛出 RateLimitExceededError；Redis 异常时放行不阻断业务。"""
        if self._limit <= 0:
            return
        key = f"{self._prefix}{user_id}"
        try:
            result = self._redis.eval(_RATE_LIMIT_LUA, 1, key, self._window)
            current = int(result[0])
            ttl = int(result[1]) if int(result[1]) > 0 else self._window
        except Exception as error:
            logger.warning("Redis 限流检查降级放行(%s): %s", user_id, type(error).__name__)
            return

        if current > self._limit:
            raise RateLimitExceededError(user_id, self._limit, ttl)


class NoopRateLimiter:
    """未启用 Redis 时的空限流器。"""

    def check(self, user_id: str) -> None:
        return
