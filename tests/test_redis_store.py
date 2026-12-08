"""验证 Redis 缓存、Cache-Aside 会话同步、分布式锁与 FastAPI 限流集成。"""
import asyncio
import fnmatch
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from anthropic.types import TextBlock
from fastapi.testclient import TestClient

from api import create_app
from campuscare.cache.redis_store import (
    RateLimitExceededError,
    RedisJSONCache,
    RedisRateLimiter,
    RedisSessionCache,
    RedisSessionLockManager,
    load_redis_config,
)
from campuscare.memory.session_store import JsonSessionStore
from campuscare.recognition.intent_recognizer import get_intent_cache, save_intent_cache
from campuscare.service import CampusCareService


class _FakeRedis:
    """轻量内存模拟 Redis，支持 TTL、NX、scan_iter 与锁/限流 Lua 脚本。"""

    def __init__(self) -> None:
        self._data: dict[str, tuple[str, float | None]] = {}

    def _purge_if_expired(self, key: str) -> None:
        entry = self._data.get(key)
        if entry is not None and entry[1] is not None and time.monotonic() >= entry[1]:
            del self._data[key]

    def ping(self) -> bool:
        return True

    def close(self) -> None:
        return

    def get(self, key: str) -> str | None:
        self._purge_if_expired(key)
        entry = self._data.get(key)
        return entry[0] if entry is not None else None

    def set(self, key: str, value: str, *, ex: int | None = None, nx: bool = False) -> bool:
        self._purge_if_expired(key)
        if nx and key in self._data:
            return False
        expires_at = (time.monotonic() + ex) if ex is not None else None
        self._data[key] = (str(value), expires_at)
        return True

    def expire(self, key: str, seconds: int) -> bool:
        self._purge_if_expired(key)
        entry = self._data.get(key)
        if entry is None:
            return False
        self._data[key] = (entry[0], time.monotonic() + seconds)
        return True

    def ttl(self, key: str) -> int:
        self._purge_if_expired(key)
        entry = self._data.get(key)
        if entry is None:
            return -2
        if entry[1] is None:
            return -1
        return max(1, int(entry[1] - time.monotonic()))

    def exists(self, key: str) -> int:
        self._purge_if_expired(key)
        return 1 if key in self._data else 0

    def delete(self, *keys: str) -> int:
        removed = 0
        for key in keys:
            self._purge_if_expired(key)
            if key in self._data:
                del self._data[key]
                removed += 1
        return removed

    def scan_iter(self, match: str = "*"):
        for key in list(self._data.keys()):
            self._purge_if_expired(key)
            if key in self._data and fnmatch.fnmatch(key, match):
                yield key

    def eval(self, script: str, numkeys: int, *keys_and_args):
        key = keys_and_args[0]
        arg = keys_and_args[1]
        if 'redis.call("del", KEYS[1])' in script:
            if self.get(key) == arg:
                return self.delete(key)
            return 0
        if 'redis.call("incr", KEYS[1])' in script:
            self._purge_if_expired(key)
            entry = self._data.get(key)
            if entry is None:
                self._data[key] = ("1", time.monotonic() + int(arg))
                return [1, int(arg)]
            new_val = int(entry[0]) + 1
            self._data[key] = (str(new_val), entry[1])
            return [new_val, self.ttl(key)]
        raise AssertionError(f"Unsupported Lua script: {script}")


def _make_mock_client(text: str = "401 表示认证失败，请重新登录。"):
    answer = SimpleNamespace(content=[TextBlock(type="text", text=text)], stop_reason="end_turn")
    return SimpleNamespace(
        base_url="https://example.invalid",
        messages=SimpleNamespace(create=AsyncMock(return_value=answer)),
        close=AsyncMock(),
    )


class RedisStoreTests(unittest.TestCase):
    def test_load_redis_config_optional_and_validation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env_file = Path(tmpdir) / ".env"
            env_file.write_text("REDIS_HOST=\nREDIS_PORT=6379\n", encoding="utf-8")
            self.assertIsNone(load_redis_config(env_path=env_file))

            env_file.write_text(
                "REDIS_HOST=127.0.0.1\nREDIS_PORT=6380\nREDIS_DB=2\nREDIS_PASSWORD=sec\nRATE_LIMIT_PER_MINUTE=15\n",
                encoding="utf-8",
            )
            cfg = load_redis_config(env_path=env_file)
            self.assertEqual(
                cfg,
                {
                    "host": "127.0.0.1",
                    "port": 6380,
                    "db": 2,
                    "password": "sec",
                    "rate_limit_per_minute": 15,
                },
            )

            env_file.write_text("REDIS_HOST=127.0.0.1\nREDIS_PORT=bad\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_redis_config(env_path=env_file)

    def test_redis_json_cache_works_with_intent_cache_and_prefix_clear(self):
        fake = _FakeRedis()
        intent_cache = RedisJSONCache(fake, prefix="campuscare:intent:", default_ttl_seconds=300)
        knowledge_cache = RedisJSONCache(fake, prefix="campuscare:knowledge:", default_ttl_seconds=600)

        save_intent_cache(intent_cache, "k1", {"intent": "technical_login", "confidence": 0.95}, ttl_seconds=60)
        knowledge_cache[("401", "test-model", 3)] = {"matches": [{"id": "login_401.md#1"}], "expires_at": time.monotonic() + 120}

        hit = get_intent_cache(intent_cache, "k1")
        self.assertEqual(hit, {"intent": "technical_login", "confidence": 0.95})
        self.assertIn(("401", "test-model", 3), knowledge_cache)

        # 清空知识库缓存不影响意图缓存
        knowledge_cache.clear()
        self.assertNotIn(("401", "test-model", 3), knowledge_cache)
        self.assertEqual(get_intent_cache(intent_cache, "k1"), {"intent": "technical_login", "confidence": 0.95})

    def test_cache_aside_sync_across_instances_reset_and_rate_limit_429(self):
        fake_redis = _FakeRedis()
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            backing_store = JsonSessionStore(memory_dir=root / "memory_data")
            load_spy = patch.object(backing_store, "load", wraps=backing_store.load)

            client = _make_mock_client()
            service_a = CampusCareService(
                project_root=root,
                client=client,
                model="test-model",
                session_store=backing_store,
                redis_client=fake_redis,
                rate_limit_per_minute=2,
                enable_knowledge=False,
                enable_episodic_memory=False,
                enable_user_profile=False,
            )
            service_b = CampusCareService(
                project_root=root,
                client=client,
                model="test-model",
                session_store=backing_store,
                redis_client=fake_redis,
                rate_limit_per_minute=2,
                enable_knowledge=False,
                enable_episodic_memory=False,
                enable_user_profile=False,
            )
            app_a = create_app(service_a)
            app_b = create_app(service_b)

            with (
                load_spy as mocked_load,
                patch(
                    "campuscare.routing.orchestrator.recognize_intent",
                    new=AsyncMock(
                        return_value={
                            "intent": "technical_login",
                            "intent_group": "technical",
                            "confidence": 0.95,
                        }
                    ),
                ),
                TestClient(app_a) as http_a,
                TestClient(app_b) as http_b,
            ):
                health = http_a.get("/health").json()
                self.assertEqual(health["cache_backend"], "redis")

                # 实例 A 第 1 轮：Redis 未命中，查 1 次底层存储并写入 Redis
                r1 = http_a.post(
                    "/api/v1/chat",
                    json={"user_id": "alice", "session_name": "s1", "message": "登录报401"},
                )
                self.assertEqual(r1.status_code, 200)
                self.assertEqual(r1.json()["history_turns"], 1)
                self.assertEqual(mocked_load.call_count, 1)

                # 实例 B 第 2 轮：直接命中 Redis 会话缓存，底层存储 load 次数保持为 1！
                r2 = http_b.post(
                    "/api/v1/chat",
                    json={"user_id": "alice", "session_name": "s1", "message": "还是不行"},
                )
                self.assertEqual(r2.status_code, 200)
                self.assertEqual(r2.json()["history_turns"], 2)
                self.assertEqual(mocked_load.call_count, 1)

                # 第 3 次请求触发每分钟 2 次限流 -> 返回 HTTP 429
                r3 = http_a.post(
                    "/api/v1/chat",
                    json={"user_id": "alice", "session_name": "s1", "message": "再问一次"},
                )
                self.assertEqual(r3.status_code, 429)
                self.assertIn("Retry-After", r3.headers)

                # 重置会话：同步清空底层存储和 Redis 缓存
                reset_resp = http_a.post("/api/v1/sessions/s1/reset", params={"user_id": "alice"})
                self.assertEqual(reset_resp.status_code, 200)
                self.assertIsNone(RedisSessionCache(fake_redis).get("alice", "s1"))
                self.assertEqual(backing_store.load("alice", "s1")["history"], [])


class RedisDistributedLockTests(unittest.IsolatedAsyncioTestCase):
    async def test_redis_distributed_lock_serializes_same_session(self):
        fake_redis = _FakeRedis()
        lock_mgr = RedisSessionLockManager(fake_redis, retry_interval_seconds=0.01)
        in_flight = 0
        max_in_flight = 0

        async def worker():
            nonlocal in_flight, max_in_flight
            async with lock_mgr.acquire("alice", "ticket_1"):
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
                await asyncio.sleep(0.04)
                in_flight -= 1

        await asyncio.gather(worker(), worker())
        self.assertEqual(max_in_flight, 1)
        self.assertEqual(fake_redis.exists("campuscare:lock:alice:ticket_1"), 0)

    def test_rate_limiter_disabled_when_zero(self):
        limiter = RedisRateLimiter(_FakeRedis(), limit_per_minute=0)
        for _ in range(5):
            limiter.check("alice")


if __name__ == "__main__":
    unittest.main()
