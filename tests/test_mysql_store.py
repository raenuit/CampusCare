"""验证 JSON/MySQL 双模式会话存储、事务回滚以及与 CampusCareService/FastAPI 的集成。"""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from anthropic.types import TextBlock
from fastapi.testclient import TestClient

from api import create_app
from campuscare.memory.session_store import (
    JsonSessionStore,
    MySQLSessionStore,
    create_session_store,
    load_mysql_config,
)
from campuscare.service import CampusCareService


class _FakeMySQLDatabase:
    """轻量内存模拟 MySQL，用于零外部依赖测试 SQL 执行顺序与事务回滚。"""

    def __init__(self, *, fail_on_message_insert: bool = False) -> None:
        self.tables_created: list[str] = []
        self.sessions: dict[tuple[str, str], dict] = {}
        self.messages: dict[tuple[str, str], list[dict]] = {}
        self.fail_on_message_insert = fail_on_message_insert
        self.commit_count = 0
        self.rollback_count = 0

    def connect(self):
        return _FakeConnection(self)


class _FakeConnection:
    def __init__(self, db: _FakeMySQLDatabase) -> None:
        self.db = db
        self.closed = False
        self._staged_sessions = dict(db.sessions)
        self._staged_messages = {k: list(v) for k, v in db.messages.items()}

    def cursor(self):
        return _FakeCursor(self)

    def commit(self) -> None:
        self.db.sessions = self._staged_sessions
        self.db.messages = self._staged_messages
        self.db.commit_count += 1

    def rollback(self) -> None:
        self._staged_sessions = dict(self.db.sessions)
        self._staged_messages = {k: list(v) for k, v in self.db.messages.items()}
        self.db.rollback_count += 1

    def close(self) -> None:
        self.closed = True


class _FakeCursor:
    def __init__(self, conn: _FakeConnection) -> None:
        self.conn = conn
        self._result_one = None
        self._result_all: list[dict] = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def execute(self, sql: str, params=None) -> None:
        normalized = " ".join(sql.split()).upper()
        if normalized.startswith("CREATE TABLE IF NOT EXISTS SESSIONS"):
            self.conn.db.tables_created.append("sessions")
        elif normalized.startswith("CREATE TABLE IF NOT EXISTS MESSAGES"):
            self.conn.db.tables_created.append("messages")
        elif normalized.startswith("SELECT SUMMARY, CONVERSATION_STATE FROM SESSIONS"):
            user_id, session_name = params
            self._result_one = self.conn._staged_sessions.get((user_id, session_name))
        elif normalized.startswith("SELECT ROLE, CONTENT FROM MESSAGES"):
            user_id, session_name = params
            self._result_all = list(self.conn._staged_messages.get((user_id, session_name), []))
        elif normalized.startswith("INSERT INTO SESSIONS"):
            user_id, session_name, summary, state_json = params
            self.conn._staged_sessions[(user_id, session_name)] = {
                "summary": summary,
                "conversation_state": state_json,
            }
        elif normalized.startswith("DELETE FROM MESSAGES"):
            user_id, session_name = params
            self.conn._staged_messages[(user_id, session_name)] = []
        else:
            raise AssertionError(f"Unexpected SQL in test: {sql}")

    def executemany(self, sql: str, seq_of_params) -> None:
        if self.conn.db.fail_on_message_insert:
            raise RuntimeError("模拟消息写入失败")
        for user_id, session_name, seq, role, content in seq_of_params:
            bucket = self.conn._staged_messages.setdefault((user_id, session_name), [])
            bucket.append({"seq": seq, "role": role, "content": content})

    def fetchone(self):
        return self._result_one

    def fetchall(self):
        return self._result_all


class SessionStoreTests(unittest.TestCase):
    def test_load_mysql_config_optional_and_validation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env_file = Path(tmpdir) / ".env"
            env_file.write_text("MYSQL_HOST=\nMYSQL_PORT=3306\n", encoding="utf-8")
            self.assertIsNone(load_mysql_config(env_path=env_file))

            env_file.write_text(
                "MYSQL_HOST=127.0.0.1\nMYSQL_PORT=3307\nMYSQL_USER=dev\nMYSQL_PASSWORD=pw\nMYSQL_DATABASE=em\n",
                encoding="utf-8",
            )
            cfg = load_mysql_config(env_path=env_file)
            self.assertEqual(
                cfg,
                {
                    "host": "127.0.0.1",
                    "port": 3307,
                    "user": "dev",
                    "password": "pw",
                    "database": "em",
                },
            )

            env_file.write_text("MYSQL_HOST=127.0.0.1\nMYSQL_PORT=not_a_number\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_mysql_config(env_path=env_file)

    def test_json_store_roundtrip_and_reset(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = create_session_store(memory_dir=Path(tmpdir) / "memory_data", mysql_config=None)
            self.assertIsInstance(store, JsonSessionStore)
            self.assertEqual(store.backend_name, "json")

            history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
            state = {"domain": "general", "entities": {"order_id": ["A123"]}, "sources": {"order_id": "r1"}}
            store.save("alice", "s1", history, "摘要", conversation_state=state)

            loaded = store.load("alice", "s1")
            self.assertEqual(loaded["history"], history)
            self.assertEqual(loaded["summary"], "摘要")
            self.assertEqual(loaded["conversation_state"], state)

            store.reset("alice", "s1")
            cleared = store.load("alice", "s1")
            self.assertEqual(cleared, {"history": [], "summary": "", "conversation_state": {}})

    def test_mysql_store_schema_save_load_reset_and_rollback(self):
        fake_db = _FakeMySQLDatabase()
        store = MySQLSessionStore(
            {"host": "127.0.0.1", "port": 3306, "user": "root", "password": "pw", "database": "campuscare"},
            connector=fake_db.connect,
        )
        self.assertEqual(store.backend_name, "mysql")
        store.init_schema()
        self.assertEqual(fake_db.tables_created, ["sessions", "messages"])

        history = [
            {"role": "user", "content": "登录报401"},
            {"role": "assistant", "content": "请检查凭证"},
        ]
        state = {"domain": "technical", "entities": {"error_code": ["401"]}, "sources": {"error_code": "req-1"}}
        store.save("Alice", "Ticket_1", history, "用户遇到401", conversation_state=state)

        loaded = store.load("alice", "ticket_1")
        self.assertEqual(loaded["history"], history)
        self.assertEqual(loaded["summary"], "用户遇到401")
        self.assertEqual(loaded["conversation_state"], state)

        # 验证写入失败时自动回滚，旧数据不受破坏
        fake_db.fail_on_message_insert = True
        with self.assertRaises(RuntimeError):
            store.save("alice", "ticket_1", [{"role": "user", "content": "坏数据"}], "新摘要")
        self.assertEqual(fake_db.rollback_count, 1)
        still_intact = store.load("alice", "ticket_1")
        self.assertEqual(still_intact["history"], history)
        self.assertEqual(still_intact["summary"], "用户遇到401")

        fake_db.fail_on_message_insert = False
        store.reset("alice", "ticket_1")
        cleared = store.load("alice", "ticket_1")
        self.assertEqual(cleared, {"history": [], "summary": "", "conversation_state": {}})

    def test_service_and_fastapi_use_mysql_store_and_persist_across_restart(self):
        fake_db = _FakeMySQLDatabase()
        mysql_store = MySQLSessionStore(
            {"host": "127.0.0.1", "port": 3306, "user": "root", "password": "pw", "database": "campuscare"},
            connector=fake_db.connect,
        )
        answer = SimpleNamespace(
            content=[TextBlock(type="text", text="已为您排查401。")],
            stop_reason="end_turn",
        )
        client = SimpleNamespace(
            base_url="https://example.invalid",
            messages=SimpleNamespace(create=AsyncMock(return_value=answer)),
            close=AsyncMock(),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            service1 = CampusCareService(
                project_root=Path(tmpdir),
                client=client,
                model="test-model",
                session_store=mysql_store,
                enable_knowledge=False,
                enable_episodic_memory=False,
                enable_user_profile=False,
            )
            app1 = create_app(service1)
            with (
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
                TestClient(app1) as http1,
            ):
                health = http1.get("/health").json()
                self.assertEqual(health["storage_backend"], "mysql")

                resp1 = http1.post(
                    "/api/v1/chat",
                    json={"user_id": "alice", "session_name": "s1", "message": "登录报401"},
                )
                self.assertEqual(resp1.status_code, 200)
                self.assertEqual(resp1.json()["history_turns"], 1)

            # 模拟服务重启：新开一个 CampusCareService，验证自动从 MySQL 恢复第 1 轮历史
            service2 = CampusCareService(
                project_root=Path(tmpdir),
                client=client,
                model="test-model",
                session_store=mysql_store,
                enable_knowledge=False,
                enable_episodic_memory=False,
                enable_user_profile=False,
            )
            app2 = create_app(service2)
            with (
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
                TestClient(app2) as http2,
            ):
                resp2 = http2.post(
                    "/api/v1/chat",
                    json={"user_id": "alice", "session_name": "s1", "message": "还是不行"},
                )
                self.assertEqual(resp2.status_code, 200)
                self.assertEqual(resp2.json()["history_turns"], 2)


if __name__ == "__main__":
    unittest.main()
