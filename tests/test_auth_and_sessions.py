"""验证用户注册/登录、Cookie/Redis 认证、防越权隔离以及用户历史会话列表接口。"""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from anthropic.types import TextBlock
from fastapi.testclient import TestClient

from api import create_app
from campuscare.auth.auth_store import hash_password, verify_password
from campuscare.service import CampusCareService


def _make_mock_client(text: str = "好的，已收到。"):
    answer = SimpleNamespace(content=[TextBlock(type="text", text=text)], stop_reason="end_turn")
    return SimpleNamespace(
        base_url="https://example.invalid",
        messages=SimpleNamespace(create=AsyncMock(return_value=answer)),
        close=AsyncMock(),
    )


class AuthAndSessionListTests(unittest.TestCase):
    def test_password_hashing_is_salted_and_verified(self):
        h1 = hash_password("secret123")
        h2 = hash_password("secret123")
        self.assertNotEqual(h1, h2)
        self.assertNotIn("secret123", h1)
        self.assertTrue(verify_password("secret123", h1))
        self.assertFalse(verify_password("wrongpass", h1))

    def test_register_login_logout_scope_check_and_session_list(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            service = CampusCareService(
                project_root=Path(tmpdir),
                client=_make_mock_client(),
                model="test-model",
                enable_knowledge=False,
                enable_episodic_memory=False,
                enable_user_profile=False,
            )
            app = create_app(service)

            with (
                patch(
                    "campuscare.routing.orchestrator.recognize_intent",
                    new=AsyncMock(
                        return_value={
                            "intent": "general_inquiry",
                            "intent_group": "general",
                            "confidence": 0.95,
                        }
                    ),
                ),
                TestClient(app) as http,
            ):
                # 1. 未登录时 /auth/me 返回 authenticated=False
                me0 = http.get("/api/v1/auth/me").json()
                self.assertFalse(me0["authenticated"])

                # 2. 注册 alice 并自动写入登录 Cookie
                reg = http.post(
                    "/api/v1/auth/register",
                    json={"username": "Alice", "password": "mypassword"},
                )
                self.assertEqual(reg.status_code, 200)
                self.assertEqual(reg.json()["user_id"], "alice")

                # 重复注册被拒绝
                dup = http.post(
                    "/api/v1/auth/register",
                    json={"username": "alice", "password": "mypassword"},
                )
                self.assertEqual(dup.status_code, 400)

                # 3. 携带 Cookie 自动识别为 alice
                me1 = http.get("/api/v1/auth/me").json()
                self.assertTrue(me1["authenticated"])
                self.assertEqual(me1["user_id"], "alice")

                # 4. 已登录为 alice，试图越权访问 bob 的会话列表 -> 403
                forbidden = http.get("/api/v1/users/bob/sessions")
                self.assertEqual(forbidden.status_code, 403)

                # 5. alice 在两个会话发消息，验证历史会话列表返回 2 个会话
                r1 = http.post(
                    "/api/v1/chat",
                    json={"user_id": "alice", "session_name": "ticket_1", "message": "你好"},
                )
                self.assertEqual(r1.status_code, 200)
                r2 = http.post(
                    "/api/v1/chat",
                    json={"user_id": "alice", "session_name": "ticket_2", "message": "再问一句"},
                )
                self.assertEqual(r2.status_code, 200)

                sess_list = http.get("/api/v1/users/alice/sessions")
                self.assertEqual(sess_list.status_code, 200)
                body = sess_list.json()
                self.assertEqual(body["count"], 2)
                names = {item["session_name"] for item in body["sessions"]}
                self.assertEqual(names, {"ticket_1", "ticket_2"})

                # 6. 退出登录后 /auth/me 变回 False
                out = http.post("/api/v1/auth/logout")
                self.assertEqual(out.status_code, 200)
                me2 = http.get("/api/v1/auth/me").json()
                self.assertFalse(me2["authenticated"])

                # 7. 错误密码登录 -> 401；正确密码登录 -> 200
                bad_login = http.post(
                    "/api/v1/auth/login",
                    json={"username": "alice", "password": "wrongpassword"},
                )
                self.assertEqual(bad_login.status_code, 401)

                ok_login = http.post(
                    "/api/v1/auth/login",
                    json={"username": "alice", "password": "mypassword"},
                )
                self.assertEqual(ok_login.status_code, 200)
                self.assertTrue(http.get("/api/v1/auth/me").json()["authenticated"])


if __name__ == "__main__":
    unittest.main()
