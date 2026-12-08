"""验证 FastAPI 接口层、CampusCareService 生命周期与按会话维度的并发锁隔离。"""
import asyncio
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from anthropic.types import TextBlock
from fastapi.testclient import TestClient

from api import create_app
from campuscare.service import CampusCareService


def _make_mock_client(answer: str = "38.6℃ 属于中度发热，建议多喝温水休息并留意就医红线。"):
    final_answer = SimpleNamespace(
        content=[TextBlock(type="text", text=answer)],
        stop_reason="end_turn",
    )
    return SimpleNamespace(
        base_url="https://example.invalid",
        messages=SimpleNamespace(create=AsyncMock(return_value=final_answer)),
        close=AsyncMock(),
    )


class FastAPITests(unittest.TestCase):
    def test_health_chat_reset_skills_and_stats(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            client = _make_mock_client()
            service = CampusCareService(
                project_root=root,
                client=client,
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
                            "intent": "symptom_respiratory",
                            "intent_group": "symptom",
                            "confidence": 0.95,
                        }
                    ),
                ),
                TestClient(app) as http,
            ):
                health = http.get("/health")
                self.assertEqual(health.status_code, 200)
                self.assertTrue(health.json()["started"])
                self.assertEqual(health.json()["status"], "ok")

                chat = http.post(
                    "/api/v1/chat",
                    json={
                        "user_id": "alice",
                        "session_name": "visit_1",
                        "message": "发烧 38.6℃ 嗓子痛怎么办？",
                    },
                )
                self.assertEqual(chat.status_code, 200)
                body = chat.json()
                self.assertEqual(body["status"], "success")
                self.assertEqual(body["primary_agent"], "symptom")
                self.assertEqual(body["history_turns"], 1)
                self.assertIn("38.6℃", body["content"])

                memory_file = root / "memory_data" / "user-alice" / "session-visit_1.json"
                self.assertTrue(memory_file.exists())
                saved = json.loads(memory_file.read_text(encoding="utf-8"))
                self.assertEqual(len(saved["history"]), 2)

                stats = http.get("/api/v1/stats")
                self.assertEqual(stats.status_code, 200)
                self.assertEqual(stats.json()["agents"]["symptom"]["success"], 1)

                skills = http.get("/api/v1/skills")
                self.assertEqual(skills.status_code, 200)
                self.assertEqual(skills.json()["count"], 0)

                history = http.get("/api/v1/sessions/visit_1/history", params={"user_id": "alice"})
                self.assertEqual(history.status_code, 200)
                self.assertEqual(history.json()["history_turns"], 1)
                self.assertEqual(len(history.json()["history"]), 2)

                index_page = http.get("/")
                self.assertEqual(index_page.status_code, 200)
                self.assertIn("CampusCare", index_page.text)
                self.assertIn("12356", index_page.text)

                static_js = http.get("/static/app.js")
                self.assertEqual(static_js.status_code, 200)
                self.assertIn("/api/v1/chat", static_js.text)

                reset = http.post("/api/v1/sessions/visit_1/reset", params={"user_id": "alice"})
                self.assertEqual(reset.status_code, 200)
                cleared = json.loads(memory_file.read_text(encoding="utf-8"))
                self.assertEqual(cleared["history"], [])
                self.assertEqual(cleared["summary"], "")

    def test_validation_rejects_invalid_user_and_blank_message(self):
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

            with TestClient(app) as http:
                bad_user = http.post(
                    "/api/v1/chat",
                    json={"user_id": "../hack", "session_name": "default", "message": "你好"},
                )
                self.assertEqual(bad_user.status_code, 422)

                blank_msg = http.post(
                    "/api/v1/chat",
                    json={"user_id": "alice", "session_name": "default", "message": "   "},
                )
                self.assertEqual(blank_msg.status_code, 400)

    def test_chat_stream_returns_sse_status_delta_and_done(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            service = CampusCareService(
                project_root=Path(tmpdir),
                client=_make_mock_client("38.6℃ 属于中度发热，请多喝温水休息。"),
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
                            "intent": "symptom_respiratory",
                            "intent_group": "symptom",
                            "confidence": 0.95,
                        }
                    ),
                ),
                TestClient(app) as http,
            ):
                resp = http.post(
                    "/api/v1/chat/stream",
                    json={"user_id": "alice", "session_name": "sse_1", "message": "发烧 38.6℃"},
                )
                self.assertEqual(resp.status_code, 200)
                self.assertIn("text/event-stream", resp.headers["content-type"])

                events = []
                streamed_text = ""
                done_payload = None
                for block in resp.text.strip().split("\n\n"):
                    event_name = ""
                    data_str = ""
                    for line in block.splitlines():
                        if line.startswith("event:"):
                            event_name = line[6:].strip()
                        elif line.startswith("data:"):
                            data_str += line[5:].strip()
                    events.append(event_name)
                    payload = json.loads(data_str)
                    if event_name == "delta":
                        streamed_text += payload["content"]
                    elif event_name == "done":
                        done_payload = payload

                self.assertIn("status", events)
                self.assertIn("delta", events)
                self.assertEqual(events[-1], "done")
                self.assertEqual(streamed_text, "38.6℃ 属于中度发热，请多喝温水休息。")
                self.assertEqual(done_payload["primary_agent"], "symptom")
                self.assertEqual(done_payload["history_turns"], 1)


class SessionConcurrencyLockTests(unittest.IsolatedAsyncioTestCase):
    async def test_same_session_is_serialized_and_different_sessions_run_concurrently(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            service = CampusCareService(
                project_root=root,
                client=_make_mock_client(),
                model="test-model",
                enable_knowledge=False,
                enable_episodic_memory=False,
                enable_user_profile=False,
            )
            await service.startup()
            try:
                in_flight = 0
                max_same_session = 0

                async def slow_process_request(request, skills):
                    nonlocal in_flight, max_same_session
                    in_flight += 1
                    max_same_session = max(max_same_session, in_flight)
                    await asyncio.sleep(0.05)
                    in_flight -= 1
                    return {
                        "status": "success",
                        "content": f"reply:{request['message']}",
                        "intent": "general_query",
                        "entities": {},
                        "primary_agent": "general",
                        "supporting_agents": [],
                        "routing_reason": "test",
                        "routing_confidence": 0.9,
                        "tool_trace": [],
                    }

                with patch.object(
                    service.orchestrator, "process_request", side_effect=slow_process_request
                ):
                    r1, r2 = await asyncio.gather(
                        service.chat("第一条", user_id="u1", session_name="s1"),
                        service.chat("第二条", user_id="u1", session_name="s1"),
                    )
                    self.assertEqual(max_same_session, 1)
                    self.assertEqual({r1["history_turns"], r2["history_turns"]}, {1, 2})

                    in_flight = 0
                    max_same_session = 0
                    await asyncio.gather(
                        service.chat("并发A", user_id="u1", session_name="s2"),
                        service.chat("并发B", user_id="u2", session_name="s2"),
                    )
                    self.assertEqual(max_same_session, 2)
            finally:
                await service.shutdown()


if __name__ == "__main__":
    unittest.main()
