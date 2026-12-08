"""验证原始历史存储与模型输入滑动窗口解耦，60 轮压缩失败不再拒答。"""
from contextlib import redirect_stdout
import io
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from campuscare.routing.session import AgentSession
import main


def _make_history(turns: int) -> list[dict]:
    history = []
    for i in range(1, turns + 1):
        history.append({"role": "user", "content": f"第{i}轮用户问题"})
        history.append({"role": "assistant", "content": f"第{i}轮客服回答"})
    return history


class LongHistoryDecouplingTests(unittest.IsolatedAsyncioTestCase):
    async def test_session_caps_model_history_window_without_mutating_stored_history(self):
        stored_history = _make_history(65)
        captured = {}

        async def fake_process(request, skills):
            captured["history"] = request["history"]
            captured["summary"] = request["memory_summary"]
            captured["state"] = request["conversation_state"]
            return {"status": "success", "content": "继续为您处理。"}

        orchestrator = SimpleNamespace(process_request=AsyncMock(side_effect=fake_process))
        state = {"domain": "commerce", "entities": {"order_id": ["A123"]}, "sources": {"order_id": "req-1"}}
        session = AgentSession(
            orchestrator,
            stored_history,
            "已有摘要：首轮提到订单 A123",
            conversation_state=state,
            max_model_turns=6,
        )

        result = await session.chat("最新问题", [])

        self.assertEqual(result["status"], "success")
        self.assertEqual(len(captured["history"]), 12)
        self.assertEqual(captured["history"][0]["content"], "第60轮用户问题")
        self.assertEqual(captured["history"][-1]["content"], "第65轮客服回答")
        self.assertEqual(captured["summary"], "已有摘要：首轮提到订单 A123")
        self.assertEqual(captured["state"]["entities"]["order_id"], ["A123"])
        self.assertEqual(len(stored_history), 130)

    async def test_run_chat_continues_answering_when_summary_fails_past_60_turns(self):
        backlog_history = _make_history(65)
        captured_requests = []

        async def fake_process(request, skills):
            captured_requests.append(request)
            return {"status": "success", "content": "降级窗口下正常回答。"}

        model_client = SimpleNamespace(close=AsyncMock())

        with (
            patch.object(main, "load_model_config", return_value={"model": "fake"}),
            patch.object(main, "load_memory", return_value={
                "history": list(backlog_history),
                "summary": "旧摘要",
                "conversation_state": {
                    "domain": "commerce",
                    "entities": {"order_id": ["A123"]},
                    "sources": {"order_id": "req-1"},
                },
            }),
            patch.object(main, "save_memory") as save,
            patch.object(main, "update_memory", new=AsyncMock(side_effect=TimeoutError("summary timeout"))),
            patch.object(main, "load_knowledge_documents", return_value=[]),
            patch.object(main, "split_knowledge_documents", return_value=[]),
            patch.object(main, "create_knowledge_client", return_value=object()),
            patch.object(main, "import_knowledge_chunks", return_value=object()),
            patch.object(main, "create_memory_collection", return_value=SimpleNamespace(count=lambda: 0)),
            patch.object(main, "create_profile_collection", return_value=None),
            patch.object(main, "load_skills", return_value=[]),
            patch.object(main, "create_model_client", return_value=model_client),
            patch.object(main, "AgentOrchestrator", return_value=SimpleNamespace(process_request=AsyncMock(side_effect=fake_process))),
            patch.object(main, "read_message", side_effect=["超过60轮后的新问题", "/quit"]),
            redirect_stdout(io.StringIO()),
        ):
            await main.run_chat()

        self.assertEqual(len(captured_requests), 1)
        self.assertEqual(len(captured_requests[0]["history"]), 12)
        self.assertEqual(captured_requests[0]["memory_summary"], "旧摘要")
        self.assertEqual(captured_requests[0]["conversation_state"]["entities"]["order_id"], ["A123"])
        save.assert_called_once()
        self.assertEqual(len(save.call_args.args[1]), 132)


if __name__ == "__main__":
    unittest.main()
