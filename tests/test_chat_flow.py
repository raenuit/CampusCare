"""验证终端到记忆保存的校园健康端到端请求主流程（模型与数据库边界使用模拟对象）。"""
from contextlib import redirect_stdout
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from anthropic.types import TextBlock, ToolUseBlock

from campuscare.execution.executor import execute_routing_decision
import main


class ChatFlowTests(unittest.IsolatedAsyncioTestCase):
    async def test_fever_request_routes_uses_tool_and_saves_only_final_turn(self):
        message = "昨晚淋雨现在发烧 38.6℃，嗓子痛怎么办？"
        answer = "38.6℃ 属于中度发热，建议少量多次补水休息并留意就医红线。"
        tool_request = SimpleNamespace(
            content=[ToolUseBlock(
                type="tool_use",
                id="toolu_flow_fever",
                name="assess_fever_level",
                input={"temperature_c": 38.6, "duration_hours": 8},
            )],
            stop_reason="tool_use",
        )
        final_answer = SimpleNamespace(
            content=[TextBlock(type="text", text=answer)],
            stop_reason="end_turn",
        )
        create = AsyncMock(side_effect=[tool_request, final_answer])
        client = SimpleNamespace(
            base_url="https://example.invalid",
            messages=SimpleNamespace(create=create),
            close=AsyncMock(),
        )
        empty_profile = {"preferences": [], "entities": {"过敏与禁忌": [], "既往关注": []}}

        with (
            patch.object(main, "load_model_config", return_value={"model": "test-model"}),
            patch.object(main, "load_memory", return_value={"history": [], "summary": ""}),
            patch.object(main, "save_memory") as save,
            patch.multiple(
                main,
                load_knowledge_documents=lambda path: [],
                split_knowledge_documents=lambda documents: [],
                create_knowledge_client=lambda path: object(),
                import_knowledge_chunks=lambda database, chunks: object(),
            ),
            patch.object(main, "create_memory_collection", return_value=SimpleNamespace(count=lambda: 0)),
            patch.object(main, "create_profile_collection", return_value=object()),
            patch.object(main, "load_user_profile", return_value=empty_profile),
            patch.object(main, "update_user_profile", new=AsyncMock(return_value=empty_profile)) as update_profile,
            patch.object(main, "load_skills", return_value=[]),
            patch.object(main, "create_model_client", return_value=client),
            patch.object(main, "read_message", side_effect=[message, "/quit"]),
            patch("campuscare.routing.orchestrator.recognize_intent", new=AsyncMock(return_value={
                "intent": "symptom_respiratory", "intent_group": "symptom", "confidence": 0.95,
            })) as recognize,
            patch("campuscare.routing.orchestrator.execute_routing_decision", wraps=execute_routing_decision) as execute,
            redirect_stdout(io.StringIO()),
        ):
            await main.run_chat()

        recognize.assert_awaited_once()
        execute.assert_awaited_once()
        routed_request, decision = execute.await_args.args[:2]
        self.assertEqual(decision["primary_agent"], "symptom")
        self.assertEqual(decision["supporting_agents"], [])
        self.assertEqual(routed_request["entities"]["temperature"], ["38.6℃"])
        self.assertEqual(routed_request["_agent_stats"]["symptom"]["success"], 1)

        self.assertEqual(create.await_count, 2)
        tool_result = create.await_args_list[1].kwargs["messages"][-1]["content"][0]
        self.assertEqual(tool_result["tool_use_id"], "toolu_flow_fever")
        self.assertEqual(json.loads(tool_result["content"])["level"], "中度发热")

        expected_history = [
            {"role": "user", "content": message},
            {"role": "assistant", "content": answer},
        ]
        save.assert_called_once()
        self.assertEqual(save.call_args.args[1], expected_history)
        self.assertEqual(save.call_args.args[2], "")
        update_profile.assert_awaited_once()
        self.assertEqual(update_profile.await_args.args[2], expected_history)
        client.close.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
