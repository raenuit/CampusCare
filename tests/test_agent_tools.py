"""验证校园健康本地工具循环、结构化参数校验、药物叠加安全工具、白名单提示与末轮强制收敛。"""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from anthropic.types import TextBlock, ToolUseBlock

from campuscare.execution.executor import run_agent_loop
from campuscare.execution.tools import (
    assess_fever_level,
    check_medication_contraindications,
    check_medication_overlap,
    recommend_clinic_department,
)


class ToolLoopTests(unittest.IsolatedAsyncioTestCase):
    def test_medication_overlap_detects_acetaminophen_nsaid_and_disulfiram_risks(self):
        dup_acet = check_medication_overlap(["999感冒灵", "对乙酰氨基酚"])
        self.assertEqual(dup_acet["risk_level"], "high")
        self.assertFalse(dup_acet["can_prescribe"])
        self.assertTrue(any("对乙酰氨基酚" in w for w in dup_acet["warnings"]))

        disulfiram = check_medication_overlap(["头孢克肟", "藿香正气水"])
        self.assertEqual(disulfiram["risk_level"], "critical")
        self.assertTrue(any("双硫仑" in w for w in disulfiram["warnings"]))

        mix_combo = check_medication_overlap(["布洛芬", "999感冒灵"])
        self.assertEqual(mix_combo["risk_level"], "medium")
        self.assertTrue(mix_combo["warnings"])

    def test_medication_contraindications_and_clinic_department_tools(self):
        profile = {"preferences": [], "entities": {"过敏与禁忌": ["青霉素过敏"], "既往关注": ["胃不好"]}}
        contra = check_medication_contraindications(["阿莫西林", "布洛芬"], profile=profile)
        self.assertTrue(contra["has_contraindication_alert"])
        self.assertFalse(contra["can_prescribe"])
        self.assertTrue(any("青霉素" in a for a in contra["alerts"]))
        self.assertTrue(any("NSAIDs" in a for a in contra["alerts"]))

        dept_sprain = recommend_clinic_department("打球崴脚肿胀")
        self.assertTrue(any("外科" in d or "骨科" in d for d in dept_sprain["recommended_departments"]))
        dept_mental = recommend_clinic_department("连续两周失眠焦虑情绪低落")
        self.assertTrue(any("心理" in d for d in dept_mental["recommended_departments"]))

    def test_assess_fever_level_classification(self):
        mid = assess_fever_level(38.6, duration_hours=12)
        self.assertEqual(mid["level"], "中度发热")
        self.assertFalse(mid["is_medical_diagnosis"])
        extreme = assess_fever_level(40.2, duration_hours=4)
        self.assertEqual(extreme["level"], "超高热")
        self.assertEqual(extreme["seek_care_level"], "emergency")

    async def test_invalid_tool_input_is_returned_as_error_without_execution(self):
        invalid_request = SimpleNamespace(
            content=[ToolUseBlock(
                type="tool_use",
                id="toolu_invalid_temp",
                name="assess_fever_level",
                input={"temperature_c": "38.6℃"},
            )],
            stop_reason="tool_use",
        )
        final_answer = SimpleNamespace(
            content=[TextBlock(type="text", text="本次工具参数无效，未获得体温分级结果。")],
            stop_reason="end_turn",
        )
        create = AsyncMock(side_effect=[invalid_request, final_answer])
        client = SimpleNamespace(
            base_url="https://example.invalid",
            messages=SimpleNamespace(create=create),
        )
        request = {"message": "我发烧38.6℃，怎么办？", "history": []}

        with patch("campuscare.execution.tools.assess_fever_level") as handler:
            result = await run_agent_loop(request, "symptom", client, "test-model")
            handler.assert_not_called()

        self.assertEqual(create.await_count, 2)
        tool_result = create.await_args_list[1].kwargs["messages"][-1]["content"][0]
        self.assertEqual(tool_result["type"], "tool_result")
        self.assertEqual(tool_result["tool_use_id"], "toolu_invalid_temp")
        self.assertTrue(tool_result["is_error"])
        self.assertEqual(json.loads(tool_result["content"])["error_type"], "ValueError")
        self.assertEqual(result["tools_used"], [])
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["content"], final_answer.content[0].text)

    async def test_tool_request_executes_and_returns_result_to_model(self):
        tool_request = SimpleNamespace(
            content=[ToolUseBlock(
                type="tool_use",
                id="toolu_test_fever",
                name="assess_fever_level",
                input={"temperature_c": 38.6, "duration_hours": 10},
            )],
            stop_reason="tool_use",
        )
        final_answer = SimpleNamespace(
            content=[TextBlock(type="text", text="38.6℃属于中度发热，建议多喝温水休息并注意观察红旗症状。")],
            stop_reason="end_turn",
        )
        create = AsyncMock(side_effect=[tool_request, final_answer])
        client = SimpleNamespace(
            base_url="https://example.invalid",
            messages=SimpleNamespace(create=create),
        )
        request = {"message": "我发烧38.6℃，怎么办？", "history": []}

        result = await run_agent_loop(request, "symptom", client, "test-model")

        self.assertEqual(create.await_count, 2)
        tools = create.await_args_list[0].kwargs["tools"]
        self.assertIn("assess_fever_level", [tool["name"] for tool in tools])

        second_messages = create.await_args_list[1].kwargs["messages"]
        self.assertEqual(second_messages[-1]["role"], "user")
        tool_result = second_messages[-1]["content"][0]
        self.assertEqual(tool_result["type"], "tool_result")
        self.assertEqual(tool_result["tool_use_id"], "toolu_test_fever")
        self.assertFalse(tool_result["is_error"])
        tool_data = json.loads(tool_result["content"])
        self.assertEqual(tool_data["level"], "中度发热")
        self.assertFalse(tool_data["is_medical_diagnosis"])

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["content"], final_answer.content[0].text)
        self.assertEqual(result["tools_used"], ["assess_fever_level"])

    async def test_multiple_validation_errors_returned_with_field_and_type_details(self):
        invalid_request = SimpleNamespace(
            content=[ToolUseBlock(
                type="tool_use",
                id="toolu_multi_err",
                name="check_medication_overlap",
                input={"alcohol_involved": "yes", "dosage": "2粒"},
            )],
            stop_reason="tool_use",
        )
        final_answer = SimpleNamespace(
            content=[TextBlock(type="text", text="已收到参数校验提示。")],
            stop_reason="end_turn",
        )
        create = AsyncMock(side_effect=[invalid_request, final_answer])
        client = SimpleNamespace(
            base_url="https://example.invalid",
            messages=SimpleNamespace(create=create),
        )
        request = {"message": "帮我检查药物能不能一起吃", "history": []}

        result = await run_agent_loop(request, "medication", client, "test-model")

        self.assertEqual(result["status"], "success")
        tool_result = create.await_args_list[1].kwargs["messages"][-1]["content"][0]
        self.assertTrue(tool_result["is_error"])
        payload = json.loads(tool_result["content"])
        self.assertEqual(payload["error_type"], "ValueError")
        errors = payload["validation_errors"]
        self.assertIn({"field": "alcohol_involved", "error": "type", "expected": "boolean", "actual": "string"}, errors)
        self.assertIn({"field": "medications", "error": "required"}, errors)
        self.assertIn({"field": "dosage", "error": "additionalProperties"}, errors)
        self.assertNotIn("2粒", tool_result["content"])

    async def test_disallowed_tool_returns_clear_error_and_allowed_list(self):
        disallowed_request = SimpleNamespace(
            content=[ToolUseBlock(
                type="tool_use",
                id="toolu_disallowed",
                name="assess_fever_level",
                input={"temperature_c": 38.6},
            )],
            stop_reason="tool_use",
        )
        final_answer = SimpleNamespace(
            content=[TextBlock(type="text", text="我当前无法调用该工具。")],
            stop_reason="end_turn",
        )
        create = AsyncMock(side_effect=[disallowed_request, final_answer])
        client = SimpleNamespace(
            base_url="https://example.invalid",
            messages=SimpleNamespace(create=create),
        )
        request = {"message": "校医院报销怎么走", "history": []}

        result = await run_agent_loop(request, "clinic", client, "test-model")

        self.assertEqual(result["status"], "success")
        tool_result = create.await_args_list[1].kwargs["messages"][-1]["content"][0]
        self.assertTrue(tool_result["is_error"])
        payload = json.loads(tool_result["content"])
        self.assertEqual(payload["reason"], "tool_not_allowed")
        self.assertIn("assess_fever_level", payload["error"])
        self.assertEqual(payload["allowed_tools"], ["check_clinic_visit_info", "recommend_clinic_department"])

    async def test_third_attempt_disables_tools_to_force_final_answer(self):
        tool_call_1 = SimpleNamespace(
            content=[ToolUseBlock(
                type="tool_use", id="toolu_1", name="assess_fever_level", input={"temperature_c": 38.6},
            )],
            stop_reason="tool_use",
        )
        tool_call_2 = SimpleNamespace(
            content=[ToolUseBlock(
                type="tool_use", id="toolu_2", name="build_care_checklist",
                input={"category": "respiratory", "duration_known": True},
            )],
            stop_reason="tool_use",
        )
        final_answer = SimpleNamespace(
            content=[TextBlock(type="text", text="综合体温分级与护理步骤，请多喝水并密切观察。")],
            stop_reason="end_turn",
        )
        create = AsyncMock(side_effect=[tool_call_1, tool_call_2, final_answer])
        client = SimpleNamespace(
            base_url="https://example.invalid",
            messages=SimpleNamespace(create=create),
        )
        request = {"message": "发烧38.6℃持续一天了", "history": []}

        result = await run_agent_loop(request, "symptom", client, "test-model")

        self.assertEqual(create.await_count, 3)
        self.assertIn("tools", create.await_args_list[0].kwargs)
        self.assertIn("tools", create.await_args_list[1].kwargs)
        self.assertNotIn("tools", create.await_args_list[2].kwargs)
        self.assertIn("工具调用次数已达上限", create.await_args_list[2].kwargs["system"])
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["tools_used"], ["assess_fever_level", "build_care_checklist"])


if __name__ == "__main__":
    unittest.main()
