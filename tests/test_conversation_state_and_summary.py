"""验证短追问防误清、同次不适药物累积、新症状事件重置以及压缩摘要关键健康实体保底核验。"""
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

from anthropic.types import TextBlock

from campuscare.memory.conversation_state import merge_conversation_state
from campuscare.memory.history_summary import ensure_summary_key_entities, summarize_memory
from campuscare.recognition.entity_extractor import extract_entities


class ConversationStateAndSummaryTests(unittest.IsolatedAsyncioTestCase):
    def test_short_follow_up_preserves_temperature_and_symptom(self):
        first_msg = "我发烧 38.6℃，嗓子痛"
        state1 = merge_conversation_state(None, extract_entities(first_msg), "symptom", first_msg, "req-1")
        self.assertEqual(state1["domain"], "health_episode")
        self.assertEqual(state1["entities"]["temperature"], ["38.6℃"])
        self.assertIn("发烧", state1["entities"]["symptom"])

        follow_up = "还是难受"
        state2 = merge_conversation_state(state1, extract_entities(follow_up), "general_query", follow_up, "req-2")
        self.assertEqual(state2["domain"], "health_episode")
        self.assertEqual(state2["entities"]["temperature"], ["38.6℃"])
        self.assertIn("发烧", state2["entities"]["symptom"])

    def test_explicit_new_episode_resets_previous_health_entities(self):
        first_msg = "我发烧 38.6℃，吃了布洛芬"
        state1 = merge_conversation_state(None, extract_entities(first_msg), "symptom", first_msg, "req-1")

        new_msg = "另外问一下，我昨天打球崴脚扭伤了"
        state2 = merge_conversation_state(state1, extract_entities(new_msg), "symptom", new_msg, "req-2")
        self.assertEqual(state2["entities"]["temperature"], [])
        self.assertEqual(state2["entities"]["medication"], [])
        self.assertIn("崴脚", state2["entities"]["symptom"])

    def test_same_episode_accumulates_medications_without_losing_temperature(self):
        first_msg = "发烧 38.6℃，刚才吃了布洛芬"
        state1 = merge_conversation_state(None, extract_entities(first_msg), "symptom", first_msg, "req-1")

        med_msg = "刚才那个情况还能再吃 999感冒灵 吗？"
        state2 = merge_conversation_state(state1, extract_entities(med_msg), "medication", med_msg, "req-2")
        self.assertEqual(state2["domain"], "health_episode")
        self.assertEqual(state2["entities"]["temperature"], ["38.6℃"])
        self.assertEqual(state2["entities"]["medication"], ["布洛芬", "999感冒灵"])

    def test_ensure_summary_key_entities_appends_missing_and_respects_length(self):
        old_messages = [
            {"role": "user", "content": "我昨晚发烧 38.6℃，嗓子痛，吃了布洛芬"},
            {"role": "assistant", "content": "好的，先为你做体温分级并提醒注意事项。"},
        ]
        raw_summary = "同学反馈昨晚开始发烧，已给出宿舍物理降温建议。"
        checked = ensure_summary_key_entities(raw_summary, old_messages)
        self.assertIn("38.6℃", checked)
        self.assertIn("布洛芬", checked)
        self.assertIn("嗓子痛", checked)
        self.assertLessEqual(len(checked), 800)

        long_summary = "摘" * 795
        bounded = ensure_summary_key_entities(long_summary, old_messages, max_length=800)
        self.assertLessEqual(len(bounded), 800)
        self.assertIn("38.6℃", bounded)
        self.assertIn("布洛芬", bounded)

    async def test_summarize_memory_preserves_missing_temp_and_med_automatically(self):
        fake_response = SimpleNamespace(
            content=[TextBlock(type="text", text="同学咨询了退烧护理与校医院门诊安排。")],
            stop_reason="end_turn",
        )
        client = SimpleNamespace(
            base_url="https://example.invalid",
            messages=SimpleNamespace(create=AsyncMock(return_value=fake_response)),
        )
        old_messages = [
            {"role": "user", "content": "我发烧 38.6℃，刚吃了布洛芬"},
            {"role": "assistant", "content": "请多喝水并留意体温变化。"},
        ]
        summary = await summarize_memory(old_messages, "", client, "test-model")
        self.assertIn("38.6℃", summary)
        self.assertIn("布洛芬", summary)


if __name__ == "__main__":
    unittest.main()
