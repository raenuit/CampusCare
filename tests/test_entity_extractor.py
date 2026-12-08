"""验证体温提取与分级、否定症状过滤、药物抽取以及就诊准备工具与消息上下文注入。"""
import json
import unittest

from campuscare.execution.executor import build_agent_messages
from campuscare.execution.tools import check_clinic_visit_info
from campuscare.recognition.entity_extractor import (
    extract_entities,
    extract_medications,
    extract_symptoms,
    extract_temperatures,
    normalize_temperatures,
    parse_temperature,
)


class EntityExtractorTests(unittest.TestCase):
    def test_extracts_temperatures_and_rejects_out_of_range_values(self):
        self.assertEqual(extract_temperatures("昨晚发烧38.6℃，今早降到37.8度"), ["38.6℃", "37.8度"])
        self.assertEqual(extract_temperatures("测了腋温 39.2°C"), ["39.2°C"])
        self.assertEqual(extract_temperatures("室内空调开了 26 度，直角 90 度"), [])
        self.assertEqual(extract_temperatures("刚测体温 37.8℃，没到 40℃ 吧"), ["37.8℃"])
        self.assertEqual(parse_temperature("38.6℃"), {"raw": "38.6℃", "value_c": 38.6, "level": "中度发热"})
        self.assertEqual(parse_temperature("40.2度"), {"raw": "40.2度", "value_c": 40.2, "level": "超高热"})
        self.assertIsNone(parse_temperature("25度"))

    def test_extracts_affirmative_symptoms_and_ignores_negated_ones(self):
        symptoms = extract_symptoms("没有胸痛也没有呼吸困难，就是发烧、嗓子痛和咳嗽")
        self.assertIn("发烧", symptoms)
        self.assertIn("嗓子痛", symptoms)
        self.assertIn("咳嗽", symptoms)
        self.assertNotIn("胸痛", symptoms)
        self.assertNotIn("呼吸困难", symptoms)

    def test_extracts_medications_without_substring_duplication(self):
        meds = extract_medications("宿舍有 999感冒灵 和 布洛芬，刚才还想喝藿香正气水")
        self.assertEqual(meds, ["999感冒灵", "布洛芬", "藿香正气水"])

    def test_clinic_tool_and_agent_messages_include_normalized_temperatures(self):
        entities = extract_entities("昨晚开始发烧 38.6℃，吃了布洛芬")
        self.assertEqual(entities["temperature"], ["38.6℃"])
        self.assertEqual(entities["medication"], ["布洛芬"])
        self.assertEqual(
            normalize_temperatures(entities["temperature"]),
            [{"raw": "38.6℃", "value_c": 38.6, "level": "中度发热"}],
        )

        visit_check = check_clinic_visit_info(entities, has_allergy_info=False)
        self.assertEqual(visit_check["missing_fields"], ["allergy_info"])
        self.assertEqual(
            visit_check["normalized_temperatures"],
            [{"raw": "38.6℃", "value_c": 38.6, "level": "中度发热"}],
        )

        messages = build_agent_messages({
            "history": [],
            "message": "昨晚开始发烧 38.6℃，吃了布洛芬",
            "entities": entities,
        })
        user_content = messages[-1]["content"]
        self.assertIn("normalized_temperatures", user_content)
        self.assertIn('"value_c": 38.6', user_content)
        self.assertIn('"level": "中度发热"', user_content)
        self.assertNotIn("normalized_temperatures", entities)
        self.assertEqual(json.loads(json.dumps(entities["temperature"])), ["38.6℃"])


if __name__ == "__main__":
    unittest.main()
