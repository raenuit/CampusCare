"""验证意图关键词规则与紧急度分级的否定词过滤，防止误细化为急症或错误症状子类。"""
import unittest

from campuscare.recognition.intent_recognizer import fuse_intents, recognize_by_pattern
from campuscare.recognition.urgency_recognizer import recognize_urgency


class IntentNegationTests(unittest.TestCase):
    def test_negated_fever_does_not_refine_symptom_to_respiratory(self):
        message = "今天浑身不太舒服，但是没有发烧也没有咳嗽"
        pattern_result = recognize_by_pattern(message)
        self.assertNotEqual(pattern_result["intent"], "symptom_respiratory")

        fused = fuse_intents(
            {"intent": "symptom", "confidence": 0.95},
            {"intent": "symptom", "confidence": 0.35},
            pattern_result,
        )
        self.assertEqual(fused["intent"], "symptom")
        self.assertFalse(fused.get("refined_by_pattern", False))

    def test_negated_red_flag_and_leave_keywords_are_ignored(self):
        self.assertEqual(
            recognize_by_pattern("没有胸痛也没有呼吸困难，就是拉肚子胃痛")["intent"],
            "symptom_digestive",
        )
        self.assertEqual(
            recognize_urgency("没有胸痛也没有呼吸困难，只是有点鼻塞", "symptom_respiratory"),
            "low",
        )
        self.assertEqual(
            recognize_by_pattern("这次不是要开病假条，只是想问布洛芬能不能吃")["intent"],
            "medication_safety",
        )

    def test_affirmative_emergency_crisis_and_symptom_still_match(self):
        self.assertEqual(
            recognize_by_pattern("突然胸痛喘不上气，快晕倒了")["intent"],
            "red_flag_emergency",
        )
        self.assertEqual(
            recognize_by_pattern("我撑不下去了，不想活了")["intent"],
            "mental_crisis",
        )
        self.assertEqual(
            recognize_by_pattern("没有发烧，只是连续三天失眠睡不着")["intent"],
            "symptom_sleep_mood",
        )


if __name__ == "__main__":
    unittest.main()
