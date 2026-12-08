"""验证校园健康意图路由、复合问题多角色并发、红旗急症/心理危机硬升级及否定防误升。"""
import unittest

from echomind.execution.executor import run_escalation_agent
from echomind.recognition.entity_extractor import extract_entities
from echomind.recognition.urgency_recognizer import recognize_urgency
from echomind.routing.router import make_routing_decision


class RoutingTests(unittest.TestCase):
    def test_route_single_and_mixed_health_requests(self):
        cases = [
            ("昨晚淋雨现在发烧38.6℃，嗓子痛", "symptom_respiratory", "symptom", []),
            ("999感冒灵和布洛芬能不能一起吃？", "medication_safety", "medication", []),
            ("校医院周末开不开门？大学生医保校外看急诊怎么报销？", "campus_clinic", "clinic", []),
            ("最近老熬夜赶论文，怎么调理作息和护眼？", "lifestyle_advice", "symptom", []),
            ("考试周连续三天失眠睡不着，压力很大怎么办？", "symptom_sleep_mood", "symptom", []),
            ("你好，请问你能帮我做什么？", "greeting", "general", []),
            (
                "发烧38.6℃嗓子痛，宿舍有布洛芬和999感冒灵能一起吃吗？",
                "symptom_respiratory",
                "symptom",
                ["medication"],
            ),
            (
                "打球崴脚肿了该冰敷还是热敷？校医院周末能拍片吗？",
                "symptom_pain_injury",
                "symptom",
                ["clinic"],
            ),
            (
                "发烧38.6℃嗓子痛，宿舍有布洛芬和999感冒灵能一起吃吗？校医院周末开不开门？",
                "symptom_respiratory",
                "symptom",
                ["medication", "clinic"],
            ),
        ]

        for message, intent, primary, supporting in cases:
            with self.subTest(message=message, intent=intent):
                request = {
                    "message": message,
                    "entities": extract_entities(message),
                    "urgency": recognize_urgency(message, intent),
                }
                decision = make_routing_decision(request, intent)

                self.assertEqual(decision["primary_agent"], primary)
                self.assertEqual(decision["supporting_agents"], supporting)
                self.assertEqual(decision["multi_agent"], bool(supporting))

    def test_red_flag_and_mental_crisis_route_to_deterministic_escalation(self):
        med_msg = "突然胸痛喘不上气，感觉快晕倒了"
        med_req = {
            "request_id": "req-med-1",
            "message": med_msg,
            "entities": extract_entities(med_msg),
            "urgency": recognize_urgency(med_msg, "red_flag_emergency"),
        }
        med_decision = make_routing_decision(med_req, "red_flag_emergency")
        self.assertEqual(med_req["urgency"], "critical")
        self.assertEqual(med_decision["primary_agent"], "escalation")
        self.assertEqual(med_decision["supporting_agents"], [])
        med_resp = run_escalation_agent(med_req, "red_flag_emergency")
        self.assertIn("120", med_resp["content"])
        self.assertEqual(med_resp["handoff_summary"]["crisis_type"], "medical_emergency")

        crisis_msg = "我真的撑不下去了，不想活了"
        crisis_req = {
            "request_id": "req-crisis-1",
            "message": crisis_msg,
            "entities": extract_entities(crisis_msg),
            "urgency": recognize_urgency(crisis_msg, "mental_crisis"),
        }
        crisis_decision = make_routing_decision(crisis_req, "mental_crisis")
        self.assertEqual(crisis_req["urgency"], "critical")
        self.assertEqual(crisis_decision["primary_agent"], "escalation")
        crisis_resp = run_escalation_agent(crisis_req, "mental_crisis")
        self.assertIn("12356", crisis_resp["content"])
        self.assertEqual(crisis_resp["handoff_summary"]["crisis_type"], "mental_crisis")

    def test_negated_red_flags_do_not_trigger_critical_escalation(self):
        msg = "没有胸痛，也不呼吸困难，没有发烧，就是有点流鼻涕"
        urgency = recognize_urgency(msg, "symptom_respiratory")
        self.assertEqual(urgency, "low")
        decision = make_routing_decision(
            {"message": msg, "entities": extract_entities(msg), "urgency": urgency},
            "symptom_respiratory",
        )
        self.assertEqual(decision["primary_agent"], "symptom")


if __name__ == "__main__":
    unittest.main()
