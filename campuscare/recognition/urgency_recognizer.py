"""基于关键词（含否定表达消除）、体温阈值与意图类别的校园健康紧急度分级。"""
import re

from campuscare.recognition.entity_extractor import extract_temperatures, normalize_temperatures

_CLAUSE_SPLIT_PATTERN = re.compile(r"[，,。！？!?;；\n]")
_NEGATION_PREFIX_PATTERN = re.compile(
    r"(?:没有|没出现|没感觉|未出现|未见|无明显|不伴|不觉得|不算|并不|没那么|暂不|无需|无须|非|未|无|不是|没|不|"
    r"\bno\s+|\bnot\s+|\bisn't\s+|\bis not\s+|\bwithout\s+)"
)


def _has_affirmative_keyword(text: str, keyword: str) -> bool:
    """检查紧急词是否在非否定语境下命中（同一子句内前 10 个字符有否定词时忽略）。"""
    needle = keyword.lower()
    start = 0
    while True:
        if needle.isascii():
            match = re.search(rf"(?<![a-z]){re.escape(needle)}(?![a-z])", text[start:])
            if match is None:
                return False
            pos = start + match.start()
            next_start = start + match.end()
        else:
            pos = text.find(needle, start)
            if pos == -1:
                return False
            next_start = pos + len(needle)

        window_start = max(0, pos - 10)
        prefix = text[window_start:pos]
        clause_parts = _CLAUSE_SPLIT_PATTERN.split(prefix)
        clause_prefix = clause_parts[-1] if clause_parts else prefix
        if not _NEGATION_PREFIX_PATTERN.search(clause_prefix):
            return True
        start = next_start


def recognize_urgency(message: str, intent: str, *, use_critical_rules: bool = True) -> str:
    """结合意图、体温阈值与关键词评估紧急程度，返回 critical、high、medium 或 low。

    默认 use_critical_rules=True（适用于大模型失败兜底或离线规则模式）；
    当大模型意图识别正常工作时，编排层传入 use_critical_rules=False，由大模型意图主导 critical 升级，避免纯科普/转述误报。
    """
    if intent in ("red_flag_emergency", "mental_crisis"):
        return "critical"

    text = message.lower()

    urgency_keywords = {
        "critical": [
            "胸痛", "心前区痛", "呼吸困难", "喘不上气", "透不过气", "窒息",
            "昏迷", "晕厥", "晕倒", "意识模糊", "叫不醒", "抽搐", "惊厥",
            "口唇发紫", "嘴唇发紫", "大出血", "吐血", "呕血", "便血", "黑便",
            "柏油样便", "喷射状呕吐", "喉头水肿", "过敏性休克", "颈项强直",
            "120", "救护车", "抢救",
            "不想活", "活不下去了", "轻生", "自杀", "自残", "伤害自己", "割腕", "跳楼", "结束生命",
            "紧急", "emergency", "urgent", "asap",
        ],
        "high": [
            "高烧", "高热", "剧烈腹痛", "右下腹痛", "剧烈头痛", "雷击样头痛",
            "喝不下水", "无法进水", "脱水", "无尿", "出血不止", "骨折", "畸形",
            "嘴唇肿", "眼皮肿", "声音嘶哑", "双硫仑", "吃过量", "吃错了药",
            "急诊", "立刻", "马上", "尽快", "hurry", "now",
        ],
        "medium": [
            "三天", "3天", "好几天", "一直不退", "退不下来", "越来越重", "加重",
            "扩散", "两周", "整夜睡不着", "这周", "soon", "快点",
        ],
    }

    temperatures = normalize_temperatures(extract_temperatures(message))
    max_temp = max((item["value_c"] for item in temperatures), default=0.0)
    if use_critical_rules:
        if max_temp >= 40.0:
            return "critical"

        for keyword in urgency_keywords["critical"]:
            if _has_affirmative_keyword(text, keyword):
                return "critical"

    if max_temp >= 39.0:
        return "high"

    for keyword in urgency_keywords["high"]:
        if _has_affirmative_keyword(text, keyword):
            return "high"

    if intent == "human_help":
        return "high"

    for keyword in urgency_keywords["medium"]:
        if _has_affirmative_keyword(text, keyword):
            return "medium"

    return "low"
