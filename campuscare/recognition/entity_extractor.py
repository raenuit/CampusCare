"""从同学消息中提取结构化校园健康字段（体温、持续时长、症状、药物、日期）及体温规范化。"""
from datetime import date
import re

_CLAUSE_SPLIT_PATTERN = re.compile(r"[，,。！？!?;；\n]")
_NEGATION_PREFIX_PATTERN = re.compile(
    r"(?:没有|没出现|没看到|没遇到|没发生|没感觉|不伴|无明显|未能|未出现|未|无|不是|并非|不算|不要|不用|不需要|别|没|不|\bno\s+|\bnot\s+|\bwithout\s+)"
)

_SYMPTOM_LEXICON = (
    "呼吸困难", "喘不上气", "透不过气", "意识模糊", "口唇发紫", "嘴唇发紫",
    "喷射状呕吐", "剧烈头痛", "剧烈腹痛", "右下腹痛", "喉头水肿", "过敏性休克",
    "大出血", "发高烧", "高烧", "高热", "低烧", "低热", "发烧", "发热",
    "寒战", "发冷", "咳嗽", "咳痰", "嗓子痛", "喉咙痛", "咽痛", "咽干",
    "鼻塞", "流鼻涕", "打喷嚏", "感冒", "头痛", "头疼", "偏头痛", "头晕",
    "晕厥", "晕倒", "胸痛", "胸闷", "心慌", "心悸", "腹痛", "肚子痛", "肚子疼",
    "胃痛", "胃疼", "胃胀", "反酸", "烧心", "腹泻", "拉肚子", "呕吐", "恶心",
    "吐血", "呕血", "便血", "黑便", "痛经", "牙痛", "牙疼", "肌肉酸痛",
    "全身酸痛", "乏力", "扭伤", "崴脚", "拉伤", "擦伤", "烫伤", "割伤", "骨折",
    "皮疹", "起疹子", "荨麻疹", "瘙痒", "过敏", "红肿", "抽搐", "失眠",
    "睡不着", "早醒", "多梦", "焦虑", "紧张", "情绪低落", "抑郁", "崩溃",
    "眼干", "眼酸", "视物模糊",
)

_MEDICATION_LEXICON = (
    "对乙酰氨基酚", "扑热息痛", "布洛芬", "999感冒灵", "感冒灵", "白加黑",
    "维C银翘片", "维c银翘片", "泰诺", "感康", "快克", "连花清瘟", "板蓝根",
    "阿司匹林", "萘普生", "双氯芬酸钠", "洛索洛芬", "芬必得", "散利痛",
    "头孢克肟", "头孢呋辛", "头孢氨苄", "头孢", "阿莫西林", "甲硝唑", "替硝唑",
    "奥硝唑", "左氧氟沙星", "阿奇霉素", "蒙脱石散", "口服补液盐", "黄连素",
    "藿香正气水", "藿香正气胶囊", "藿香正气液", "铝碳酸镁", "奥美拉唑",
    "氯雷他定", "西替利嗪", "扑尔敏", "褪黑素", "安眠药", "右佐匹克隆",
    "退烧药", "止痛药", "感冒药", "消炎药", "抗生素",
)


def _has_affirmative_mention(text: str, term: str) -> bool:
    """检查词条是否在非否定语境中出现（同一子句内前 8 个字符存在否定词时忽略）。"""
    needle = term.lower()
    if not needle:
        return False
    lowered = text.lower()
    start = 0
    while True:
        pos = lowered.find(needle, start)
        if pos == -1:
            return False
        window_start = max(0, pos - 8)
        prefix = lowered[window_start:pos]
        clause_parts = _CLAUSE_SPLIT_PATTERN.split(prefix)
        clause_prefix = clause_parts[-1] if clause_parts else prefix
        if not _NEGATION_PREFIX_PATTERN.search(clause_prefix):
            return True
        start = pos + len(needle)


def extract_temperatures(message: str) -> list[str]:
    """提取非否定语境下合理人体体温范围（34.0–43.0℃）的体温原文，按出现顺序去重。"""
    pattern = r"(?<![0-9.])([34][0-9](?:\.[0-9]{1,2})?)\s*(?:℃|°\s*[cC]|度)"
    matches = []
    for match in re.finditer(pattern, message):
        pos = match.start()
        window_start = max(0, pos - 8)
        prefix = message[window_start:pos].lower()
        clause_parts = _CLAUSE_SPLIT_PATTERN.split(prefix)
        clause_prefix = clause_parts[-1] if clause_parts else prefix
        if _NEGATION_PREFIX_PATTERN.search(clause_prefix):
            continue
        raw = match.group(0).strip()
        value = float(match.group(1))
        if 34.0 <= value <= 43.0:
            matches.append(raw)
    return list(dict.fromkeys(matches))


def parse_temperature(text: str) -> dict | None:
    """将体温原文解析为标准摄氏度数值与腋温分级；无法解析时返回 None。"""
    raw = text.strip()
    if not raw:
        return None
    number_match = re.search(r"[0-9]+(?:\.[0-9]{1,2})?", raw)
    if not number_match:
        return None
    value = round(float(number_match.group(0)), 1)
    if not (34.0 <= value <= 43.0):
        return None

    if value < 36.0:
        level = "偏低"
    elif value <= 37.2:
        level = "正常"
    elif value <= 38.0:
        level = "低热"
    elif value <= 39.0:
        level = "中度发热"
    elif value <= 40.0:
        level = "高热"
    else:
        level = "超高热"

    return {
        "raw": raw,
        "value_c": value,
        "level": level,
    }


def normalize_temperatures(temperatures: list[str]) -> list[dict]:
    """批量规范化提取出的体温原文，供症状评估工具与提示词上下文直接读取。"""
    normalized = []
    for item in temperatures:
        parsed = parse_temperature(item)
        if parsed is not None:
            normalized.append(parsed)
    return normalized


def extract_durations(message: str) -> list[str]:
    """提取发病或不适持续时长表达，保留原文并去重。"""
    pattern = (
        r"(?:昨晚开始|昨晚到现在|从昨晚|今天早上开始|一整个晚上|整夜|通宵|好几天|这几天|连续几天|半天|"
        r"(?:持续|已经|大概|快|超过|将近|连续)?\s*(?:[0-9]+(?:\.[0-9]+)?|[一二两三四五六七八九十半]+)\s*"
        r"(?:个?小时|分钟|天|晚|夜|周|个?星期|个?月))"
    )
    found = [match.group(0).strip() for match in re.finditer(pattern, message)]
    return list(dict.fromkeys(item for item in found if item))


def _mask_medication_mentions(text: str) -> str:
    """屏蔽常见药物名称（如“999感冒灵”“感冒药”），避免其中的字词被误判为症状。"""
    masked = text
    for term in sorted(_MEDICATION_LEXICON, key=len, reverse=True):
        masked = re.sub(re.escape(term), " ", masked, flags=re.IGNORECASE)
    return masked


def extract_symptoms(message: str) -> list[str]:
    """在非否定语境下提取用户消息中的常见身体与情绪不适症状（忽略药名子串误命中）。"""
    cleaned = _mask_medication_mentions(message)
    matched: list[str] = []
    for term in _SYMPTOM_LEXICON:
        if any(term in existing for existing in matched):
            continue
        if _has_affirmative_mention(cleaned, term):
            matched.append(term)
    return matched


def extract_medications(message: str) -> list[str]:
    """提取用户消息中提到的常见药物名称（自动合并重叠子串，按出现顺序去重）。"""
    lowered = message.lower()
    hits: list[tuple[int, str]] = []
    occupied_spans: list[tuple[int, int]] = []
    for term in sorted(_MEDICATION_LEXICON, key=len, reverse=True):
        needle = term.lower()
        pos = lowered.find(needle)
        if pos == -1:
            continue
        end = pos + len(needle)
        if any(not (end <= s or pos >= e) for s, e in occupied_spans):
            continue
        occupied_spans.append((pos, end))
        hits.append((pos, term))
    hits.sort(key=lambda item: item[0])
    return list(dict.fromkeys(term for _, term in hits))


def extract_dates(message: str) -> list[str]:
    """提取常见相对日期与合法公历年月日，保留原文表述。"""
    relative_dates = ("今天", "明天", "昨天", "昨晚", "今早", "本周", "这周", "下周")
    pattern = (
        r"今天|明天|昨天|昨晚|今早|本周|这周|下周|"
        r"(?<![0-9])[0-9]{4}(?:[-/.][0-9]{1,2}[-/.][0-9]{1,2}|年[0-9]{1,2}月[0-9]{1,2}日?)(?![0-9])"
    )
    candidates = re.findall(pattern, message)
    dates = []
    for candidate in candidates:
        if candidate not in relative_dates:
            numbers = re.findall(r"[0-9]+", candidate)
            year, month, day = [int(number) for number in numbers]
            try:
                date(year, month, day)
            except ValueError:
                continue
        dates.append(candidate)
    return list(dict.fromkeys(dates))


def extract_entities(message: str) -> dict[str, list[str]]:
    """统一提取单条同学消息中的体温、持续时长、症状、药物与日期。"""
    return {
        "temperature": extract_temperatures(message),
        "duration": extract_durations(message),
        "symptom": extract_symptoms(message),
        "medication": extract_medications(message),
        "date": extract_dates(message),
    }
