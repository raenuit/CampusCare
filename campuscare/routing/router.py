"""多角色校园健康适配评分、主辅角色路由（1 轻量导诊 + 3 专业角色）与红旗急症/危机升级决策。"""

SYMPTOM_INTENTS = (
    "symptom",
    "symptom_respiratory",
    "symptom_digestive",
    "symptom_pain_injury",
    "symptom_skin_allergy",
    "symptom_sleep_mood",
    "lifestyle_advice",
)
MEDICATION_INTENTS = (
    "medication",
    "medication_safety",
)
CLINIC_INTENTS = (
    "clinic",
    "campus_clinic",
    "insurance_leave",
)
GENERAL_INTENTS = (
    "general_query",
    "greeting",
    "feedback",
    "other",
)
ESCALATION_INTENTS = (
    "emergency",
    "red_flag_emergency",
    "mental_crisis",
    "human_help",
)

_SYMPTOM_KEYWORDS = (
    "发烧", "发热", "感冒", "咳嗽", "嗓子痛", "咽痛", "头痛", "头疼", "头晕",
    "腹痛", "肚子痛", "胃痛", "拉肚子", "腹泻", "呕吐", "恶心", "痛经",
    "崴脚", "扭伤", "擦伤", "烫伤", "皮疹", "过敏", "痒",
    "失眠", "睡不着", "熬夜", "作息", "护眼", "眼干", "眼酸", "焦虑", "情绪低落", "压力", "疲惫",
)
_MEDICATION_KEYWORDS = (
    "布洛芬", "对乙酰氨基酚", "扑热息痛", "泰诺", "感冒灵", "连花清瘟", "白加黑",
    "维c银翘片", "头孢", "阿莫西林", "甲硝唑", "藿香正气", "蒙脱石散", "氯雷他定",
    "西替利嗪", "阿司匹林", "安眠药", "褪黑素", "一起吃", "混吃", "退烧药",
    "感冒药", "止痛药", "消炎药", "抗生素", "吃什么药", "用药", "副作用", "禁忌",
)
_CLINIC_KEYWORDS = (
    "校医院", "挂号", "哪个科", "科室", "门诊", "夜诊", "拍片", "体检", "疫苗",
    "心理中心", "医保", "报销", "转诊", "病假", "缓考", "诊断证明", "建休单", "校园卡",
)
_GENERAL_KEYWORDS = ("你好", "您好", "谢谢", "感谢", "咨询", "帮助", "你能做什么")


_MED_MASK_TERMS = ("999感冒灵", "感冒灵", "感冒药", "退烧药", "止痛药", "消炎药", "安眠药", "抗过敏药")


def _mask_med_words_for_symptom(text: str) -> str:
    masked = text
    for term in _MED_MASK_TERMS:
        masked = masked.replace(term, " ")
    return masked


def score_agents(request: dict, intent: str) -> dict[str, float]:
    """结合识别意图、关键词与结构化健康字段，计算四个普通角色的业务适配分。"""
    message = request["message"].lower()
    symptom_message = _mask_med_words_for_symptom(message)
    scores = {"general": 0.1, "symptom": 0.0, "medication": 0.0, "clinic": 0.0}

    if intent in GENERAL_INTENTS:
        scores["general"] += 0.55
    if intent in SYMPTOM_INTENTS:
        scores["symptom"] += 0.75
    if intent in MEDICATION_INTENTS:
        scores["medication"] += 0.75
    if intent in CLINIC_INTENTS:
        scores["clinic"] += 0.75

    symptom_hits = sum(1 for keyword in _SYMPTOM_KEYWORDS if keyword in symptom_message)
    med_hits = sum(1 for keyword in _MEDICATION_KEYWORDS if keyword in message)
    clinic_hits = sum(1 for keyword in _CLINIC_KEYWORDS if keyword in message)
    general_hits = sum(1 for keyword in _GENERAL_KEYWORDS if keyword in message)

    scores["symptom"] += min(0.45, symptom_hits * 0.18)
    scores["medication"] += min(0.45, med_hits * 0.18)
    scores["clinic"] += min(0.45, clinic_hits * 0.18)
    scores["general"] += min(0.35, general_hits * 0.12)

    entities = request.get("entities") or {}
    if entities.get("temperature") or entities.get("symptom"):
        scores["symptom"] += 0.2
    if entities.get("medication"):
        scores["medication"] += 0.2
    if entities.get("duration") and not entities.get("medication"):
        scores["symptom"] += 0.05

    return {agent: round(score, 3) for agent, score in scores.items()}


def route_primary_agent(intent: str, urgency: str, scores: dict | None = None) -> str:
    """选择主处理角色：危急症状/心理危机或人工求助优先走 escalation，否则选择适配分最高的角色。"""
    if urgency == "critical" or intent in ESCALATION_INTENTS:
        return "escalation"

    if scores is not None:
        return max(scores, key=scores.get) if scores else "general"

    if intent in SYMPTOM_INTENTS:
        return "symptom"
    if intent in MEDICATION_INTENTS:
        return "medication"
    if intent in CLINIC_INTENTS:
        return "clinic"
    return "general"


def select_supporting_agents(
    request: dict, intent: str, primary_agent: str, scores: dict | None = None
) -> list[str]:
    """针对复合健康问题选择协作辅助角色（支持症状+用药、症状+校医院、用药+校医院或三方协同；急症分支不并发）。"""
    if primary_agent == "escalation":
        return []

    message = request["message"].lower()
    symptom_message = _mask_med_words_for_symptom(message)
    entities = request.get("entities") or {}
    targets = []

    if (
        intent in SYMPTOM_INTENTS
        or entities.get("temperature")
        or any(keyword in symptom_message for keyword in _SYMPTOM_KEYWORDS)
    ):
        targets.append("symptom")

    if (
        intent in MEDICATION_INTENTS
        or entities.get("medication")
        or any(keyword in message for keyword in _MEDICATION_KEYWORDS)
    ):
        targets.append("medication")

    if (
        intent in CLINIC_INTENTS
        or any(keyword in message for keyword in _CLINIC_KEYWORDS)
    ):
        targets.append("clinic")

    supporting_agents = [agent for agent in targets if agent != primary_agent]
    if supporting_agents or scores is None:
        return supporting_agents

    primary_score = scores.get(primary_agent, 0.0)
    ordered_scores = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    for agent, score in ordered_scores:
        if (
            agent in ("symptom", "medication", "clinic")
            and agent != primary_agent
            and score >= 0.45
            and score >= primary_score * 0.55
        ):
            supporting_agents.append(agent)
    return supporting_agents


def make_routing_decision(request: dict, intent: str) -> dict:
    """生成完整路由决策（主角色、辅助角色列表、各角色适配分、理由与置信度）。"""
    scores = score_agents(request, intent)
    primary_agent = route_primary_agent(intent, request["urgency"], scores)
    supporting_agents = select_supporting_agents(request, intent, primary_agent, scores)

    if request["urgency"] == "critical":
        reason = "紧急度为 critical，触发红旗急症/危机预警升级路由"
        confidence = 1.0
    elif primary_agent == "escalation":
        reason = f"意图为 {intent}，触发紧急求助升级路由"
        confidence = max(request.get("intent_confidence", 0.0), 0.8)
    else:
        score_text = ", ".join(f"{role}={score:.2f}" for role, score in scores.items())
        supporting_text = ", ".join(supporting_agents) or "none"
        group = request.get("intent_group", "unknown")
        reason = f"intent={intent}, group={group}, primary={primary_agent}, supporting={supporting_text}, scores=[{score_text}]"
        confidence = round(min(scores[primary_agent], 1.0), 3)

    return {
        "primary_agent": primary_agent,
        "supporting_agents": supporting_agents,
        "scores": scores,
        "multi_agent": bool(supporting_agents),
        "routing_reason": reason,
        "routing_confidence": confidence,
    }
