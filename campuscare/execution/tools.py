"""角色本地健康安全工具集、JSON Schema 结构化参数校验、工具熔断器与调用明细记录。"""
import asyncio
from copy import deepcopy
from functools import partial
from inspect import isawaitable
import json
from math import isfinite
from time import monotonic, perf_counter

from campuscare.knowledge.rag_pipeline import lookup_knowledge_cache, search_knowledge
from campuscare.recognition.entity_extractor import normalize_temperatures

_ACETAMINOPHEN_MEDS = (
    "对乙酰氨基酚", "扑热息痛", "泰诺", "999感冒灵", "感冒灵",
    "白加黑", "维c银翘片", "感康", "快克", "散利痛",
)
_NSAID_MEDS = ("布洛芬", "芬必得", "阿司匹林", "萘普生", "双氯芬酸钠", "洛索洛芬")
_DISULFIRAM_MEDS = ("头孢", "甲硝唑", "替硝唑", "奥硝唑")
_RX_ANTIBIOTICS = ("头孢", "阿莫西林", "甲硝唑", "替硝唑", "奥硝唑", "左氧氟沙星", "阿奇霉素")
_ALCOHOL_ITEMS = ("酒", "啤酒", "白酒", "红酒", "酒精", "藿香正气水")
_MENTAL_CRISIS_HINTS = (
    "不想活", "活不下去了", "轻生", "自杀", "自残", "伤害自己", "割腕", "跳楼", "结束生命",
)


async def search_knowledge_base(
    query: str,
    client,
    model: str,
    cache: dict,
    *,
    retriever=None,
    top_k: int = 3,
    locks=None,
) -> dict:
    """执行 RAG 检索流程，返回相关校园健康知识片段与执行状态。"""
    query = query.strip()
    if not 1 <= len(query) <= 2000:
        return {"success": False, "error": "query 必须是1到2000字符的非空文本", "results": []}

    results = await search_knowledge(
        query, client, model, cache, retriever=retriever, top_k=top_k, locks=locks,
    )
    if not results:
        return {"success": False, "query": query, "error": "未找到知识片段", "results": []}

    return {"success": True, "query": query, "top_k": top_k, "results": results}


def build_knowledge_tool(
    client,
    model: str,
    cache: dict,
    *,
    retriever=None,
    breaker=None,
    locks=None,
) -> dict:
    """构建绑定当前会话检索器与缓存的知识库检索工具定义。"""
    def read_cache(query: str, top_k: int = 3) -> dict | None:
        query = query.strip()
        if not query or type(top_k) is not int or retriever is None:
            return None
        _, matches = lookup_knowledge_cache(query, model, cache, top_k=top_k)
        if matches is None:
            return None
        return {"success": True, "query": query, "top_k": top_k, "results": matches, "cached": True}

    return {
        "name": "search_knowledge_base",
        "description": "按症状、用药或校园就医关键词检索健康知识库，返回相关片段、来源和片段编号。",
        "timeout_s": 60.0,
        "breaker": breaker,
        "read_cache": read_cache,
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1, "maxLength": 2000},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "description": "最多返回的片段数，默认3条"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "handler": partial(
            search_knowledge_base,
            client=client,
            model=model,
            cache=cache,
            retriever=retriever,
            locks=locks,
        ),
    }


def assess_fever_level(temperature_c: float, duration_hours: float = 0.0) -> dict:
    """按成人腋温标准对体温进行确定性分级，并返回观察要点与就医阈值（非临床诊断）。"""
    temp = round(float(temperature_c), 1)
    hours = round(float(duration_hours), 1)
    if not isfinite(temp) or not (34.0 <= temp <= 43.0):
        raise ValueError("temperature_c 必须是 34.0 到 43.0 之间的有限摄氏度数值")
    if not isfinite(hours) or hours < 0:
        raise ValueError("duration_hours 必须是大于等于 0 的有限数字")

    if temp < 36.0:
        level = "偏低"
        recommendation = "请复测体温并确认体温计夹紧；若伴寒战、意识淡漠或明显乏力建议尽快就医。"
        seek_care = "observe_or_visit"
    elif temp <= 37.2:
        level = "正常"
        recommendation = "腋温处于常规正常范围，若仍感不适可结合其他伴随症状观察。"
        seek_care = "self_care"
    elif temp <= 38.0:
        level = "低热"
        recommendation = "以多喝温水、充分休息和观察为主；若持续超过72小时不退或伴明显加重请去校医院。"
        seek_care = "visit_clinic" if hours >= 72 else "self_care"
    elif temp <= 39.0:
        level = "中度发热"
        recommendation = "注意补充水分与合理物理降温（避免酒精擦浴或强行捂汗）；若超过38.5℃且明显难受可核对说明书考虑单方退烧药。"
        seek_care = "visit_clinic" if hours >= 48 else "observe_close"
    elif temp <= 40.0:
        level = "高热"
        recommendation = "属于高热，耗水快，建议密切监测精神状态并尽快前往校医院或医院发热门诊；持续超24小时不退务必及时就医。"
        seek_care = "urgent_visit"
    else:
        level = "超高热"
        recommendation = "属于急症红线，请立即请室友陪同前往急诊或拨打120，切勿在宿舍硬扛。"
        seek_care = "emergency"

    return {
        "temperature_c": temp,
        "duration_hours": hours,
        "level": level,
        "seek_care_level": seek_care,
        "recommendation": recommendation,
        "red_flags": ["呼吸困难或胸痛", "意识模糊或抽搐", "持续高热不退", "口唇发紫或皮疹迅速扩散"],
        "is_medical_diagnosis": False,
    }


def build_care_checklist(category: str, duration_known: bool = False) -> dict:
    """根据常见校园不适类别生成结构化安全护理步骤与就医观察清单。"""
    key = category.strip().lower()
    checklists = {
        "respiratory": [
            "测量并记录体温与测量时间",
            "少量多次饮用温开水，保持宿舍通风并注意佩戴口罩",
            "避免酒精擦浴或捂汗，咽痛可用温淡盐水漱口",
            "密切观察是否出现呼吸困难、胸痛或持续高热不退",
        ],
        "digestive": [
            "少量多次补充口服补液盐或温淡盐糖水，重点防脱水",
            "饮食暂选白粥、烂面条等清淡流食，避开生冷油腻与乳制品",
            "未明确腹痛原因前不要随意热敷或自行服强效止痛药",
            "警惕剧烈右下腹痛、呕血黑便或超过6–8小时无尿",
        ],
        "pain_injury": [
            "若是运动扭伤，24–48小时内遵循 RICE 原则（制动、间隔冰敷、加压、抬高），切勿热敷揉搓",
            "若是轻度烫伤，立刻流动凉水冲洗15–20分钟，切勿涂牙膏或挑破水泡",
            "紧张性头痛或痛经注意休息保暖；突发雷击样剧烈头痛或疑似骨折立即就医",
        ],
        "skin_allergy": [
            "尽量避免搔抓患处，排查近期新接触食物、药物或洗护用品",
            "保持患处清洁凉爽，不要随意混用多种激素或偏方药膏",
            "一旦出现嘴唇/眼睑迅速肿胀、声音嘶哑或呼吸困难立刻拨打120",
        ],
        "sleep_mood": [
            "固定早晨起床时间，午睡不超过20–30分钟，睡前1小时远离强刺激屏幕与咖啡因",
            "躺床超过20–30分钟睡不着时可起身做舒缓拉伸或4-7-8呼吸练习",
            "情绪紧绷时可做5-4-3-2-1感官安定练习，并将焦虑任务拆解为15分钟小步骤",
            "持续超两周失眠或情绪低落建议预约学校心理中心；遇危机念头立即拨打12356",
        ],
        "lifestyle": [
            "避免继续强撑熬夜，及时补水并安排短时闭目休息（遵循20-20-20护眼法）",
            "熬夜次日午睡控制在20–30分钟且在15:00前完成，避免进一步打乱夜眠节律",
            "饮食清淡规律，减少高糖高油夜宵与睡前浓茶、咖啡、功能饮料",
            "若熬夜后伴明显胸闷、持续心悸或眼前发黑晕厥前兆，立即停止活动并就医",
        ],
    }
    steps = list(checklists.get(key, [
        "记录核心不适部位、性质、变化趋势及诱因",
        "先保证休息与补水，避免自行混吃多种不明药物",
        "如症状持续加重或出现呼吸困难、胸痛、晕厥等危险信号立即就医",
    ]))
    if not duration_known:
        steps.append("补充说明不适已持续多久，便于判断是否需要尽快去校医院")
    return {
        "category": key or "general",
        "duration_known": duration_known,
        "care_steps": steps,
        "is_medical_diagnosis": False,
    }


def _matches_any(med: str, keywords: tuple[str, ...]) -> bool:
    lowered = med.lower()
    return any(token in lowered for token in keywords)


def check_medication_overlap(medications: list[str], alcohol_involved: bool = False) -> dict:
    """确定性核查宿舍常见药物组合的成分叠加、酒精禁忌与处方药边界提醒。"""
    cleaned = [item.strip() for item in medications if isinstance(item, str) and item.strip()]
    unique_meds = list(dict.fromkeys(cleaned))

    acetaminophen_hits = [m for m in unique_meds if _matches_any(m, _ACETAMINOPHEN_MEDS)]
    nsaid_hits = [m for m in unique_meds if _matches_any(m, _NSAID_MEDS)]
    disulfiram_hits = [m for m in unique_meds if _matches_any(m, _DISULFIRAM_MEDS)]
    rx_hits = [m for m in unique_meds if _matches_any(m, _RX_ANTIBIOTICS)]
    alcohol_hits = [m for m in unique_meds if _matches_any(m, _ALCOHOL_ITEMS)]
    has_smecta = any("蒙脱石散" in m for m in unique_meds)

    warnings = []
    risk_level = "low"

    if disulfiram_hits and (alcohol_involved or alcohol_hits):
        risk_level = "critical"
        warnings.append(
            f"严重禁忌：{'、'.join(disulfiram_hits)} 与酒精/含乙醇制品（如传统酊剂型藿香正气水）同用存在双硫仑样反应风险，服药期间及停药后至少7天严禁接触酒精。"
        )
    if len(acetaminophen_hits) >= 2:
        risk_level = "high" if risk_level != "critical" else risk_level
        warnings.append(
            f"重复成分高风险：{'、'.join(acetaminophen_hits)} 均可能含有对乙酰氨基酚，切勿叠加服用，以免单日超量引发急性肝损伤。"
        )
    if len(nsaid_hits) >= 2:
        risk_level = "high" if risk_level != "critical" else risk_level
        warnings.append(
            f"同类叠加高风险：{'、'.join(nsaid_hits)} 同属非甾体抗炎药（NSAIDs），不要同时服用，以免增加胃出血与肾脏负担。"
        )
    if nsaid_hits and acetaminophen_hits:
        if risk_level == "low":
            risk_level = "medium"
        warnings.append(
            f"联用提醒：{'、'.join(nsaid_hits)} 与含解热镇痛成分的 {'、'.join(acetaminophen_hits)} 不建议常规自行同时或交替混吃，请先核对说明书成分表并咨询药师或医生。"
        )
    if rx_hits:
        if risk_level == "low":
            risk_level = "medium"
        warnings.append(
            f"处方药提醒：{'、'.join(rx_hits)} 属于处方抗生素，仅对细菌感染有效、对普通病毒感冒无效，须由医生确诊后遵医嘱规范使用。"
        )
    if has_smecta and len(unique_meds) >= 2:
        warnings.append("服药间隔提醒：蒙脱石散具有强吸附性，通常需与其他口服药物至少间隔1–2小时。")

    return {
        "medications_checked": unique_meds,
        "alcohol_involved": alcohol_involved or bool(alcohol_hits),
        "risk_level": risk_level,
        "warnings": warnings,
        "can_prescribe": False,
        "note": "仅基于常见药物成分规则做安全提醒，不替代医师或药师处方意见，用药前务必核对药品说明书与个人过敏史。",
    }


def check_medication_contraindications(
    medications: list[str],
    conditions: list[str] | None = None,
    *,
    profile: dict | None = None,
) -> dict:
    """结合同学明确提到的过敏史/基础病（及健康画像中已核验记录）核查常见药物禁忌提醒。"""
    cleaned_meds = list(dict.fromkeys(m.strip() for m in medications if isinstance(m, str) and m.strip()))
    profile_entities = (profile or {}).get("entities") or {}
    merged_conditions = list(dict.fromkeys(
        [
            *(c.strip() for c in (conditions or []) if isinstance(c, str) and c.strip()),
            *(c.strip() for c in profile_entities.get("过敏与禁忌", []) if isinstance(c, str) and c.strip()),
            *(c.strip() for c in profile_entities.get("既往关注", []) if isinstance(c, str) and c.strip()),
        ]
    ))
    cond_text = " ".join(merged_conditions).lower()

    alerts = []
    for med in cleaned_meds:
        lowered = med.lower()
        if any(k in lowered for k in _NSAID_MEDS):
            if any(k in cond_text for k in ("胃", "溃疡", "消化道出血", "哮喘", "布洛芬过敏", "阿司匹林过敏", "肾")):
                alerts.append(
                    f"慎用/禁忌提醒：{med} 属于非甾体抗炎药（NSAIDs），若存在胃不好/消化道溃疡、哮喘、肾功能异常或相关药物过敏史，请避免自行服用并咨询医生或药师。"
                )
        if any(k in lowered for k in _ACETAMINOPHEN_MEDS):
            if any(k in cond_text for k in ("肝", "饮酒", "喝酒", "对乙酰氨基酚过敏")):
                alerts.append(
                    f"慎用/禁忌提醒：{med} 可能含对乙酰氨基酚，肝功能异常、近期大量饮酒或相关过敏者须慎用并遵医嘱。"
                )
        if any(k in lowered for k in ("头孢", "阿莫西林")):
            if any(k in cond_text for k in ("青霉素过敏", "头孢过敏", "β-内酰胺", "β内酰胺")):
                alerts.append(
                    f"高危过敏提醒：存在青霉素/头孢类过敏记录，切勿自行服用 {med}，就医时务必主动向医生说明过敏史。"
                )
        if any(k in lowered for k in ("氯雷他定", "西替利嗪", "扑尔敏")):
            if any(k in cond_text for k in ("考试", "开车", "骑车", "实验")):
                alerts.append(
                    f"嗜睡提示：{med} 等抗过敏药仍可能引起部分人轻度困倦，服药后进行骑行、精密实验或考试前请留意自身反应。"
                )

    return {
        "medications_checked": cleaned_meds,
        "conditions_considered": merged_conditions,
        "has_contraindication_alert": bool(alerts),
        "alerts": alerts,
        "can_prescribe": False,
        "note": "仅作常见药物过敏与基础病禁忌规则提醒，不能替代医生面诊或药师处方审核，用药前务必核对说明书。",
    }


def recommend_clinic_department(symptom_summary: str, is_urgent: bool = False) -> dict:
    """根据症状关键词给出校医院常见挂号科室参考及就诊准备提示（通用高校模板）。"""
    text = symptom_summary.lower().strip()
    if is_urgent or any(k in text for k in ("胸痛", "呼吸困难", "晕厥", "大出血", "40", "抽搐")):
        departments = ["急诊科 / 立即拨打 120"]
        note = "如属急危重症请勿普通排队挂号，直接走急诊或拨打 120。"
    elif any(k in text for k in ("发烧", "发热", "高烧", "咳嗽", "感冒", "咽痛", "嗓子痛", "流鼻涕")):
        departments = ["发热门诊（优先）", "内科 / 呼吸内科"]
        note = "发热伴呼吸道症状建议全程佩戴口罩并携带体温记录。"
    elif any(k in text for k in ("腹痛", "肚子痛", "胃痛", "拉肚子", "腹泻", "呕吐", "反酸")):
        departments = ["内科 / 消化内科（若剧烈右下腹痛挂急诊外科）"]
        note = "若伴无法进水、黑便或剧烈腹痛请走急诊通道。"
    elif any(k in text for k in ("崴脚", "扭伤", "拉伤", "骨折", "擦伤", "烫伤", "割伤")):
        departments = ["外科 / 骨科（急诊外科）"]
        note = "疑似骨折需拍片检查；夜间如校医院无影像值班建议前往合作三甲医院急诊。"
    elif any(k in text for k in ("皮疹", "起疹子", "荨麻疹", "瘙痒", "过敏", "蚊虫")):
        departments = ["皮肤科（若未单设可挂全科/内科）"]
        note = "建议先用手机拍下皮疹初始形态供医生参考。"
    elif any(k in text for k in ("痛经", "月经", "经期")):
        departments = ["妇科"]
        note = "可记录末次月经时间及疼痛持续天数。"
    elif any(k in text for k in ("牙痛", "牙疼", "智齿")):
        departments = ["口腔科"]
        note = "若伴面部明显肿胀或张口受限请尽快就诊。"
    elif any(k in text for k in ("眼", "红眼", "视物模糊")):
        departments = ["眼科"]
        note = "切勿揉眼或随意滴不明眼药水。"
    elif any(k in text for k in ("失眠", "睡不着", "焦虑", "情绪低落", "抑郁", "压力")):
        departments = ["学校心理健康教育与咨询中心", "综合/专科医院睡眠门诊或精神心理科"]
        note = "校心理中心通常面向在校生免费预约；如遇危机立即拨打 12356。"
    else:
        departments = ["全科 / 内科（导诊台现场分诊）"]
        note = "具体科室设置与门诊时间以本校校医院最新公告为准。"

    return {
        "symptom_summary": symptom_summary[:120],
        "recommended_departments": departments,
        "note": note,
        "required_documents": ["校园卡或学生证", "身份证", "医保电子凭证/社保卡"],
        "is_live_schedule": False,
    }


def check_clinic_visit_info(entities: dict, has_allergy_info: bool = False) -> dict:
    """检查去校医院就诊前已具备与缺失的关键病史信息，并附规范化体温。"""
    fields = {
        "symptom": bool(entities.get("symptom")),
        "duration": bool(entities.get("duration")),
        "temperature": bool(entities.get("temperature")),
        "medication": bool(entities.get("medication")),
        "allergy_info": bool(has_allergy_info),
    }
    return {
        "fields": fields,
        "missing_fields": [name for name, present in fields.items() if not present],
        "normalized_temperatures": normalize_temperatures(entities.get("temperature") or []),
        "recommended_items": ["校园卡或学生证", "身份证", "医保电子凭证/社保卡", "已服药物包装照片"],
        "can_issue_medical_certificate": False,
        "reason": "当前工具仅帮助整理就诊准备信息，不连接校医院挂号系统，也不能出具病假条或诊断证明",
    }


def suggest_followup_questions(intent: str, entities: dict) -> dict:
    """按当前意图列出建议补充的问诊或校园就医信息，只提示用户尚未提供的关键点。"""
    fields = []
    if intent.startswith("symptom_"):
        if not entities.get("duration"):
            fields.append("不适已经持续了多久")
        if intent == "symptom_respiratory" and not entities.get("temperature"):
            fields.append("有没有测量体温以及最高体温是多少")
        if intent == "symptom_sleep_mood":
            fields.append("失眠或情绪困扰持续了几天/几周，以及是否影响正常上课和进食")
        else:
            fields.append("是否伴随呼吸困难、剧烈疼痛、意识模糊等危险信号")
    elif intent in ("medication_safety", "medication"):
        fields = ["准备吃或已经吃过的完整药名", "是否有药物过敏史或胃病/哮喘等基础病史"]
    elif intent in ("campus_clinic", "insurance_leave", "clinic"):
        fields = ["计划就诊的是校内校医院还是校外医院", "是否属于急诊情形"]
    elif intent in ("lifestyle_advice", "general_query"):
        fields = ["近期作息或最想改善的具体困扰"]
    else:
        fields = ["具体哪里不舒服、持续多久以及有没有测体温"]
    return {"intent": intent, "required_fields": fields, "known_entities": entities}


def inspect_request_context(request: dict, focus: str = "general") -> dict:
    """返回本轮意图、紧急度、已知健康字段及会话上下文可用性。"""
    profile = request.get("user_profile") or {}
    return {
        "intent": request.get("intent"),
        "intent_group": request.get("intent_group"),
        "urgency": request.get("urgency"),
        "intent_confidence": round(request.get("intent_confidence", 0.0), 4),
        "entities": request.get("entities") or {},
        "context_available": bool(
            request.get("history")
            or request.get("memory_summary")
            or request.get("relevant_history")
            or profile.get("preferences")
            or any((profile.get("entities") or {}).values())
        ),
        "requested_focus": focus[:40],
    }


def create_handoff_summary(request: dict, intent: str) -> dict:
    """生成用于急诊就医、心理危机援助或校医/辅导员交接的确定性结构化摘要。"""
    urgency = request.get("urgency", "low")
    message = (request.get("message") or "").lower()
    is_mental_crisis = intent == "mental_crisis" or any(hint in message for hint in _MENTAL_CRISIS_HINTS)

    if is_mental_crisis:
        crisis_type = "mental_crisis"
        reason = "识别到心理危机或自伤/轻生高风险表达，需立即联系专业危机援助人员"
        hotlines = [
            "全国统一心理援助热线：12356（24小时免费）",
            "希望24热线（生命危机干预）：400-161-9995",
            "紧急生命安全求助：120 / 110",
            "校内即时联动：立即联系身边室友、学院辅导员、宿管或学校心理中心紧急值班",
        ]
    elif intent == "human_help" and urgency != "critical":
        crisis_type = "human_help"
        reason = "同学主动请求联系校医、心理老师或人工协助"
        hotlines = [
            "校医院门诊/24小时值班室（请查询本校校医院公告）",
            "学校心理健康教育与咨询中心（支持普通预约与加急面询）",
            "学院辅导员 / 宿舍楼值班宿管",
        ]
    else:
        crisis_type = "medical_emergency"
        reason = "本轮症状触发红旗急症预警，需立即线下急诊或呼叫急救"
        hotlines = [
            "急救电话：120（出现胸痛、呼吸困难、晕厥、抽搐、大出血、超高热等立刻拨打）",
            "校内联动：立刻通知室友、宿管或辅导员陪同送医并协助校门急救车通行",
            "校医院急诊 / 就近综合医院急诊科",
        ]

    profile = request.get("user_profile") or {}
    profile_entities = profile.get("entities") or {}
    return {
        "request_id": request.get("request_id", "-"),
        "crisis_type": crisis_type,
        "reason": reason,
        "intent": intent,
        "urgency": urgency,
        "entities": request.get("entities") or {},
        "known_allergies": profile_entities.get("过敏与禁忌", []),
        "hotlines": hotlines,
        "sensitive_data_required": False,
    }


def get_agent_tools(agent_type: str, *, request: dict | None = None) -> dict:
    """返回指定校园健康角色的本地工具白名单（general / symptom / medication / clinic / escalation）。"""
    request = request or {}
    entities = request.get("entities") or {}
    profile = request.get("user_profile") or {}
    if agent_type == "medication":
        return {
            "check_medication_overlap": {
                "name": "check_medication_overlap",
                "description": "核查用户提到的常见药物（及酒精/藿香正气水）是否存在成分叠加、双硫仑反应或处方抗生素风险。",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "medications": {
                            "type": "array",
                            "items": {"type": "string", "minLength": 1},
                            "minItems": 1,
                            "maxItems": 10,
                            "description": "待核查的药名列表，例如 ['布洛芬', '999感冒灵']",
                        },
                        "alcohol_involved": {
                            "type": "boolean",
                            "description": "是否涉及饮酒或含酒精制品（如藿香正气水）",
                        },
                    },
                    "required": ["medications"],
                    "additionalProperties": False,
                },
                "handler": check_medication_overlap,
            },
            "check_medication_contraindications": {
                "name": "check_medication_contraindications",
                "description": "结合同学过敏史、胃病/哮喘等基础情况及健康画像记录，核查常见药物是否存在慎用或禁忌风险。",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "medications": {
                            "type": "array",
                            "items": {"type": "string", "minLength": 1},
                            "minItems": 1,
                            "maxItems": 10,
                            "description": "待核查的药名列表，例如 ['布洛芬']",
                        },
                        "conditions": {
                            "type": "array",
                            "items": {"type": "string", "minLength": 1},
                            "maxItems": 10,
                            "description": "同学本轮提到的过敏史或基础病史，例如 ['青霉素过敏', '胃不好']",
                        },
                    },
                    "required": ["medications"],
                    "additionalProperties": False,
                },
                "handler": partial(check_medication_contraindications, profile=profile),
            },
        }
    if agent_type == "clinic":
        return {
            "recommend_clinic_department": {
                "name": "recommend_clinic_department",
                "description": "根据同学描述的症状或部位，推荐校医院常见挂号科室及就诊前注意事项（通用高校模板）。",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "symptom_summary": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 200,
                            "description": "症状或部位简述，例如 '打球崴脚肿胀' 或 '发烧嗓子痛'",
                        },
                        "is_urgent": {
                            "type": "boolean",
                            "description": "是否属于急症或伴明显高危表现",
                        },
                    },
                    "required": ["symptom_summary"],
                    "additionalProperties": False,
                },
                "handler": recommend_clinic_department,
            },
            "check_clinic_visit_info": {
                "name": "check_clinic_visit_info",
                "description": "检查去校医院就诊前已具备与缺失的关键病史信息，并附规范化体温与建议携带证件。",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "has_allergy_info": {"type": "boolean", "description": "用户是否已明确说明过药物过敏史"},
                    },
                    "additionalProperties": False,
                },
                "handler": partial(check_clinic_visit_info, entities),
            },
        }
    if agent_type == "general":
        return {
            "suggest_followup_questions": {
                "name": "suggest_followup_questions",
                "description": "按当前意图列出建议补充核对的健康信息，结合已知实体只追问用户尚未提供的内容。",
                "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
                "handler": partial(suggest_followup_questions, request.get("intent", "other"), entities),
            },
            "inspect_request_context": {
                "name": "inspect_request_context",
                "description": "查看当前请求的意图、紧急程度、已知健康字段和上下文可用性。",
                "input_schema": {
                    "type": "object",
                    "properties": {"focus": {"type": "string", "description": "希望关注的健康方向"}},
                    "additionalProperties": False,
                },
                "handler": partial(inspect_request_context, request),
            },
        }
    if agent_type == "escalation":
        return {}
    if agent_type != "symptom":
        raise ValueError("不支持的角色：" + agent_type)

    return {
        "assess_fever_level": {
            "name": "assess_fever_level",
            "description": "按成人腋温标准对体温进行确定性分级，返回观察建议与就医红线（不替代医生诊断）。",
            "input_schema": {
                "type": "object",
                "properties": {
                    "temperature_c": {
                        "type": "number",
                        "minimum": 34.0,
                        "maximum": 43.0,
                        "description": "摄氏度体温数值，例如 38.6",
                    },
                    "duration_hours": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 720.0,
                        "description": "发热已持续的小时数，未知可传 0",
                    },
                },
                "required": ["temperature_c"],
                "additionalProperties": False,
            },
            "handler": assess_fever_level,
        },
        "build_care_checklist": {
            "name": "build_care_checklist",
            "description": "按不适类别（含熬夜作息、失眠情绪）生成宿舍安全护理与就医观察步骤清单。",
            "input_schema": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": ["respiratory", "digestive", "pain_injury", "skin_allergy", "sleep_mood", "lifestyle", "other"],
                        "description": "不适类别",
                    },
                    "duration_known": {
                        "type": "boolean",
                        "description": "是否已经知道症状持续了多久",
                    },
                },
                "required": ["category", "duration_known"],
                "additionalProperties": False,
            },
            "handler": build_care_checklist,
        },
    }


def build_model_tools(tools: dict) -> list[dict]:
    """提取模型可见的工具元数据（隐藏本地 handler 实现）。"""
    return [
        {
            "name": tool["name"],
            "description": tool["description"],
            "input_schema": deepcopy(tool["input_schema"]),
        }
        for tool in tools.values()
    ]


class ToolInputError(ValueError):
    """工具调用未通过角色白名单或 JSON Schema 参数校验。"""

    def __init__(self, message: str, *, details: dict | None = None):
        super().__init__(message)
        self.details = details or {}


class ToolUnavailableError(RuntimeError):
    """工具处于熔断冷却期或已有恢复探测运行中。"""


class ToolCircuitBreaker:
    """连续执行失败达到阈值后进入冷却，到期仅放行单次探测请求。"""

    def __init__(self, failure_threshold: int = 5, cooldown_s: float = 60.0):
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self.fail_count = 0
        self.retry_at = None
        self.probe_running = False
        self.generation = 0

    def acquire(self) -> int:
        if self.retry_at is not None:
            if self.probe_running or monotonic() < self.retry_at:
                raise ToolUnavailableError("工具正在冷却或恢复探测中")
            self.probe_running = True
        return self.generation

    def finish(self, generation: int, success: bool | None) -> None:
        if generation != self.generation:
            return
        was_probe = self.probe_running
        self.probe_running = False
        if success is True:
            self.fail_count = 0
            self.retry_at = None
        elif success is False or was_probe:
            if success is False:
                self.fail_count += 1
            if was_probe or self.fail_count >= self.failure_threshold:
                self.retry_at = monotonic() + self.cooldown_s
                self.generation += 1


def _json_type_name(value) -> str:
    """将 Python 值映射为 JSON Schema 类型名，避免回传原始参数值。"""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def validate_tool_input(tool: dict, arguments: dict) -> None:
    """按 JSON Schema 一次收集全部不合法字段并脱敏组装 ToolInputError。"""
    from jsonschema import validators

    if not isinstance(arguments, dict):
        raise ToolInputError(
            "工具参数校验失败：参数必须是 JSON 对象。",
            details={
                "validation_errors": [{
                    "field": "$",
                    "error": "type",
                    "expected": "object",
                    "actual": _json_type_name(arguments),
                }],
            },
        )

    schema = tool["input_schema"]
    validator_class = validators.validator_for(schema)
    validator = validator_class(schema)
    raw_errors = sorted(
        validator.iter_errors(arguments),
        key=lambda err: (list(err.absolute_path), err.validator),
    )
    if not raw_errors:
        return

    validation_errors = []
    seen = set()
    allowed_properties = set((schema.get("properties") or {}).keys())

    for error in raw_errors:
        path = ".".join(str(part) for part in error.absolute_path)
        if error.validator == "required":
            required_fields = error.validator_value if isinstance(error.validator_value, list) else []
            target_obj = error.instance if isinstance(error.instance, dict) else {}
            for req_field in required_fields:
                if req_field not in target_obj:
                    field_name = f"{path}.{req_field}" if path else str(req_field)
                    key = (field_name, "required")
                    if key not in seen:
                        seen.add(key)
                        validation_errors.append({"field": field_name, "error": "required"})
        elif error.validator == "additionalProperties" and isinstance(error.instance, dict):
            props = set((error.schema.get("properties") or {}).keys()) or allowed_properties
            for extra_field in sorted(set(error.instance.keys()) - props):
                field_name = f"{path}.{extra_field}" if path else str(extra_field)
                key = (field_name, "additionalProperties")
                if key not in seen:
                    seen.add(key)
                    validation_errors.append({"field": field_name, "error": "additionalProperties"})
        elif error.validator == "type":
            field_name = path or "$"
            entry = {
                "field": field_name,
                "error": "type",
                "expected": error.validator_value,
                "actual": _json_type_name(error.instance),
            }
            key = (field_name, "type")
            if key not in seen:
                seen.add(key)
                validation_errors.append(entry)
        elif error.validator in ("minimum", "maximum", "minLength", "maxLength", "enum", "minItems", "maxItems"):
            field_name = path or "$"
            entry = {
                "field": field_name,
                "error": error.validator,
                "expected": error.validator_value,
                "actual": _json_type_name(error.instance),
            }
            key = (field_name, error.validator)
            if key not in seen:
                seen.add(key)
                validation_errors.append(entry)
        else:
            field_name = path or "$"
            key = (field_name, error.validator)
            if key not in seen:
                seen.add(key)
                validation_errors.append({"field": field_name, "error": error.validator})

    raise ToolInputError(
        "工具参数校验失败，请按 validation_errors 修正字段后重试。",
        details={"validation_errors": validation_errors},
    )


async def execute_tool(tools: dict, tool_name: str, arguments: dict) -> dict:
    """校验白名单与参数，依次经过缓存、熔断器与超时控制执行工具函数。"""
    if tool_name not in tools:
        raise ToolInputError(
            f"当前角色不可调用工具：{tool_name}",
            details={
                "reason": "tool_not_allowed",
                "allowed_tools": sorted(tools.keys()),
            },
        )

    tool = tools[tool_name]
    validate_tool_input(tool, arguments)
    read_cache = tool.get("read_cache")
    if read_cache is not None:
        cached = read_cache(**arguments)
        if cached is not None:
            return cached

    breaker = tool.get("breaker")
    generation = breaker.acquire() if breaker is not None else None
    success = None
    try:
        result = tool["handler"](**arguments)
        if isawaitable(result):
            result = await asyncio.wait_for(result, timeout=tool.get("timeout_s"))
        success = True
        return result
    except Exception:
        success = False
        raise
    finally:
        if breaker is not None:
            breaker.finish(generation, success)


def build_tool_result(tool_use_id: str, result: dict, is_error: bool = False) -> dict:
    """将工具返回字典包装为 Anthropic 协议的 tool_result 消息块。"""
    return {
        "type": "tool_result",
        "tool_use_id": tool_use_id,
        "content": json.dumps(result, ensure_ascii=False),
        "is_error": is_error,
    }


def _summarize_tool_result(tool_name: str, result: dict) -> dict:
    """提炼工具返回摘要，便于评测报告与终端日志追踪。"""
    if tool_name == "search_knowledge_base":
        matches = result.get("results") or []
        return {
            "success": bool(result.get("success", False)),
            "count": len(matches),
            "cached": bool(result.get("cached", False)),
            "chunks": [
                {
                    "source": item.get("source", ""),
                    "chunk_id": item.get("chunk_id", ""),
                    "score": round(float(item["score"]), 4) if isinstance(item.get("score"), (int, float)) else None,
                }
                for item in matches
            ],
        }
    return deepcopy(result)


async def handle_tool_call(
    tools: dict, tool_call, *, stats: dict | None = None, trace: list | None = None,
) -> dict:
    """统一执行单次工具调用、分流安全报错信息，并记录统计与调用轨迹。"""
    started_at = perf_counter()
    error_type = None
    failure_stage = None
    result_summary = None
    try:
        result = await execute_tool(tools, tool_call.name, tool_call.input)
        tool_result = build_tool_result(tool_call.id, result)
        result_summary = _summarize_tool_result(tool_call.name, result)
    except ToolUnavailableError as error:
        error_type = type(error).__name__
        failure_stage = "cooldown"
        result_summary = {"error": str(error), "error_type": error_type}
        tool_result = build_tool_result(tool_call.id, result_summary, is_error=True)
    except TimeoutError:
        error_type = "TimeoutError"
        failure_stage = "execution"
        result_summary = {"error": "工具执行超时，本次未获得有效查询结果。", "error_type": "TimeoutError"}
        tool_result = build_tool_result(tool_call.id, result_summary, is_error=True)
    except ToolInputError as error:
        error_type = "ValueError"
        failure_stage = "input"
        result_summary = {
            "error": str(error),
            "error_type": error_type,
            **error.details,
        }
        tool_result = build_tool_result(tool_call.id, result_summary, is_error=True)
    except Exception as error:
        error_type = type(error).__name__
        failure_stage = "execution"
        result_summary = {
            "error": "工具调用失败，本次未获得有效查询结果。",
            "error_type": error_type,
        }
        tool_result = build_tool_result(tool_call.id, result_summary, is_error=True)

    elapsed_ms = (perf_counter() - started_at) * 1000
    if stats is not None and tool_call.name in tools:
        counters = stats.setdefault(
            tool_call.name, {"total": 0, "failed": 0, "execution_failed": 0, "total_ms": 0.0},
        )
        counters["total"] += 1
        if tool_result["is_error"]:
            counters["failed"] += 1
        if failure_stage == "execution":
            counters["execution_failed"] += 1
        counters["total_ms"] += elapsed_ms
    if trace is not None:
        trace.append({
            "tool_name": tool_call.name,
            "tool_use_id": tool_call.id,
            "arguments": deepcopy(tool_call.input) if isinstance(tool_call.input, dict) else str(tool_call.input),
            "success": not tool_result["is_error"],
            "elapsed_ms": round(elapsed_ms, 2),
            "error_type": error_type,
            "failure_stage": failure_stage,
            "result_summary": result_summary,
        })
    return tool_result
