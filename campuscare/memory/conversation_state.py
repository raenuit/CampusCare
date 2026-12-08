"""跨轮会话健康字段继承与更新：支持短追问防误清、同次不适症状/药物累积及新事件重置。"""
import re

_NEW_EPISODE_PATTERN = re.compile(r"(?:换个|新的|另一个)(?:问题|症状|情况)|另外问一下|顺便再问一个别的")
_SAME_EPISODE_PATTERN = re.compile(r"刚才那个|还是这次|同一(?:次|个)|加上|现在又|刚刚吃了|刚测了|复测")
_FOLLOW_UP_PATTERN = re.compile(
    r"^(?:还是不行|还是难受|还是发烧|退不下来|退不下来怎么办|还是没缓解|没用|不行|然后呢|"
    r"接下来怎么办|怎么缓解|怎么办|需要去医院吗|要去校医院吗|能吃药吗|再帮我看看)[。！？.!?]*$"
)
_EXPLICIT_TOPIC_PATTERN = re.compile(
    r"发烧|发热|感冒|咳嗽|嗓子痛|拉肚子|腹泻|腹痛|胃痛|头痛|痛经|崴脚|扭伤|烫伤|皮疹|过敏|失眠|焦虑|"
    r"布洛芬|感冒灵|头孢|校医院|医保|报销|病假|缓考"
)

_ACCUMULATE_FIELDS = {"symptom", "medication", "temperature"}


def merge_conversation_state(
    previous: dict | None, entities: dict, intent_group: str, message: str, request_id: str
) -> dict:
    """合并同一会话内的结构化健康字段，并记录每个字段的最新请求来源。"""
    previous = previous or {}
    old_entities = previous.get("entities", {})

    new_episode = bool(_NEW_EPISODE_PATTERN.search(message))
    same_episode = bool(old_entities and not new_episode and _SAME_EPISODE_PATTERN.search(message))

    # 症状、用药与校医院在同一次生病咨询中高度关联，归入同一健康咨询域以允许自然继承体温和症状
    domain = "health_episode" if intent_group in ("symptom", "medication", "clinic") else intent_group
    neutral = domain in {"greeting", "feedback", "other", "general_query", "emergency"}
    if neutral:
        domain = "health_episode" if any(entities.values()) else "general"
        if not new_episode:
            domain = previous.get("domain", domain)

    stripped = message.strip()
    has_new_entities = any(entities.values())
    is_short_follow_up = (
        bool(previous.get("domain"))
        and not has_new_entities
        and not new_episode
        and (
            bool(_FOLLOW_UP_PATTERN.match(stripped))
            or (len(stripped) <= 10 and not _EXPLICIT_TOPIC_PATTERN.search(stripped))
        )
    )
    if is_short_follow_up:
        domain = previous["domain"]

    keep_previous = (
        not new_episode
        and (neutral or is_short_follow_up or same_episode or domain == previous.get("domain"))
    )
    merged = {}
    sources = {}
    if keep_previous:
        merged = {name: values.copy() for name, values in old_entities.items()}
        sources = previous.get("sources", {}).copy()

    for name, values in entities.items():
        if values:
            if keep_previous and name in _ACCUMULATE_FIELDS and merged.get(name):
                merged[name] = list(dict.fromkeys([*merged[name], *values]))[-6:]
            else:
                merged[name] = values.copy()
            sources[name] = request_id
        else:
            merged.setdefault(name, [])

    return {"domain": domain, "entities": merged, "sources": sources}
