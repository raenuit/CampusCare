"""单轮请求总编排器：串联实体提取、三路意图、跨轮状态合并、紧急度、路由与角色执行。"""
from weakref import WeakValueDictionary

from campuscare.execution.executor import execute_routing_decision
from campuscare.execution.tools import ToolCircuitBreaker, build_knowledge_tool
from campuscare.memory.conversation_state import merge_conversation_state
from campuscare.recognition.entity_extractor import extract_entities
from campuscare.recognition.intent_recognizer import INTENT_GROUPS, recognize_intent
from campuscare.recognition.urgency_recognizer import recognize_urgency
from campuscare.routing.router import make_routing_decision


class AgentOrchestrator:
    """共享模型、缓存、熔断器与运行统计的请求编排中心。"""

    def __init__(self, client, model: str, *, knowledge_retriever=None, agent_models: dict | None = None) -> None:
        self.client = client
        self.model = model
        self.knowledge_retriever = knowledge_retriever
        self.intent_cache: dict = {}
        self.knowledge_cache: dict = {}
        self.knowledge_locks = WeakValueDictionary()
        self.knowledge_tool_breaker = ToolCircuitBreaker()
        self.agent_stats: dict = {}
        self.agent_models = agent_models or {}
        self.tool_stats: dict = {}

    async def process_request(self, request: dict, skills: list) -> dict | None:
        """完成单轮请求从理解、状态合并、路由到角色执行的完整闭环。"""
        message = request["message"]
        request_id = request.get("request_id", "-")
        print(f"[request_id={request_id}] 开始处理")

        request["entities"] = extract_entities(message)
        print("提取的业务字段：", request["entities"])

        final_intent = await recognize_intent(
            request, self.client, self.model, self.intent_cache
        )
        if final_intent.get("fallback_source") == "none":
            print("没有可用的兜底结果，本条不写入历史。")
            return None

        intent = final_intent["intent"]
        request["intent"] = intent
        intent_group = final_intent.get("intent_group") or INTENT_GROUPS.get(intent, intent)
        request["intent_group"] = intent_group
        request["intent_confidence"] = final_intent.get("confidence", 0.0)
        request["conversation_state"] = merge_conversation_state(
            request.get("conversation_state"), request["entities"], intent_group, message, request_id,
        )
        request["entities"] = request["conversation_state"]["entities"]

        llm_failed = bool(final_intent.get("fallback_source")) or bool(
            ((final_intent.get("sources") or {}).get("llm") or {}).get("failed")
        )
        request["urgency"] = recognize_urgency(
            message, intent, use_critical_rules=llm_failed
        )
        print("紧急程度：", request["urgency"])

        if (
            intent == "other"
            and request["intent_confidence"] < 0.5
            and len(message.strip()) > 2
            and request["urgency"] != "critical"
        ):
            return {
                "agent_type": "general",
                "intent": intent,
                "entities": request["entities"],
                "primary_agent": "general",
                "supporting_agents": [],
                "content": "我还不太确定你具体遇到了哪方面的不适。可以补充一下你目前的症状（比如哪里不舒服、有没有发烧、持续了多久），或者你是想咨询用药安全、校医院就诊，还是作息与情绪压力调理吗？",
                "status": "success",
                "routing_reason": "低置信度 OTHER 意图，先澄清用户需求",
                "routing_confidence": request["intent_confidence"],
            }

        decision = make_routing_decision(request, intent)
        print("角色适配分：", decision["scores"])
        print("计划交给的主角色：", decision["primary_agent"])
        print("计划协作的辅助角色：", decision["supporting_agents"])

        try:
            request["_agent_stats"] = self.agent_stats
            request["_agent_models"] = self.agent_models
            request["_tool_stats"] = self.tool_stats
            request["_tool_trace"] = []
            request["skills"] = skills
            request["_knowledge_tool"] = None
            if decision["primary_agent"] != "escalation" and self.knowledge_retriever is not None:
                request["_knowledge_tool"] = build_knowledge_tool(
                    self.client,
                    self.model,
                    self.knowledge_cache,
                    retriever=self.knowledge_retriever,
                    breaker=self.knowledge_tool_breaker,
                    locks=self.knowledge_locks,
                )

            result = await execute_routing_decision(
                request, decision, intent, self.client, self.model
            )
        except Exception as error:
            print(f"[request_id={request_id}] 本轮处理失败，不写入历史。错误类型：", type(error).__name__)
            return None

        result["intent"] = intent
        result["entities"] = request["entities"]
        result["primary_agent"] = decision["primary_agent"]
        result["supporting_agents"] = decision["supporting_agents"]
        result["routing_reason"] = decision["routing_reason"]
        result["routing_confidence"] = decision["routing_confidence"]
        result["tool_trace"] = request["_tool_trace"]
        return result
