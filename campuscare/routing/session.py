"""会话封装层：管理滑动输入窗口、跨会话历史片段召回与业务状态同步。"""
import asyncio
from copy import deepcopy
from uuid import uuid4

from campuscare.knowledge.rag_pipeline import build_knowledge_query
from campuscare.routing.orchestrator import AgentOrchestrator


class AgentSession:
    """维护单个用户会话的内存状态，并将送入大模型的近期历史限制在固定滑动窗口内。"""

    def __init__(
        self,
        orchestrator: AgentOrchestrator,
        history: list,
        summary: str,
        *,
        memory_retriever=None,
        user_profile: dict | None = None,
        conversation_state: dict | None = None,
        max_model_turns: int = 6,
    ) -> None:
        if isinstance(max_model_turns, bool) or not isinstance(max_model_turns, int) or max_model_turns < 1:
            raise ValueError("max_model_turns必须是正整数")
        self.orchestrator = orchestrator
        self.history = history
        self.summary = summary
        self.conversation_state = deepcopy(conversation_state) if conversation_state is not None else {}
        self.memory_retriever = memory_retriever
        self.user_profile = deepcopy(user_profile) if user_profile is not None else {}
        self.max_model_turns = max_model_turns

    async def chat(self, message: str, skills: list) -> dict | None:
        max_messages = self.max_model_turns * 2
        request = {
            "request_id": str(uuid4()),
            "message": message,
            "history": deepcopy(self.history[-max_messages:]),
            "memory_summary": self.summary,
            "conversation_state": deepcopy(self.conversation_state),
            "user_profile": deepcopy(self.user_profile),
            "relevant_history": [],
        }
        if self.memory_retriever is not None:
            try:
                query = build_knowledge_query(message, request["history"], self.summary)
                request["relevant_history"] = await asyncio.to_thread(
                    self.memory_retriever, query
                )
                print(f"历史记忆检索：{len(request['relevant_history'])}个候选片段。")
            except Exception as error:
                print("历史记忆检索失败，本轮使用近期历史和摘要。错误类型：", type(error).__name__)

        result = await self.orchestrator.process_request(request, skills)
        if result is not None and result["status"] == "success":
            self.conversation_state = request["conversation_state"]
        return result
