"""验证 RAG 回复后置引用校验：保留真实召回健康指南片段、移除模型编造的片段编号。"""
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

from anthropic.types import TextBlock

from echomind.execution.executor import run_agent_loop
from echomind.knowledge.rag_pipeline import (
    extract_valid_chunk_ids,
    find_cited_chunk_ids,
    sanitize_citations,
)


class CitationVerificationTests(unittest.IsolatedAsyncioTestCase):
    def test_sanitize_keeps_valid_and_removes_hallucinated_citations(self):
        trace = [{
            "tool_name": "search_knowledge_base",
            "success": True,
            "result_summary": {
                "success": True,
                "count": 1,
                "chunks": [{
                    "source": "fever_and_respiratory_care.md",
                    "chunk_id": "fever_and_respiratory_care.md#1",
                    "score": 0.8,
                }],
            },
        }]
        valid_ids = extract_valid_chunk_ids(trace)
        self.assertEqual(valid_ids, {"fever_and_respiratory_care.md#1"})

        reply = (
            "38.6℃ 属于中度发热（`fever_and_respiratory_care.md#1`），"
            "另外参考手册（`fever_and_respiratory_care.md#99`）和 `fake_guide.md#2`。"
        )
        self.assertEqual(
            find_cited_chunk_ids(reply),
            ["fever_and_respiratory_care.md#1", "fever_and_respiratory_care.md#99", "fake_guide.md#2"],
        )

        cleaned, invalid = sanitize_citations(reply, valid_ids)
        self.assertEqual(invalid, ["fever_and_respiratory_care.md#99", "fake_guide.md#2"])
        self.assertIn("fever_and_respiratory_care.md#1", cleaned)
        self.assertNotIn("fever_and_respiratory_care.md#99", cleaned)
        self.assertNotIn("fake_guide.md#2", cleaned)
        self.assertNotIn("（）", cleaned)

    async def test_run_agent_loop_strips_unretrieved_citations_and_records_them(self):
        hallucinated_answer = SimpleNamespace(
            content=[TextBlock(type="text", text="根据 `fever_and_respiratory_care.md#99`，建议多喝温水。")],
            stop_reason="end_turn",
        )
        create = AsyncMock(return_value=hallucinated_answer)
        client = SimpleNamespace(
            base_url="https://example.invalid",
            messages=SimpleNamespace(create=create),
        )
        request = {
            "message": "发烧 38.6℃ 怎么护理？",
            "history": [],
            "_tool_trace": [],
        }

        result = await run_agent_loop(request, "symptom", client, "test-model")

        self.assertEqual(result["status"], "success")
        self.assertNotIn("fever_and_respiratory_care.md#99", result["content"])
        self.assertEqual(result["removed_invalid_citations"], ["fever_and_respiratory_care.md#99"])


if __name__ == "__main__":
    unittest.main()
