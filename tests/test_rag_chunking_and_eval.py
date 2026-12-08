"""验证 Markdown 标题优先切片、校园健康文档混合检索与在线/本地向量自动切换降级。"""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from campuscare.knowledge import vector_store
from campuscare.knowledge.rag_pipeline import load_knowledge_documents, split_knowledge_documents


class RagCoreTests(unittest.TestCase):
    def test_heading_aware_chunking_splits_health_docs_by_sections_within_limit(self):
        project_dir = Path(__file__).resolve().parent.parent
        documents = load_knowledge_documents(project_dir / "knowledge")
        chunks = split_knowledge_documents(documents, chunk_size=400, overlap=80, heading_aware=True)

        by_source: dict[str, list[dict]] = {}
        for chunk in chunks:
            by_source.setdefault(chunk["source"], []).append(chunk)
            self.assertLessEqual(len(chunk["content"]), 400)

        self.assertGreaterEqual(len(by_source["fever_and_respiratory_care.md"]), 3)
        self.assertEqual(
            by_source["fever_and_respiratory_care.md"][0]["chunk_id"],
            "fever_and_respiratory_care.md#1",
        )

        hotline_chunks = [
            c for c in by_source["sleep_and_mental_support.md"]
            if "12356" in c["content"] and "400-161-9995" in c["content"]
        ]
        self.assertTrue(hotline_chunks)
        self.assertIn("心理危机紧急援助热线", hotline_chunks[0]["content"])

    def test_ephemeral_chromadb_retrieves_campus_health_docs(self):
        project_dir = Path(__file__).resolve().parent.parent
        documents = load_knowledge_documents(project_dir / "knowledge")
        chunks = split_knowledge_documents(documents)
        client = vector_store.create_ephemeral_knowledge_client()
        collection = vector_store.import_knowledge_chunks(client, chunks, allow_online_embedding=False)

        matches = vector_store.query_knowledge_collection(
            collection,
            "吃了头孢类抗生素能喝藿香正气水或者喝酒吗？双硫仑样反应要注意几天？",
            top_k=3,
        )
        self.assertTrue(matches)
        self.assertIn("otc_medication_safety.md", [item["source"] for item in matches])

    def test_online_bge_m3_selected_when_key_present_and_falls_back_on_error(self):
        chunks = [{"source": "a.md", "chunk_id": "a.md#1", "content": "999感冒灵含对乙酰氨基酚切勿叠加"}]
        created_names = []

        class FakeCollection:
            def __init__(self, name, fail_upsert=False):
                self.name = name
                self.fail_upsert = fail_upsert

            def get(self, include=None):
                return {"ids": []}

            def upsert(self, **kwargs):
                if self.fail_upsert:
                    raise RuntimeError("simulated network error")

            def delete(self, **kwargs):
                return None

        class FakeClientOk:
            def get_or_create_collection(self, name, **kwargs):
                created_names.append(name)
                return FakeCollection(name)

        with patch.dict("os.environ", {"SILICONFLOW_API_KEY": "sk-test-key"}, clear=False):
            col = vector_store.import_knowledge_chunks(FakeClientOk(), chunks)
        self.assertEqual(col.name, vector_store.ONLINE_COLLECTION_NAME)

        created_names.clear()

        class FakeClientFallback:
            def get_or_create_collection(self, name, **kwargs):
                created_names.append(name)
                return FakeCollection(name, fail_upsert=(name == vector_store.ONLINE_COLLECTION_NAME))

        with patch.dict("os.environ", {"SILICONFLOW_API_KEY": "sk-test-key"}, clear=False):
            col = vector_store.import_knowledge_chunks(FakeClientFallback(), chunks)
        self.assertEqual(created_names, [vector_store.ONLINE_COLLECTION_NAME, vector_store.LOCAL_COLLECTION_NAME])
        self.assertEqual(col.name, vector_store.LOCAL_COLLECTION_NAME)

        failing_col = SimpleNamespace(
            name=vector_store.ONLINE_COLLECTION_NAME,
            count=lambda: 1,
            query=lambda **kwargs: (_ for _ in ()).throw(RuntimeError("timeout")),
            get=lambda **kwargs: {
                "ids": ["a.md#1"],
                "documents": ["999感冒灵含对乙酰氨基酚切勿叠加"],
                "metadatas": [{"source": "a.md"}],
            },
        )
        matches = vector_store.query_knowledge_collection(failing_col, "999感冒灵 对乙酰氨基酚", top_k=3)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["chunk_id"], "a.md#1")


if __name__ == "__main__":
    unittest.main()
