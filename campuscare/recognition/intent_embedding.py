"""意图识别在线向量客户端（SiliconFlow BAAI/bge-m3，带模板缓存与失败冷却回退）。"""
import asyncio
import hashlib
import math
import os
import time

import httpx

SILICONFLOW_EMBEDDING_URL = "https://api.siliconflow.cn/v1/embeddings"
SILICONFLOW_EMBEDDING_MODEL = "BAAI/bge-m3"


async def request_intent_embeddings(client: httpx.AsyncClient, texts: list[str], api_key: str) -> list[list[float]]:
    """请求 BAAI/bge-m3 向量接口，校验返回维度并对结果做 L2 归一化。"""
    if not texts:
        return []
    if not api_key.strip():
        raise ValueError("缺少 SILICONFLOW_API_KEY")

    response = await client.post(
        SILICONFLOW_EMBEDDING_URL,
        headers={"Authorization": "Bearer " + api_key},
        json={"model": SILICONFLOW_EMBEDDING_MODEL, "input": texts, "encoding_format": "float"},
        timeout=10,
        follow_redirects=False,
    )
    response.raise_for_status()
    rows = response.json().get("data")
    if not isinstance(rows, list) or len(rows) != len(texts):
        raise ValueError("返回向量数量与输入文本数量不一致")

    vectors: list[list[float] | None] = [None] * len(texts)
    dimension = None
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("向量记录格式错误")
        index, vector = row.get("index"), row.get("embedding")
        if type(index) is not int or not 0 <= index < len(texts) or vectors[index] is not None:
            raise ValueError("向量编号无效或重复")
        if not isinstance(vector, list) or not vector or any(
            type(value) not in (int, float) or not math.isfinite(value) for value in vector
        ):
            raise ValueError("向量必须是有限数字组成的非空列表")
        dimension = dimension or len(vector)
        norm = math.sqrt(sum(value * value for value in vector))
        if len(vector) != dimension or not math.isfinite(norm) or norm == 0:
            raise ValueError("向量维度不一致或长度无效")
        vectors[index] = [value / norm for value in vector]
    return vectors  # type: ignore[return-value]


class IntentEmbeddingProvider:
    """配置 SILICONFLOW_API_KEY 时请求在线向量并缓存模板；失败后冷却 60 秒交由本地向量兜底。"""

    def __init__(self) -> None:
        self.template_vectors: dict = {}
        self.retry_at = 0.0
        self.lock = asyncio.Lock()

    async def vectors(self, message: str, examples: list[str]):
        api_key = os.getenv("SILICONFLOW_API_KEY", "").strip()
        if not api_key or time.monotonic() < self.retry_at:
            return None
        examples_key = tuple(dict.fromkeys(examples))
        cache_key = (hashlib.sha256(api_key.encode()).hexdigest(), examples_key)
        total_timeout = 20 if cache_key not in self.template_vectors else 8
        try:
            async with asyncio.timeout(total_timeout):
                async with self.lock:
                    if time.monotonic() < self.retry_at:
                        return None
                    async with httpx.AsyncClient() as client:
                        if cache_key not in self.template_vectors:
                            vectors = []
                            for start in range(0, len(examples_key), 32):
                                vectors.extend(await request_intent_embeddings(
                                    client, list(examples_key[start:start + 32]), api_key
                                ))
                            if len({len(vector) for vector in vectors}) != 1:
                                raise ValueError("例句向量维度不一致")
                            self.template_vectors = {cache_key: dict(zip(examples_key, vectors))}
                        templates = self.template_vectors[cache_key]
                        query_vector = (await request_intent_embeddings(client, [message], api_key))[0]
                        if any(len(vector) != len(query_vector) for vector in templates.values()):
                            raise ValueError("问题和例句向量维度不一致")
                        return query_vector, templates
        except Exception as error:
            self.template_vectors.clear()
            self.retry_at = time.monotonic() + 60
            print("在线意图向量请求失败，退回本地哈希向量并冷却60秒。错误类型：", type(error).__name__)
            return None
