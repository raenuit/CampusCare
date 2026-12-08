"""基于 ChromaDB 的知识库向量存储：支持在线 BAAI/bge-m3 与本地模型自动切换，以及纯 Python BM25 + 加权 RRF 混合检索。"""
from collections import Counter
import math
import os
from pathlib import Path
import re

import httpx

SILICONFLOW_EMBEDDING_URL = "https://api.siliconflow.cn/v1/embeddings"
SILICONFLOW_EMBEDDING_MODEL = "BAAI/bge-m3"
LOCAL_COLLECTION_NAME = "knowledge_base"
ONLINE_COLLECTION_NAME = "knowledge_base_bge_m3"


class SiliconFlowEmbeddingFunction:
    """ChromaDB 自定义向量函数：通过连接池与瞬断重试请求 SiliconFlow BAAI/bge-m3。"""

    def __init__(self, api_key: str, *, model: str = SILICONFLOW_EMBEDDING_MODEL, timeout: float = 15.0) -> None:
        self.api_key = api_key.strip()
        if not self.api_key:
            raise ValueError("缺少 SILICONFLOW_API_KEY")
        self.model = model
        self.timeout = timeout
        self._client = httpx.Client(timeout=self.timeout, follow_redirects=False)

    def _post_batch(self, batch: list[str]):
        last_error = None
        for attempt in range(2):
            try:
                response = self._client.post(
                    SILICONFLOW_EMBEDDING_URL,
                    headers={"Authorization": "Bearer " + self.api_key},
                    json={"model": self.model, "input": batch, "encoding_format": "float"},
                )
                response.raise_for_status()
                return response
            except httpx.TransportError as error:
                last_error = error
                if attempt == 0:
                    self._client.close()
                    self._client = httpx.Client(timeout=self.timeout, follow_redirects=False)
                    continue
                raise
        raise last_error  # pragma: no cover

    def __call__(self, input: list[str]) -> list[list[float]]:
        if not input:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(input), 32):
            batch = list(input[start:start + 32])
            response = self._post_batch(batch)
            rows = response.json().get("data")
            if not isinstance(rows, list) or len(rows) != len(batch):
                raise ValueError("返回向量数量与输入文本数量不一致")

            ordered: list[list[float] | None] = [None] * len(batch)
            dimension = None
            for row in rows:
                if not isinstance(row, dict):
                    raise ValueError("向量记录格式错误")
                index, vector = row.get("index"), row.get("embedding")
                if type(index) is not int or not 0 <= index < len(batch) or ordered[index] is not None:
                    raise ValueError("向量编号无效或重复")
                if not isinstance(vector, list) or not vector or any(
                    type(v) not in (int, float) or not math.isfinite(v) for v in vector
                ):
                    raise ValueError("向量必须是有限数字组成的非空列表")
                dimension = dimension or len(vector)
                norm = math.sqrt(sum(v * v for v in vector))
                if len(vector) != dimension or not math.isfinite(norm) or norm == 0:
                    raise ValueError("向量维度不一致或长度无效")
                ordered[index] = [v / norm for v in vector]
            vectors.extend(ordered)  # type: ignore[arg-type]
        return vectors


def _prepare_chromadb():
    """在 Windows 上优先加载系统运行库后再导入 ChromaDB，避免 ONNX Runtime 冲突崩溃。"""
    if os.name == "nt":
        import ctypes

        runtime_path = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "msvcp140.dll"
        ctypes.WinDLL(str(runtime_path))

    import chromadb

    return chromadb


def create_knowledge_client(path: str | Path):
    """创建本地磁盘持久化的 ChromaDB 客户端（线上会话入口使用）。"""
    chromadb = _prepare_chromadb()
    return chromadb.PersistentClient(
        path=str(Path(path).resolve()),
        settings=chromadb.Settings(anonymized_telemetry=False),
    )


def create_ephemeral_knowledge_client():
    """创建与线上同构但仅驻留内存的 ChromaDB 客户端（自动化测评隔离使用）。"""
    chromadb = _prepare_chromadb()
    return chromadb.EphemeralClient(
        settings=chromadb.Settings(anonymized_telemetry=False),
    )


def _sync_collection_chunks(collection, chunks: list[dict]):
    """按当前传入的全部片段同步指定集合，并清理已下线的旧片段 ID。"""
    previous_ids = collection.get(include=[])["ids"]
    current_ids = {chunk["chunk_id"] for chunk in chunks}
    for start in range(0, len(chunks), 64):
        batch = chunks[start:start + 64]
        collection.upsert(
            ids=[chunk["chunk_id"] for chunk in batch],
            documents=[chunk["content"] for chunk in batch],
            metadatas=[
                {"source": chunk["source"], "chunk_id": chunk["chunk_id"]}
                for chunk in batch
            ],
        )
    stale_ids = [chunk_id for chunk_id in previous_ids if chunk_id not in current_ids]
    for start in range(0, len(stale_ids), 64):
        collection.delete(ids=stale_ids[start:start + 64])
    return collection


def import_knowledge_chunks(client, chunks: list[dict], *, allow_online_embedding: bool = True):
    """同步知识集合：配置 SILICONFLOW_API_KEY 时写入独立 1024 维集合，无 Key 或异常时自动回退本地集合。"""
    api_key = os.getenv("SILICONFLOW_API_KEY", "").strip() if allow_online_embedding else ""
    if api_key:
        try:
            embedding_fn = SiliconFlowEmbeddingFunction(api_key)
            collection = client.get_or_create_collection(
                name=ONLINE_COLLECTION_NAME,
                embedding_function=embedding_fn,
                metadata={"hnsw:space": "cosine"},
            )
            return _sync_collection_chunks(collection, chunks)
        except Exception as error:
            print(
                "在线 BAAI/bge-m3 向量同步失败，自动回退本地模型 + BM25。错误类型：",
                type(error).__name__,
            )

    collection = client.get_or_create_collection(name=LOCAL_COLLECTION_NAME)
    return _sync_collection_chunks(collection, chunks)


_ASCII_TOKEN_PATTERN = re.compile(r"/[a-z0-9_-]+|[a-z0-9_]+")
_CJK_RUN_PATTERN = re.compile(r"[\u4e00-\u9fff]+")


def _tokenize_for_bm25(text: str) -> list[str]:
    """中英混合分词：保留英文/数字/斜杠指令整词，中文切分单字与连续双字词元。"""
    lowered = text.lower()
    tokens = _ASCII_TOKEN_PATTERN.findall(lowered)
    for run in _CJK_RUN_PATTERN.findall(lowered):
        tokens.extend(run)
        for index in range(len(run) - 1):
            tokens.append(run[index:index + 2])
    return tokens


def bm25_rank_documents(
    query: str, items: list[dict], *, k1: float = 1.5, b: float = 0.75
) -> list[dict]:
    """使用标准 Okapi BM25 算法对候选片段进行字面精确相关性排序。"""
    query_tokens = _tokenize_for_bm25(query)
    if not query_tokens or not items:
        return []

    doc_tokens_list = [_tokenize_for_bm25(item["content"]) for item in items]
    doc_count = len(items)
    avg_len = (sum(len(tokens) for tokens in doc_tokens_list) / doc_count) or 1.0

    doc_freqs: Counter[str] = Counter()
    term_freqs_list: list[Counter[str]] = []
    for tokens in doc_tokens_list:
        tf = Counter(tokens)
        term_freqs_list.append(tf)
        for term in tf:
            doc_freqs[term] += 1

    unique_query_terms = list(dict.fromkeys(query_tokens))
    scored = []
    for item, tf, tokens in zip(items, term_freqs_list, doc_tokens_list):
        doc_len = len(tokens)
        score = 0.0
        for term in unique_query_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            df = doc_freqs[term]
            idf = math.log((doc_count - df + 0.5) / (df + 0.5) + 1.0)
            denom = freq + k1 * (1.0 - b + b * (doc_len / avg_len))
            score += idf * (freq * (k1 + 1.0)) / denom
        if score > 0:
            scored.append({**item, "score": score})

    scored.sort(key=lambda entry: entry["score"], reverse=True)
    return scored


def rrf_fuse(
    ranked_lists: list[list[dict]], *, k: int = 60, top_k: int = 5, weights: list[float] | None = None
) -> list[dict]:
    """加权倒数排名融合（Weighted RRF）：按 weight / (k + rank) 合并多路榜单。"""
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    fused_scores: dict[tuple[str, str], float] = {}
    items_by_key: dict[tuple[str, str], dict] = {}
    for ranked, weight in zip(ranked_lists, weights):
        for rank, item in enumerate(ranked, start=1):
            key = (item.get("source", ""), item.get("chunk_id", ""))
            fused_scores[key] = fused_scores.get(key, 0.0) + weight / (k + rank)
            if key not in items_by_key:
                items_by_key[key] = item

    ordered_keys = sorted(fused_scores, key=lambda key: fused_scores[key], reverse=True)
    return [
        {**items_by_key[key], "score": round(fused_scores[key], 6)}
        for key in ordered_keys[:top_k]
    ]


def query_knowledge_collection(
    collection, query: str, top_k: int = 5, *, hybrid: bool = True
) -> list[dict]:
    """检索知识集合：默认执行 ChromaDB 向量 + 纯 Python BM25 的加权 RRF 混合检索（向量异常时自动降级纯 BM25）。"""
    if type(top_k) is not int or not 1 <= top_k <= 20:
        raise ValueError("top_k必须是1到20之间的整数")
    if not query.strip():
        return []
    count = collection.count()
    if not count:
        return []

    vector_n = min(max(top_k * 4, 20), count) if hybrid else min(top_k, count)
    vector_matches = []
    try:
        results = collection.query(
            query_texts=[query],
            n_results=vector_n,
            include=["documents", "metadatas", "distances"],
        )
        for chunk_id, content, metadata, distance in zip(
            results["ids"][0], results["documents"][0],
            results["metadatas"][0], results["distances"][0],
        ):
            metadata = metadata or {}
            vector_matches.append({
                "source": metadata.get("source", ""),
                "chunk_id": chunk_id,
                "content": content,
                "score": 1.0 - distance,
            })
    except Exception as error:
        if not hybrid or not hasattr(collection, "get"):
            raise
        print("向量查询失败，本轮降级为纯 BM25 检索。错误类型：", type(error).__name__)

    if not hybrid or not hasattr(collection, "get"):
        return vector_matches[:top_k]

    stored = collection.get(include=["documents", "metadatas"])
    all_items = [
        {
            "source": (metadata or {}).get("source", ""),
            "chunk_id": chunk_id,
            "content": content,
        }
        for chunk_id, content, metadata in zip(
            stored.get("ids") or [],
            stored.get("documents") or [],
            stored.get("metadatas") or [],
        )
    ]
    bm25_matches = bm25_rank_documents(query, all_items)
    if not vector_matches:
        return bm25_matches[:top_k]
    if not bm25_matches:
        return vector_matches[:top_k]

    is_online_bge = getattr(collection, "name", "") == ONLINE_COLLECTION_NAME
    weights = [0.5, 0.5] if is_online_bge else [0.35, 0.65]
    return rrf_fuse([vector_matches, bm25_matches], k=60, top_k=top_k, weights=weights)
