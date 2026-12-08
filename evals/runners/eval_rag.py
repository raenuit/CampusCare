"""CampusCare 测试 6：完整在线 RAG 流水线（标题切块 + 混合检索 + 多查询改写 + LLM 重排）关键片段召回与跨切片 Recall@K 评测。"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import redirect_stdout
from datetime import datetime, timezone
from functools import partial
import io
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from campuscare.knowledge.rag_pipeline import (
    load_knowledge_documents,
    search_knowledge,
    split_knowledge_documents,
)
from campuscare.knowledge.vector_store import (
    ONLINE_COLLECTION_NAME,
    create_ephemeral_knowledge_client,
    import_knowledge_chunks,
    query_knowledge_collection,
)
from campuscare.llm_client import create_model_client, load_model_config

DEFAULT_DATASET_PATH = PROJECT_DIR / "evals" / "datasets" / "rag_retrieval.json"
DEFAULT_RESULTS_DIR = PROJECT_DIR / "evals" / "results"


def load_dataset(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ValueError("数据集格式无效：顶层必须包含 cases 列表")
    return data


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def get_expected_targets(case: dict[str, Any]) -> list[dict[str, Any]]:
    """统一抽取每题的必需关键切片目标列表（兼容单切片与跨多切片复合题）。"""
    targets = case.get("expected_targets")
    if isinstance(targets, list) and targets:
        return [
            {
                "label": t.get("label") or f"{t['source']}({','.join(t.get('keywords', []))})",
                "source": t["source"],
                "keywords": list(t.get("keywords") or []),
            }
            for t in targets
        ]
    return [
        {
            "label": case.get("title") or case["expected_source"],
            "source": case["expected_source"],
            "keywords": list(case.get("expected_keywords") or []),
        }
    ]


def chunk_matches_target(chunk: dict[str, Any], target: dict[str, Any]) -> bool:
    """按目标来源文件与关键事实词判断单个切片是否命中目标关键依据。"""
    if chunk.get("source") != target["source"]:
        return False
    content = chunk.get("content", "")
    return all(keyword in content for keyword in target.get("keywords", []))


def validate_targets_against_chunks(cases: list[dict[str, Any]], chunks: list[dict[str, Any]]) -> None:
    """运行评测前校验所有目标标签在当前切块中均存在且多目标指向不同切片。"""
    for case in cases:
        targets = get_expected_targets(case)
        matched_sets: list[set[str]] = []
        for idx, target in enumerate(targets, start=1):
            hits = {c["chunk_id"] for c in chunks if chunk_matches_target(c, target)}
            if not hits:
                raise ValueError(
                    f"题库目标校验失败：{case['id']} 第 {idx} 个目标未在当前知识库切块中匹配到任何切片 -> {target}"
                )
            matched_sets.append(hits)
        if len(targets) > 1:
            union_ids = set().union(*matched_sets)
            if len(union_ids) < len(targets):
                raise ValueError(
                    f"题库目标校验失败：{case['id']} 的多个目标重叠指向同一切片 -> {matched_sets}"
                )


def evaluate_case_matches(
    matches: list[dict[str, Any]], targets: list[dict[str, Any]], top_k: int
) -> dict[str, Any]:
    """评估单题在 Top-K 中的 Hit@1、Hit@K、Recall@K、Full-Hit@K 与 MRR@K。"""
    top_matches = matches[:top_k]
    target_results: list[dict[str, Any]] = []
    matched_ranks: list[int] = []

    for target in targets:
        found_rank = None
        found_chunk_id = None
        for rank, chunk in enumerate(top_matches, start=1):
            if chunk_matches_target(chunk, target):
                found_rank = rank
                found_chunk_id = chunk.get("chunk_id")
                break
        if found_rank is not None:
            matched_ranks.append(found_rank)
        target_results.append({
            "label": target["label"],
            "source": target["source"],
            "keywords": target["keywords"],
            "matched": found_rank is not None,
            "rank": found_rank,
            "chunk_id": found_chunk_id,
        })

    total_targets = len(targets)
    matched_targets = len(matched_ranks)
    first_rank = min(matched_ranks) if matched_ranks else None
    recall_at_k = round(matched_targets / total_targets, 4) if total_targets else 0.0

    return {
        "target_count": total_targets,
        "matched_targets": matched_targets,
        "target_results": target_results,
        "first_relevant_rank": first_rank,
        "hit_at_1": first_rank == 1,
        "hit_at_k": first_rank is not None and first_rank <= top_k,
        "recall_at_k": recall_at_k,
        "full_hit_at_k": matched_targets == total_targets and total_targets > 0,
    }


def compute_metrics(records: list[dict[str, Any]], top_k: int = 3) -> dict[str, Any]:
    total = len(records)
    if not total:
        return {
            "total": 0,
            "total_targets": 0,
            "matched_targets": 0,
            "hit_1_count": 0,
            "hit_k_count": 0,
            "full_hit_k_count": 0,
            "hit_at_1": 0.0,
            f"hit_at_{top_k}": 0.0,
            f"recall_at_{top_k}": 0.0,
            f"micro_recall_at_{top_k}": 0.0,
            f"full_hit_at_{top_k}": 0.0,
            f"mrr_at_{top_k}": 0.0,
        }

    hit_1 = sum(1 for r in records if r["hit_at_1"])
    hit_k = sum(1 for r in records if r["hit_at_k"])
    full_hit_k = sum(1 for r in records if r["full_hit_at_k"])
    macro_recall = sum(r["recall_at_k"] for r in records) / total
    total_targets = sum(r["target_count"] for r in records)
    matched_targets = sum(r["matched_targets"] for r in records)
    micro_recall = (matched_targets / total_targets) if total_targets else 0.0
    mrr = sum(
        (1.0 / r["first_relevant_rank"])
        for r in records
        if r["first_relevant_rank"] is not None and r["first_relevant_rank"] <= top_k
    ) / total

    return {
        "total": total,
        "total_targets": total_targets,
        "matched_targets": matched_targets,
        "hit_1_count": hit_1,
        "hit_k_count": hit_k,
        "full_hit_k_count": full_hit_k,
        "hit_at_1": round(hit_1 / total, 4),
        f"hit_at_{top_k}": round(hit_k / total, 4),
        f"recall_at_{top_k}": round(macro_recall, 4),
        f"micro_recall_at_{top_k}": round(micro_recall, 4),
        f"full_hit_at_{top_k}": round(full_hit_k / total, 4),
        f"mrr_at_{top_k}": round(mrr, 4),
    }


def summarize(
    records: list[dict[str, Any]],
    *,
    model: str,
    embedding_backend: str,
    chunks_count: int,
    top_k: int,
) -> dict[str, Any]:
    overall = compute_metrics(records, top_k=top_k)
    latencies = [r["elapsed_ms"] for r in records]

    by_case_type: dict[str, dict[str, Any]] = {}
    single_records = [r for r in records if r["case_type"] == "single_chunk"]
    multi_records = [r for r in records if r["case_type"] == "multi_chunk"]
    if single_records:
        by_case_type["single_chunk"] = compute_metrics(single_records, top_k=top_k)
    if multi_records:
        by_case_type["multi_chunk"] = compute_metrics(multi_records, top_k=top_k)
        for subtype in ("same_doc", "cross_doc"):
            sub = [r for r in multi_records if r.get("subtype") == subtype]
            if sub:
                by_case_type[f"multi_chunk({subtype})"] = compute_metrics(sub, top_k=top_k)

    by_group: dict[str, dict[str, Any]] = {}
    group_names = list(dict.fromkeys(r["doc_group"] for r in records))
    for group in group_names:
        subset = [r for r in records if r["doc_group"] == group]
        by_group[group] = compute_metrics(subset, top_k=top_k)

    return {
        "pipeline": "heading_aware + hybrid(vector+BM25 RRF) + multi_query_rewrite + llm_rerank",
        "model": model,
        "embedding_backend": embedding_backend,
        "chunks_count": chunks_count,
        "top_k": top_k,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        **overall,
        "by_case_type": by_case_type,
        "by_group": by_group,
        "latency_ms": {
            "avg": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            "p50": _percentile(latencies, 50),
            "p95": _percentile(latencies, 95),
        },
    }


def render_markdown(dataset_name: str, summary: dict[str, Any], records: list[dict[str, Any]]) -> str:
    k = summary["top_k"]
    lines = [
        "# CampusCare 测试 6：完整在线 RAG 流水线关键片段召回与跨切片 Recall@K 评测报告",
        "",
        f"- **数据集**：`{dataset_name}`（共 `{summary['total']}` 题，合计 `{summary['total_targets']}` 个必选目标切片）",
        f"- **评测流水线**：`{summary['pipeline']}`",
        f"- **改写/重排模型**：`{summary['model']}` | **向量后端**：`{summary['embedding_backend']}` | **切块总数**：`{summary['chunks_count']}`",
        f"- **生成时间（UTC）**：`{summary['generated_at']}`",
        f"- **Hit@1**：**{summary['hit_1_count']}/{summary['total']}（{summary['hit_at_1']:.2%}）**",
        f"- **Hit@{k}（至少命中 1 个关键切片）**：**{summary['hit_k_count']}/{summary['total']}（{summary[f'hit_at_{k}']:.2%}）**",
        f"- **Recall@{k}（宏观平均召回率）**：**{summary[f'recall_at_{k}']:.2%}**（微观目标切片召回：**{summary['matched_targets']}/{summary['total_targets']} = {summary[f'micro_recall_at_{k}']:.2%}**）",
        f"- **Full-Hit@{k}（全部必需切片全找齐）**：**{summary['full_hit_k_count']}/{summary['total']}（{summary[f'full_hit_at_{k}']:.2%}）**",
        f"- **MRR@{k}**：`{summary[f'mrr_at_{k}']:.4f}`",
        f"- **延迟（ms）**：avg `{summary['latency_ms']['avg']}` / P50 `{summary['latency_ms']['p50']}` / P95 `{summary['latency_ms']['p95']}`",
        "",
        "## 按题型分组表现（单切片 vs 跨多切片）",
        "",
        f"| 题型 | Hit@1 | Hit@{k} | Recall@{k}（目标切片） | Full-Hit@{k} | MRR@{k} |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for ctype, m in summary["by_case_type"].items():
        lines.append(
            f"| `{ctype}` | {m['hit_1_count']}/{m['total']} ({m['hit_at_1']:.0%}) | "
            f"{m['hit_k_count']}/{m['total']} ({m[f'hit_at_{k}']:.0%}) | "
            f"{m['matched_targets']}/{m['total_targets']} ({m[f'recall_at_{k}']:.2%}) | "
            f"{m['full_hit_k_count']}/{m['total']} ({m[f'full_hit_at_{k}']:.0%}) | {m[f'mrr_at_{k}']:.4f} |"
        )

    lines.extend([
        "",
        "## 按知识库文档 / 复合分组表现",
        "",
        f"| 分组 | Hit@1 | Hit@{k} | Recall@{k}（目标切片） | Full-Hit@{k} | MRR@{k} |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for group, m in summary["by_group"].items():
        lines.append(
            f"| `{group}` | {m['hit_1_count']}/{m['total']} ({m['hit_at_1']:.0%}) | "
            f"{m['hit_k_count']}/{m['total']} ({m[f'hit_at_{k}']:.0%}) | "
            f"{m['matched_targets']}/{m['total_targets']} ({m[f'recall_at_{k}']:.2%}) | "
            f"{m['full_hit_k_count']}/{m['total']} ({m[f'full_hit_at_{k}']:.0%}) | {m[f'mrr_at_{k}']:.4f} |"
        )

    incomplete = [r for r in records if not r["full_hit_at_k"]]
    lines.extend(["", f"## 未全召回 Top-{k} 诊断（共 {len(incomplete)} 条）", ""])
    if not incomplete:
        lines.append(f"全部 {summary['total']} 道问题的所有必需关键切片均在 Top-{k} 内完整召回！")
    else:
        for r in incomplete:
            hit_desc = [
                f"✅ {t['label']} (rank={t['rank']}, {t['chunk_id']})"
                for t in r["target_results"]
                if t["matched"]
            ]
            miss_desc = [
                f"❌ {t['label']} ({t['source']} 含 {t['keywords']})"
                for t in r["target_results"]
                if not t["matched"]
            ]
            lines.append(
                f"- **`{r['id']}`**（Recall@{k}={r['recall_at_k']:.0%}）{r['title']}：{r['query']}\n"
                f"  - 已命中：{', '.join(hit_desc) if hit_desc else '无'}\n"
                f"  - 漏召回：{', '.join(miss_desc)}\n"
                f"  - 实际召回 Top-{k}：`{r['retrieved_chunk_ids']}`"
            )
    return "\n".join(lines) + "\n"


def print_console(summary: dict[str, Any], records: list[dict[str, Any]]) -> None:
    k = summary["top_k"]
    print("\n=== CampusCare 测试 6：完整在线 RAG 关键片段召回与跨切片 Recall@K 评测结果 ===")
    print(
        f"向量后端: {summary['embedding_backend']} | 切块数: {summary['chunks_count']} | "
        f"Hit@1: {summary['hit_1_count']}/{summary['total']} ({summary['hit_at_1']:.2%}) | "
        f"Hit@{k}: {summary['hit_k_count']}/{summary['total']} ({summary[f'hit_at_{k}']:.2%}) | "
        f"Recall@{k}: {summary[f'recall_at_{k}']:.2%} ({summary['matched_targets']}/{summary['total_targets']}) | "
        f"Full-Hit@{k}: {summary['full_hit_k_count']}/{summary['total']} ({summary[f'full_hit_at_{k}']:.2%}) | "
        f"MRR@{k}: {summary[f'mrr_at_{k}']:.4f} | "
        f"P50/P95: {summary['latency_ms']['p50']}ms / {summary['latency_ms']['p95']}ms"
    )
    print("-" * 102)
    print(f"{'题型 / 分组':<34} | {'Hit@1':>11} | {f'Hit@{k}':>11} | {f'Recall@{k}':>15} | {f'Full-Hit@{k}':>11} | {f'MRR@{k}':>6}")
    print("-" * 102)
    for ctype, m in summary["by_case_type"].items():
        print(
            f"{ctype:<34} | {m['hit_1_count']}/{m['total']} ({m['hit_at_1']:>4.0%}) | "
            f"{m['hit_k_count']}/{m['total']} ({m[f'hit_at_{k}']:>4.0%}) | "
            f"{m['matched_targets']:>2}/{m['total_targets']:<2} ({m[f'recall_at_{k}']:>6.2%}) | "
            f"{m['full_hit_k_count']}/{m['total']} ({m[f'full_hit_at_{k}']:>4.0%}) | {m[f'mrr_at_{k}']:>6.4f}"
        )
    print("-" * 102)
    for group, m in summary["by_group"].items():
        print(
            f"{group:<34} | {m['hit_1_count']}/{m['total']} ({m['hit_at_1']:>4.0%}) | "
            f"{m['hit_k_count']}/{m['total']} ({m[f'hit_at_{k}']:>4.0%}) | "
            f"{m['matched_targets']:>2}/{m['total_targets']:<2} ({m[f'recall_at_{k}']:>6.2%}) | "
            f"{m['full_hit_k_count']}/{m['total']} ({m[f'full_hit_at_{k}']:>4.0%}) | {m[f'mrr_at_{k}']:>6.4f}"
        )
    print("-" * 102)

    incomplete = [r for r in records if not r["full_hit_at_k"]]
    if incomplete:
        print(f"\n未全召回 Top-{k} ({len(incomplete)} 条):")
        for r in incomplete:
            missed = [t["label"] for t in r["target_results"] if not t["matched"]]
            print(
                f"  - [{r['id']}] Recall@{k}={r['recall_at_k']:.0%} | missed={missed} | got={r['retrieved_chunk_ids']}"
            )


async def run_eval(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    top_k: int = 3,
    output_dir: Path = DEFAULT_RESULTS_DIR,
    output_prefix: str = "rag_retrieval",
) -> dict[str, Any]:
    dataset = load_dataset(dataset_path)
    cases = list(dataset["cases"])
    config = load_model_config()
    model = config["model"]

    documents = load_knowledge_documents(PROJECT_DIR / "knowledge")
    chunks = split_knowledge_documents(documents, heading_aware=True)
    validate_targets_against_chunks(cases, chunks)

    knowledge_client = create_ephemeral_knowledge_client()
    collection = await asyncio.to_thread(import_knowledge_chunks, knowledge_client, chunks, allow_online_embedding=True)
    embedding_backend = (
        "siliconflow/BAAI/bge-m3 + BM25(RRF)"
        if getattr(collection, "name", "") == ONLINE_COLLECTION_NAME
        else "local-chroma + BM25(RRF)"
    )
    retriever = partial(query_knowledge_collection, collection, hybrid=True)

    records: list[dict[str, Any]] = []
    async with create_model_client(config) as client:
        total = len(cases)
        for idx, case in enumerate(cases, start=1):
            targets = get_expected_targets(case)
            case_type = case.get("case_type") or ("multi_chunk" if len(targets) > 1 else "single_chunk")
            doc_group = case.get("doc_group") or targets[0]["source"]
            print(f"[{idx}/{total}] 评测 {case['id']} ({doc_group}, 目标切片数={len(targets)}) ...", flush=True)

            started = perf_counter()
            with redirect_stdout(io.StringIO()):
                matches = await search_knowledge(
                    case["query"],
                    client,
                    model,
                    cache={},
                    retriever=retriever,
                    top_k=top_k,
                )
            elapsed_ms = round((perf_counter() - started) * 1000, 2)
            eval_result = evaluate_case_matches(matches, targets, top_k=top_k)

            records.append({
                "id": case["id"],
                "case_type": case_type,
                "subtype": case.get("subtype"),
                "doc_group": doc_group,
                "title": case["title"],
                "query": case["query"],
                **eval_result,
                "retrieved_chunk_ids": [item.get("chunk_id") for item in matches],
                "retrieved_preview": [
                    {
                        "chunk_id": item.get("chunk_id"),
                        "score": item.get("score"),
                        "snippet": (item.get("content") or "")[:120],
                    }
                    for item in matches
                ],
                "elapsed_ms": elapsed_ms,
            })

    summary = summarize(
        records,
        model=model,
        embedding_backend=embedding_backend,
        chunks_count=len(chunks),
        top_k=top_k,
    )
    report = {
        "dataset": dataset.get("dataset_name", dataset_path.stem),
        "summary": summary,
        "cases": records,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{output_prefix}.json"
    md_path = output_dir / f"{output_prefix}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report["dataset"], summary, records), encoding="utf-8")

    print_console(summary, records)
    print(f"\n报告已保存：\n  - JSON: {json_path}\n  - Markdown: {md_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="CampusCare 测试 6：完整在线 RAG 流水线关键片段召回与跨切片 Recall@K 评测")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="RAG 检索数据集路径")
    parser.add_argument("--top-k", type=int, default=3, help="返回与评估的 Top-K 数量（默认 3，与线上一致）")
    parser.add_argument("--output-prefix", default="rag_retrieval", help="报告文件名前缀")
    args = parser.parse_args()
    asyncio.run(run_eval(dataset_path=args.dataset, top_k=args.top_k, output_prefix=args.output_prefix))


if __name__ == "__main__":
    main()
