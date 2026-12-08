"""CampusCare 测试 6 消融实验：独立量化「多查询改写（Rewrite）」与「LLM 重排（Rerank）」的效果与延迟代价。

在相同知识库切块（heading_aware）与相同混合检索底座（BAAI/bge-m3 + BM25 RRF）下，对比 4 组控制变量配置：
  1. hybrid_only        : 无改写 + 无重排（单查询混合检索直出 Top-3）
  2. rewrite_only       : 有改写 + 无重排（多查询改写并发召回合并，按 RRF 分直出 Top-3）
  3. rerank_only        : 无改写 + 有重排（单查询混合检索取 Top-5 后交 LLM 重排截断 Top-3）
  4. full_rewrite_rerank: 有改写 + 有重排（完整在线流水线）
"""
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
    rerank_knowledge,
    retrieve_multiple_queries,
    rewrite_knowledge_queries,
    split_knowledge_documents,
)
from campuscare.knowledge.vector_store import (
    ONLINE_COLLECTION_NAME,
    create_ephemeral_knowledge_client,
    import_knowledge_chunks,
    query_knowledge_collection,
)
from campuscare.llm_client import create_model_client, load_model_config
from evals.runners.eval_rag import (
    DEFAULT_DATASET_PATH,
    DEFAULT_RESULTS_DIR,
    _percentile,
    compute_metrics,
    evaluate_case_matches,
    get_expected_targets,
    load_dataset,
    validate_targets_against_chunks,
)

CONFIG_SPECS = [
    ("hybrid_only", "A. 仅混合检索（无改写 / 无重排）"),
    ("rewrite_only", "B. +多查询改写（无重排）"),
    ("rerank_only", "C. +LLM 重排（无改写）"),
    ("full_rewrite_rerank", "D. 完整流水线（改写 + 重排）"),
]


def summarize_config(records: list[dict[str, Any]], top_k: int) -> dict[str, Any]:
    overall = compute_metrics(records, top_k=top_k)
    single = [r for r in records if r["case_type"] == "single_chunk"]
    multi = [r for r in records if r["case_type"] == "multi_chunk"]
    same_doc = [r for r in multi if r.get("subtype") == "same_doc"]
    cross_doc = [r for r in multi if r.get("subtype") == "cross_doc"]
    latencies = [r["elapsed_ms"] for r in records]

    by_group: dict[str, dict[str, Any]] = {}
    for group in dict.fromkeys(r["doc_group"] for r in records):
        sub = [r for r in records if r["doc_group"] == group]
        by_group[group] = compute_metrics(sub, top_k=top_k)

    return {
        "overall": overall,
        "single_chunk": compute_metrics(single, top_k=top_k) if single else None,
        "multi_chunk": compute_metrics(multi, top_k=top_k) if multi else None,
        "multi_same_doc": compute_metrics(same_doc, top_k=top_k) if same_doc else None,
        "multi_cross_doc": compute_metrics(cross_doc, top_k=top_k) if cross_doc else None,
        "by_group": by_group,
        "latency_ms": {
            "avg": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            "p50": _percentile(latencies, 50),
            "p95": _percentile(latencies, 95),
        },
    }


def collect_diff_cases(
    cases: list[dict[str, Any]],
    records_by_cfg: dict[str, list[dict[str, Any]]],
    top_k: int,
) -> list[dict[str, Any]]:
    """筛出在 4 组配置间召回结果（Recall@K / Full-Hit@K / Hit@1）出现差异的案例，方便直观归因。"""
    diffs: list[dict[str, Any]] = []
    for idx, case in enumerate(cases):
        snapshots = {}
        sigs = set()
        for key, _ in CONFIG_SPECS:
            r = records_by_cfg[key][idx]
            sig = (r["hit_at_1"], r["recall_at_k"], r["full_hit_at_k"])
            sigs.add(sig)
            snapshots[key] = {
                "hit_at_1": r["hit_at_1"],
                "recall_at_k": r["recall_at_k"],
                "full_hit_at_k": r["full_hit_at_k"],
                "first_relevant_rank": r["first_relevant_rank"],
                "retrieved_chunk_ids": r["retrieved_chunk_ids"],
                "missed_targets": [t["label"] for t in r["target_results"] if not t["matched"]],
            }
        if len(sigs) > 1 or any(not snapshots[k]["full_hit_at_k"] for k, _ in CONFIG_SPECS):
            diffs.append({
                "id": case["id"],
                "case_type": records_by_cfg["hybrid_only"][idx]["case_type"],
                "subtype": case.get("subtype"),
                "title": case["title"],
                "query": case["query"],
                "snapshots": snapshots,
            })
    return diffs


def render_markdown(report: dict[str, Any]) -> str:
    k = report["top_k"]
    summary = report["summary"]
    lines = [
        "# CampusCare 测试 6 消融实验报告：多查询改写（Rewrite）vs LLM 重排（Rerank）",
        "",
        f"- **数据集**：`{report['dataset']}`（共 `{report['total_cases']}` 题，其中单切片 `{report['single_cases']}` 题、跨多切片 `{report['multi_cases']}` 题）",
        f"- **固定底座**：`heading_aware` 切块（`{report['chunks_count']}` 块）+ `{report['embedding_backend']}` | **模型**：`{report['model']}` | **Top-K**：`{k}`",
        f"- **生成时间（UTC）**：`{report['generated_at']}`",
        "",
        f"## 1. 全量 {report['total_cases']} 题总对比",
        "",
        f"| 配置 | Hit@1 | Hit@{k} | Recall@{k}（目标切片） | Full-Hit@{k} | MRR@{k} | P50 延迟 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key, label in CONFIG_SPECS:
        m = summary[key]["overall"]
        p50 = summary[key]["latency_ms"]["p50"]
        lines.append(
            f"| {label} | {m['hit_1_count']}/{m['total']} ({m['hit_at_1']:.2%}) | "
            f"{m['hit_k_count']}/{m['total']} ({m[f'hit_at_{k}']:.2%}) | "
            f"{m['matched_targets']}/{m['total_targets']} ({m[f'recall_at_{k}']:.2%}) | "
            f"{m['full_hit_k_count']}/{m['total']} ({m[f'full_hit_at_{k}']:.2%}) | "
            f"{m[f'mrr_at_{k}']:.4f} | {p50} ms |"
        )

    lines.extend([
        "",
        "## 2. 按难度 / 题型分组对比（Recall@K / Hit@1）",
        "",
        "| 分组 | A. 仅混合检索 | B. +多查询改写 | C. +LLM 重排 | D. 完整流水线 |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    groups = list(summary["hybrid_only"]["by_group"].keys())
    for g in groups:
        cells = []
        for key, _ in CONFIG_SPECS:
            gm = summary[key]["by_group"][g]
            cells.append(
                f"R={gm['matched_targets']}/{gm['total_targets']}({gm[f'recall_at_{k}']:.0%}) / H1={gm['hit_at_1']:.0%}"
            )
        lines.append(f"| `{g}` | " + " | ".join(cells) + " |")

    diffs = report["diff_cases"]
    lines.extend(["", f"## 3. 出现差异或未全召回的典型案例（共 {len(diffs)} 条）", ""])
    if not diffs:
        lines.append("4 组配置在全部 28 题上均达到 Hit@1=100%、Recall@3=100%（无差异案例）。")
    else:
        for d in diffs:
            lines.append(f"### `{d['id']}` {d['title']}")
            lines.append(f"- 查询：{d['query']}")
            for key, label in CONFIG_SPECS:
                snap = d["snapshots"][key]
                status = "✅ 全中" if snap["full_hit_at_k"] else f"⚠️ 漏召回 {snap['missed_targets']}"
                lines.append(
                    f"  - **{label}**：{status} | Hit@1=`{snap['hit_at_1']}` | Recall@{k}=`{snap['recall_at_k']:.0%}` | Top-{k}=`{snap['retrieved_chunk_ids']}`"
                )
            lines.append("")

    return "\n".join(lines) + "\n"


def print_console(report: dict[str, Any]) -> None:
    k = report["top_k"]
    summary = report["summary"]
    print("\n=== CampusCare 测试 6 消融实验：改写（Rewrite）vs 重排（Rerank） ===")
    print(f"底座: {report['embedding_backend']} | 切块: {report['chunks_count']} | 模型: {report['model']} | 题数: {report['total_cases']}")
    print("-" * 114)
    print(f"{'配置':<34} | {'Hit@1':>12} | {f'Recall@{k}':>16} | {f'Full-Hit@{k}':>12} | {f'MRR@{k}':>7} | {'P50延迟':>10}")
    print("-" * 114)
    for key, label in CONFIG_SPECS:
        m = summary[key]["overall"]
        p50 = summary[key]["latency_ms"]["p50"]
        print(
            f"{label:<32} | {m['hit_1_count']:>2}/{m['total']:<2} ({m['hit_at_1']:>5.1%}) | "
            f"{m['matched_targets']:>2}/{m['total_targets']:<2} ({m[f'recall_at_{k}']:>6.2%}) | "
            f"{m['full_hit_k_count']:>2}/{m['total']:<2} ({m[f'full_hit_at_{k}']:>5.1%}) | "
            f"{m[f'mrr_at_{k}']:>7.4f} | {p50:>7.1f} ms"
        )
    print("-" * 114)
    print(f"拆题型（单切片 {report['single_cases']} 题 vs 跨多切片 {report['multi_cases']} 题）:")
    for key, label in CONFIG_SPECS:
        s = summary[key]["single_chunk"]
        mu = summary[key]["multi_chunk"]
        print(
            f"  {label:<32} | 单切片 Hit@1={s['hit_at_1']:.1%} MRR={s[f'mrr_at_{k}']:.4f} | "
            f"跨多切片 Recall@{k}={mu[f'recall_at_{k}']:.2%} ({mu['matched_targets']}/{mu['total_targets']}) "
            f"Full-Hit={mu['full_hit_k_count']}/{mu['total']}"
        )
    print(f"\n差异/未全召回案例数: {len(report['diff_cases'])}")
    for d in report["diff_cases"]:
        brief = " | ".join(
            f"{k_name}:R={d['snapshots'][k_name]['recall_at_k']:.0%}(H1={'Y' if d['snapshots'][k_name]['hit_at_1'] else 'N'})"
            for k_name, _ in CONFIG_SPECS
        )
        print(f"  - [{d['id']}] {brief}")


async def run_ablation(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    top_k: int = 3,
    output_dir: Path = DEFAULT_RESULTS_DIR,
    output_prefix: str = "rag_ablation",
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

    records_by_cfg: dict[str, list[dict[str, Any]]] = {key: [] for key, _ in CONFIG_SPECS}

    async with create_model_client(config) as client:
        total = len(cases)
        for idx, case in enumerate(cases, start=1):
            targets = get_expected_targets(case)
            case_type = case.get("case_type") or ("multi_chunk" if len(targets) > 1 else "single_chunk")
            doc_group = case.get("doc_group") or targets[0]["source"]
            query = case["query"]
            print(f"[{idx}/{total}] 消融评测 {case['id']} ({doc_group}) ...", flush=True)

            with redirect_stdout(io.StringIO()):
                # A. hybrid_only：单查询混合检索直出 Top-K
                t0 = perf_counter()
                matches_a = await asyncio.to_thread(retriever, query, top_k)
                ms_a = round((perf_counter() - t0) * 1000, 2)

                # C. rerank_only：单查询混合检索取 max(5, top_k) 后交 LLM 重排
                t0 = perf_counter()
                single_pool = await asyncio.to_thread(retriever, query, max(5, top_k))
                matches_c = await rerank_knowledge(query, single_pool, client, model, top_k=top_k)
                ms_c = round((perf_counter() - t0) * 1000, 2)

                # B. rewrite_only：多查询改写 + 并发混合召回，按 RRF 分直出 Top-K
                t0 = perf_counter()
                rewritten_queries = await rewrite_knowledge_queries(query, client, model)
                multi_pool = await retrieve_multiple_queries(
                    rewritten_queries, retriever=retriever, top_k=max(5, top_k),
                )
                ms_b = round((perf_counter() - t0) * 1000, 2)
                matches_b = multi_pool[:top_k]

                # D. full_rewrite_rerank：在 B 的同一候选池上执行 LLM 重排（严格控制变量）
                t_rerank0 = perf_counter()
                matches_d = await rerank_knowledge(query, multi_pool, client, model, top_k=top_k)
                ms_rerank_d = (perf_counter() - t_rerank0) * 1000
                ms_d = round(ms_b + ms_rerank_d, 2)

            per_cfg = {
                "hybrid_only": (matches_a, ms_a, [query]),
                "rewrite_only": (matches_b, ms_b, rewritten_queries),
                "rerank_only": (matches_c, ms_c, [query]),
                "full_rewrite_rerank": (matches_d, ms_d, rewritten_queries),
            }
            for cfg_key, (matches, elapsed_ms, used_queries) in per_cfg.items():
                eval_res = evaluate_case_matches(matches, targets, top_k=top_k)
                records_by_cfg[cfg_key].append({
                    "id": case["id"],
                    "case_type": case_type,
                    "subtype": case.get("subtype"),
                    "doc_group": doc_group,
                    "title": case["title"],
                    "query": query,
                    "queries_used": used_queries,
                    **eval_res,
                    "retrieved_chunk_ids": [item.get("chunk_id") for item in matches],
                    "elapsed_ms": elapsed_ms,
                })

    summary = {key: summarize_config(records_by_cfg[key], top_k=top_k) for key, _ in CONFIG_SPECS}
    diff_cases = collect_diff_cases(cases, records_by_cfg, top_k=top_k)

    report = {
        "dataset": dataset.get("dataset_name", dataset_path.stem),
        "model": model,
        "embedding_backend": embedding_backend,
        "chunks_count": len(chunks),
        "top_k": top_k,
        "total_cases": len(cases),
        "single_cases": sum(1 for r in records_by_cfg["hybrid_only"] if r["case_type"] == "single_chunk"),
        "multi_cases": sum(1 for r in records_by_cfg["hybrid_only"] if r["case_type"] == "multi_chunk"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "diff_cases": diff_cases,
        "records_by_config": records_by_cfg,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{output_prefix}.json"
    md_path = output_dir / f"{output_prefix}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")

    print_console(report)
    print(f"\n消融报告已保存：\n  - JSON: {json_path}\n  - Markdown: {md_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="CampusCare 测试 6 消融实验：Rewrite vs Rerank")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="RAG 检索数据集路径")
    parser.add_argument("--top-k", type=int, default=3, help="返回与评估的 Top-K 数量（默认 3）")
    parser.add_argument("--output-prefix", default="rag_ablation", help="报告文件名前缀")
    args = parser.parse_args()
    asyncio.run(run_ablation(dataset_path=args.dataset, top_k=args.top_k, output_prefix=args.output_prefix))


if __name__ == "__main__":
    main()
