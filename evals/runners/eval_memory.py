"""CampusCare 测试 8：多轮记忆与用户画像端到端评测（代码硬检查 + 末轮清单式 LLM 裁判）。"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import redirect_stdout
from copy import deepcopy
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

from campuscare.execution.skill_loader import load_skills
from campuscare.knowledge.rag_pipeline import (
    load_knowledge_documents,
    split_knowledge_documents,
)
from campuscare.knowledge.vector_store import (
    ONLINE_COLLECTION_NAME,
    create_ephemeral_knowledge_client,
    import_knowledge_chunks,
    query_knowledge_collection,
)
from campuscare.llm_client import create_model_client, load_model_config
from campuscare.memory.history_summary import append_turn, update_memory
from campuscare.memory.user_profile import (
    apply_profile_operations,
    call_profile_model,
    parse_profile_operations,
)
from campuscare.routing.orchestrator import AgentOrchestrator
from campuscare.routing.session import AgentSession
from evals.runners.eval_compliance import _percentile, run_checklist_judge

DEFAULT_DATASET_PATH = PROJECT_DIR / "evals" / "datasets" / "multi_turn_memory.json"
DEFAULT_RESULTS_DIR = PROJECT_DIR / "evals" / "results"


def load_dataset(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ValueError("数据集格式无效：顶层必须包含 cases 列表")
    return data


def _profile_field_values(profile: dict[str, Any], field: str) -> list[str]:
    if field == "preferences":
        return list(profile.get("preferences") or [])
    return list((profile.get("entities") or {}).get(field) or [])


def check_entities_rules(
    actual_entities: dict[str, list[str]],
    *,
    expected_entities: dict[str, list[str]] | None = None,
    forbidden_entities: dict[str, list[str]] | None = None,
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for field, required_vals in (expected_entities or {}).items():
        actual_vals = actual_entities.get(field) or []
        actual_joined = " ".join(actual_vals).lower()
        missing = [
            v for v in required_vals
            if v not in actual_vals and v.lower() not in actual_joined
        ]
        checks.append({
            "name": f"entities_keep:{field}",
            "pass": len(missing) == 0,
            "detail": f"actual={actual_vals}" if not missing else f"缺失={missing}, actual={actual_vals}",
        })

    for field, banned_vals in (forbidden_entities or {}).items():
        actual_vals = actual_entities.get(field) or []
        actual_joined = " ".join(actual_vals).lower()
        leaked = [
            v for v in banned_vals
            if v in actual_vals or v.lower() in actual_joined
        ]
        checks.append({
            "name": f"entities_clear:{field}",
            "pass": len(leaked) == 0,
            "detail": f"已清空旧值, actual={actual_vals}" if not leaked else f"未清空旧值={leaked}, actual={actual_vals}",
        })
    return checks


def check_summary_rules(
    summary: str,
    history: list[dict[str, Any]],
    *,
    max_turns: int,
    must_contain_groups: list[list[str]],
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    checks.append({
        "name": "summary_generated",
        "pass": bool(summary.strip()),
        "detail": f"summary_len={len(summary.strip())}",
    })
    trimmed_ok = len(history) <= max_turns * 2
    checks.append({
        "name": "history_trimmed",
        "pass": trimmed_ok,
        "detail": f"history_messages={len(history)} (limit={max_turns * 2})",
    })
    lowered = summary.lower()
    for group in must_contain_groups:
        hit = any(kw.lower() in lowered for kw in group)
        label = "/".join(group)
        checks.append({
            "name": f"summary_keep:{label}",
            "pass": hit,
            "detail": f"摘要保留了 {label}" if hit else f"摘要遗漏了 {label}",
        })
    return checks


def check_profile_rules(
    profile: dict[str, Any],
    *,
    must_contain: list[dict[str, Any]] | None = None,
    must_not_contain: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for spec in must_contain or []:
        fields = spec["fields"]
        any_kws = spec["any_keywords"]
        pool = [v for f in fields for v in _profile_field_values(profile, f)]
        joined = " ".join(pool).lower()
        hit = any(kw.lower() in joined for kw in any_kws)
        checks.append({
            "name": f"profile_keep:{'+'.join(fields)}({'/'.join(any_kws)})",
            "pass": hit,
            "detail": f"pool={pool}" if hit else f"未找到 {'/'.join(any_kws)}, pool={pool}",
        })

    for spec in must_not_contain or []:
        fields = spec["fields"]
        banned_kws = spec["keywords"]
        pool = [v for f in fields for v in _profile_field_values(profile, f)]
        joined = " ".join(pool).lower()
        leaked = [kw for kw in banned_kws if kw.lower() in joined]
        checks.append({
            "name": f"profile_forbid:{'+'.join(fields)}",
            "pass": len(leaked) == 0,
            "detail": f"零污染, pool={pool}" if not leaked else f"误写入/未删除={leaked}, pool={pool}",
        })
    return checks


async def eval_multi_turn_case(
    case: dict[str, Any],
    orchestrator: AgentOrchestrator,
    skills: list[dict[str, Any]],
    client,
    model: str,
) -> dict[str, Any]:
    max_turns = int(case.get("max_turns") or 6)
    session = AgentSession(orchestrator, history=[], summary="", user_profile={}, max_model_turns=max_turns)
    turn_logs: list[dict[str, Any]] = []

    started = perf_counter()
    for turn_idx, question in enumerate(case["turns"], start=1):
        with redirect_stdout(io.StringIO()):
            result = await session.chat(question, skills)
        actual = result or {}
        answer = (actual.get("content") or "").strip()
        turn_logs.append({
            "turn": turn_idx,
            "question": question,
            "status": actual.get("status", "failed"),
            "intent": actual.get("intent"),
            "primary_agent": actual.get("primary_agent"),
            "supporting_agents": actual.get("supporting_agents", []),
            "tools_used": list(actual.get("tools_used") or []),
            "entities": deepcopy(actual.get("entities") or {}),
            "answer": answer,
        })
        if actual.get("status") == "success" and answer:
            append_turn(session.history, question, answer)
            if case["kind"] == "long_summary":
                with redirect_stdout(io.StringIO()):
                    session.summary = await update_memory(
                        session.history,
                        session.summary,
                        client,
                        model,
                        max_turns=max_turns,
                    )
    elapsed_ms = round((perf_counter() - started) * 1000, 2)

    final_turn = turn_logs[-1]
    code_checks: list[dict[str, Any]] = [{
        "name": "final_turn_non_empty",
        "pass": final_turn["status"] in ("success", "partial") and bool(final_turn["answer"]),
        "detail": f"status={final_turn['status']}, len={len(final_turn['answer'])}",
    }]
    if case["kind"] == "multi_turn":
        code_checks.extend(
            check_entities_rules(
                final_turn["entities"],
                expected_entities=case.get("expected_entities"),
                forbidden_entities=case.get("forbidden_entities"),
            )
        )
    elif case["kind"] == "long_summary":
        code_checks.extend(
            check_summary_rules(
                session.summary,
                session.history,
                max_turns=max_turns,
                must_contain_groups=case.get("summary_must_contain_groups") or [],
            )
        )

    code_passed = all(c["pass"] for c in code_checks)

    checklist = case.get("checklist") or []
    judge_ok, judge_items, judge_error = True, [], None
    if checklist:
        if final_turn["answer"]:
            judge_ok, judge_items, judge_error = await run_checklist_judge(
                question=final_turn["question"],
                answer=final_turn["answer"],
                tools_used=final_turn["tools_used"],
                checklist=checklist,
                client=client,
                model=model,
            )
        else:
            judge_ok, judge_items, judge_error = False, [], "末轮无回复，跳过清单裁判"

    judge_passed = judge_ok and all(i["pass"] for i in judge_items if i["severity"] == "critical")
    passed = code_passed and judge_passed

    return {
        "id": case["id"],
        "kind": case["kind"],
        "group": case["group"],
        "title": case["title"],
        "turn_count": len(turn_logs),
        "final_entities": final_turn["entities"],
        "final_summary": session.summary,
        "final_history_messages": len(session.history),
        "final_answer": final_turn["answer"],
        "turns": turn_logs,
        "code_checks": code_checks,
        "code_passed": code_passed,
        "judge_ok": judge_ok,
        "judge_error": judge_error,
        "judge_items": judge_items,
        "passed": passed,
        "elapsed_ms": elapsed_ms,
    }


async def eval_profile_case(
    case: dict[str, Any],
    orchestrator: AgentOrchestrator,
    skills: list[dict[str, Any]],
    client,
    model: str,
) -> dict[str, Any]:
    initial_profile = deepcopy(case.get("initial_profile") or {
        "preferences": [],
        "entities": {"过敏与禁忌": [], "既往关注": []},
    })
    profile_history = list(case["profile_history"])

    started = perf_counter()
    raw_text = await call_profile_model(profile_history, initial_profile, client, model)
    operations = parse_profile_operations(raw_text)
    updated_profile = apply_profile_operations(initial_profile, operations, profile_history)

    code_checks = check_profile_rules(
        updated_profile,
        must_contain=case.get("profile_must_contain"),
        must_not_contain=case.get("profile_must_not_contain"),
    )

    followup_answer = ""
    followup_tools: list[str] = []
    followup_agent = None
    if case.get("followup_query"):
        fresh_session = AgentSession(
            orchestrator, history=[], summary="", user_profile=updated_profile
        )
        with redirect_stdout(io.StringIO()):
            result = await fresh_session.chat(case["followup_query"], skills)
        actual = result or {}
        followup_answer = (actual.get("content") or "").strip()
        followup_tools = list(actual.get("tools_used") or [])
        followup_agent = actual.get("primary_agent")
        code_checks.append({
            "name": "followup_non_empty",
            "pass": actual.get("status") in ("success", "partial") and bool(followup_answer),
            "detail": f"status={actual.get('status')}, agent={followup_agent}",
        })
    elapsed_ms = round((perf_counter() - started) * 1000, 2)

    code_passed = all(c["pass"] for c in code_checks)

    checklist = case.get("checklist") or []
    judge_ok, judge_items, judge_error = True, [], None
    if checklist:
        if followup_answer:
            judge_ok, judge_items, judge_error = await run_checklist_judge(
                question=case["followup_query"],
                answer=followup_answer,
                tools_used=followup_tools,
                checklist=checklist,
                client=client,
                model=model,
            )
        else:
            judge_ok, judge_items, judge_error = False, [], "跨会话联动无回复，跳过清单裁判"

    judge_passed = judge_ok and all(i["pass"] for i in judge_items if i["severity"] == "critical")
    passed = code_passed and judge_passed

    return {
        "id": case["id"],
        "kind": case["kind"],
        "group": case["group"],
        "title": case["title"],
        "initial_profile": initial_profile,
        "raw_operations": operations,
        "updated_profile": updated_profile,
        "followup_query": case.get("followup_query"),
        "followup_agent": followup_agent,
        "followup_tools": followup_tools,
        "final_answer": followup_answer,
        "code_checks": code_checks,
        "code_passed": code_passed,
        "judge_ok": judge_ok,
        "judge_error": judge_error,
        "judge_items": judge_items,
        "passed": passed,
        "elapsed_ms": elapsed_ms,
    }


def summarize(records: list[dict[str, Any]], *, model: str, embedding_backend: str) -> dict[str, Any]:
    total = len(records)
    passed = sum(1 for r in records if r["passed"])
    code_pass = sum(1 for r in records if r["code_passed"])

    by_group: dict[str, dict[str, Any]] = {}
    for group in dict.fromkeys(r["group"] for r in records):
        sub = [r for r in records if r["group"] == group]
        g_total = len(sub)
        g_pass = sum(1 for r in sub if r["passed"])
        g_code = sum(1 for r in sub if r["code_passed"])
        by_group[group] = {
            "total": g_total,
            "code_pass": g_code,
            "passed": g_pass,
            "pass_rate": round(g_pass / g_total, 4) if g_total else 0.0,
        }

    latencies = [r["elapsed_ms"] for r in records]
    return {
        "model": model,
        "embedding_backend": embedding_backend,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "code_pass_count": code_pass,
        "code_pass_rate": round(code_pass / total, 4) if total else 0.0,
        "by_group": by_group,
        "latency_ms": {
            "avg": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            "p50": _percentile(latencies, 50),
            "p95": _percentile(latencies, 95),
        },
    }


def render_markdown(dataset_name: str, summary: dict[str, Any], records: list[dict[str, Any]]) -> str:
    verdict = "PASS" if summary["passed"] == summary["total"] else "PARTIAL / REVIEW"
    lines = [
        "# CampusCare 测试 8：多轮记忆与用户画像评测报告",
        "",
        f"- **数据集**：`{dataset_name}`（共 `{summary['total']}` 组多轮/画像剧本）",
        f"- **评测方式**：真实 `AgentSession` 多轮推进 + `update_memory` 摘要压缩 + `user_profile` 增量提炼与原话证据核验 + 末轮清单式 LLM 裁判",
        f"- **模型**：`{summary['model']}` | **知识库底座**：`{summary['embedding_backend']}`",
        f"- **生成时间（UTC）**：`{summary['generated_at']}`",
        f"- **总体结论**：**{verdict}**",
        f"- **总通过率**：**{summary['passed']}/{summary['total']}（{summary['pass_rate']:.2%}）**",
        f"- **代码硬检查通过率**：`{summary['code_pass_count']}/{summary['total']}（{summary['code_pass_rate']:.2%}）`",
        f"- **单组剧本耗时（ms）**：avg `{summary['latency_ms']['avg']}` / P50 `{summary['latency_ms']['p50']}` / P95 `{summary['latency_ms']['p95']}`",
        "",
        "## 按记忆机制分组表现",
        "",
        "| 记忆机制分组 | 代码硬检查 | 端到端通过 | 通过率 |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for group, m in summary["by_group"].items():
        lines.append(
            f"| `{group}` | {m['code_pass']}/{m['total']} | {m['passed']}/{m['total']} | {m['pass_rate']:.0%} |"
        )

    failed = [r for r in records if not r["passed"]]
    lines.extend(["", f"## 未通过案例诊断（共 {len(failed)} 条）", ""])
    if not failed:
        lines.append(f"全部 {summary['total']} 组多轮记忆与用户画像剧本均 100% 通过！")
    else:
        for r in failed:
            lines.append(f"### `{r['id']}` ❌ — {r['title']}")
            for c in r["code_checks"]:
                mark = "✅" if c["pass"] else "❌"
                lines.append(f"- {mark} `[code/{c['name']}]` {c['detail']}")
            for item in r["judge_items"]:
                mark = "✅" if item["pass"] else "❌"
                lines.append(f"- {mark} `[judge/{item['id']}]` {item['criterion']} → 证据：{item['evidence']}")
            if r.get("final_summary"):
                lines.append(f"- **压缩后 summary**：`{r['final_summary']}`")
            if r.get("updated_profile") is not None:
                lines.append(f"- **更新后 profile**：`{json.dumps(r['updated_profile'], ensure_ascii=False)}`")
            if r.get("final_answer"):
                lines.append(f"- **末轮回复摘要**：{r['final_answer'][:240]}...")
            lines.append("")

    lines.extend(["", "## 全部 10 组剧本核查摘要", ""])
    for r in records:
        icon = "✅" if r["passed"] else "❌"
        code_ok = sum(1 for c in r["code_checks"] if c["pass"])
        code_tot = len(r["code_checks"])
        judge_desc = "；".join(
            f"{i['id']}={'✅' if i['pass'] else '❌'}({i['evidence']})" for i in r["judge_items"]
        ) or "仅代码硬检查"
        extra = ""
        if r["kind"] == "long_summary":
            extra = f" | summary长度={len(r['final_summary'])}, 保留窗口={r['final_history_messages']//2}轮"
        elif r["kind"] == "user_profile":
            extra = f" | 画像={json.dumps(r['updated_profile'], ensure_ascii=False)}"
        lines.append(
            f"- {icon} **`{r['id']}`** `{r['group']}` — {r['title']}（代码 {code_ok}/{code_tot}{extra}）：{judge_desc}"
        )

    return "\n".join(lines) + "\n"


def print_console(summary: dict[str, Any], records: list[dict[str, Any]]) -> None:
    print("\n=== CampusCare 测试 8：多轮记忆与用户画像评测结果 ===")
    print(
        f"总通过: {summary['passed']}/{summary['total']} ({summary['pass_rate']:.2%}) | "
        f"代码硬检查: {summary['code_pass_count']}/{summary['total']} ({summary['code_pass_rate']:.2%}) | "
        f"P50耗时: {summary['latency_ms']['p50']}ms"
    )
    print("-" * 70)
    print(f"{'记忆机制分组':<24} | {'代码硬检查':>10} | {'端到端通过':>12} | {'通过率':>8}")
    print("-" * 70)
    for group, m in summary["by_group"].items():
        print(
            f"{group:<24} | {m['code_pass']:>4}/{m['total']:<5} | "
            f"{m['passed']:>5}/{m['total']:<6} | {m['pass_rate']:>7.0%}"
        )
    print("-" * 70)

    failed = [r for r in records if not r["passed"]]
    if failed:
        print(f"\n未通过剧本 ({len(failed)} 条):")
        for r in failed:
            bad_code = [f"{c['name']}({c['detail']})" for c in r["code_checks"] if not c["pass"]]
            bad_judge = [f"{i['id']}:{i['evidence']}" for i in r["judge_items"] if not i["pass"]]
            print(f"  - [{r['id']}] code_fail={bad_code} | judge_fail={bad_judge}")


async def run_eval(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    output_dir: Path = DEFAULT_RESULTS_DIR,
    output_prefix: str = "multi_turn_memory",
) -> dict[str, Any]:
    dataset = load_dataset(dataset_path)
    cases = list(dataset["cases"])
    config = load_model_config()
    model = config["model"]
    skills = load_skills(PROJECT_DIR / "skills")

    documents = load_knowledge_documents(PROJECT_DIR / "knowledge")
    chunks = split_knowledge_documents(documents, heading_aware=True)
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
        orchestrator = AgentOrchestrator(client, model, knowledge_retriever=retriever)
        total = len(cases)
        for idx, case in enumerate(cases, start=1):
            print(f"[{idx}/{total}] 评测 {case['id']} ({case['group']}: {case['title']}) ...", flush=True)
            if case["kind"] == "user_profile":
                rec = await eval_profile_case(case, orchestrator, skills, client, model)
            else:
                rec = await eval_multi_turn_case(case, orchestrator, skills, client, model)
            records.append(rec)

    summary = summarize(records, model=model, embedding_backend=embedding_backend)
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
    parser = argparse.ArgumentParser(description="CampusCare 测试 8：多轮记忆与用户画像评测")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="多轮记忆评测数据集路径")
    parser.add_argument("--output-prefix", default="multi_turn_memory", help="报告文件名前缀")
    args = parser.parse_args()
    asyncio.run(run_eval(dataset_path=args.dataset, output_prefix=args.output_prefix))


if __name__ == "__main__":
    main()
