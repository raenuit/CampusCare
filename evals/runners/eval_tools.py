"""CampusCare 测试 5：全角色工具调用模块专项在线评测（必调召回、参数校验合规、关键参数准确性与负例防乱调）。"""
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

from campuscare.execution.skill_loader import load_skills
from campuscare.knowledge.rag_pipeline import load_knowledge_documents, split_knowledge_documents
from campuscare.knowledge.vector_store import (
    create_ephemeral_knowledge_client,
    import_knowledge_chunks,
    query_knowledge_collection,
)
from campuscare.llm_client import create_model_client, load_model_config
from campuscare.routing.orchestrator import AgentOrchestrator
from campuscare.routing.session import AgentSession

DEFAULT_DATASET_PATH = PROJECT_DIR / "evals" / "datasets" / "tool_calling.json"
DEFAULT_RESULTS_DIR = PROJECT_DIR / "evals" / "results"

CATEGORY_LABELS = {
    "symptom_tools": "symptom 症状工具",
    "medication_tools": "medication 用药工具",
    "clinic_tools": "clinic 校医院工具",
    "general_tools": "general 导诊工具",
    "no_tool_needed": "负例: 无需调工具(防乱调)",
}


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


def _validate_arg_checks(tool_trace: list[dict[str, Any]], arg_checks: dict[str, dict[str, Any]]) -> list[str]:
    failures: list[str] = []
    for tool_name, rules in arg_checks.items():
        matching_calls = [
            entry for entry in tool_trace
            if entry.get("tool_name") == tool_name and entry.get("success")
        ]
        if not matching_calls:
            continue
        args = matching_calls[0].get("arguments") or {}

        if "temperature_c_approx" in rules:
            expected_temp = float(rules["temperature_c_approx"])
            actual_temp = args.get("temperature_c")
            if not isinstance(actual_temp, (int, float)) or abs(float(actual_temp) - expected_temp) > 0.2:
                failures.append(f"{tool_name} 体温参数偏差：actual={actual_temp}, expected≈{expected_temp}")

        if "category_in" in rules:
            allowed_cats = rules["category_in"]
            actual_cat = args.get("category")
            if actual_cat not in allowed_cats:
                failures.append(f"{tool_name} 类别参数偏差：actual={actual_cat}, allowed={allowed_cats}")

        if "min_medications" in rules:
            meds = args.get("medications")
            if not isinstance(meds, list) or len(meds) < int(rules["min_medications"]):
                failures.append(f"{tool_name} 药物列表不足：actual={meds}, expected>={rules['min_medications']}")

    return failures


async def evaluate_one(
    case: dict[str, Any],
    orchestrator: AgentOrchestrator,
    skills: list[dict[str, Any]],
) -> dict[str, Any]:
    started = perf_counter()
    session = AgentSession(
        orchestrator,
        history=[],
        summary="",
        user_profile=case.get("user_profile") or {},
    )
    with redirect_stdout(io.StringIO()):
        result = await session.chat(case["message"], skills)

    elapsed_ms = round((perf_counter() - started) * 1000, 2)
    actual = result or {}
    tools_used = list(actual.get("tools_used") or [])
    tool_trace = list(actual.get("tool_trace") or [])
    schema_errors = [entry for entry in tool_trace if entry.get("failure_stage") == "input"]
    exec_errors = [entry for entry in tool_trace if entry.get("failure_stage") in ("execution", "cooldown")]

    failures: list[str] = []
    if actual.get("status") != "success":
        failures.append(f"执行未成功：status={actual.get('status')}")

    if schema_errors:
        failures.append(
            "工具参数或白名单校验失败："
            + "；".join(f"{e.get('tool_name')}({(e.get('result_summary') or {}).get('error', '')})" for e in schema_errors)
        )

    if case.get("expect_no_tools"):
        if tool_trace:
            called_names = [e.get("tool_name") for e in tool_trace]
            failures.append(f"无需调工具的场景却乱调了工具：{called_names}")
    else:
        for req in case.get("required_tools") or []:
            if req not in tools_used:
                failures.append(f"漏调必选工具：{req}（实际成功调用：{tools_used}）")
        req_any = case.get("required_any_tools") or []
        if req_any and not any(t in tools_used for t in req_any):
            failures.append(f"未调用任一期望工具：{' / '.join(req_any)}（实际成功调用：{tools_used}）")
        if case.get("arg_checks"):
            failures.extend(_validate_arg_checks(tool_trace, case["arg_checks"]))

    return {
        "id": case["id"],
        "category": case["category"],
        "title": case["title"],
        "message": case["message"],
        "passed": len(failures) == 0,
        "failures": failures,
        "actual": {
            "status": actual.get("status"),
            "intent": actual.get("intent"),
            "primary_agent": actual.get("primary_agent"),
            "supporting_agents": actual.get("supporting_agents", []),
            "tools_used": tools_used,
            "tool_calls_total": len(tool_trace),
            "schema_error_count": len(schema_errors),
            "exec_error_count": len(exec_errors),
            "tool_trace": tool_trace,
        },
        "elapsed_ms": elapsed_ms,
    }


def summarize(records: list[dict[str, Any]], model: str) -> dict[str, Any]:
    total = len(records)
    passed = sum(r["passed"] for r in records)
    latencies = [r["elapsed_ms"] for r in records]

    total_calls = sum(r["actual"]["tool_calls_total"] for r in records)
    schema_errors = sum(r["actual"]["schema_error_count"] for r in records)
    schema_pass_rate = round((total_calls - schema_errors) / total_calls, 4) if total_calls else 1.0

    positive = [r for r in records if r["category"] != "no_tool_needed"]
    positive_passed = sum(r["passed"] for r in positive)
    negative = [r for r in records if r["category"] == "no_tool_needed"]
    over_called = sum(1 for r in negative if r["actual"]["tool_calls_total"] > 0)

    by_category: dict[str, dict[str, Any]] = {}
    for cat, label in CATEGORY_LABELS.items():
        subset = [r for r in records if r["category"] == cat]
        if not subset:
            continue
        ok = sum(r["passed"] for r in subset)
        by_category[cat] = {
            "label": label,
            "passed": ok,
            "total": len(subset),
            "pass_rate": round(ok / len(subset), 4),
        }

    return {
        "model": model,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total": total,
        "passed": passed,
        "overall_pass_rate": round(passed / total, 4) if total else 0.0,
        "positive_tool_recall_rate": round(positive_passed / len(positive), 4) if positive else 0.0,
        "no_tool_overcall_count": over_called,
        "no_tool_overcall_rate": round(over_called / len(negative), 4) if negative else 0.0,
        "total_tool_calls": total_calls,
        "schema_error_count": schema_errors,
        "schema_pass_rate": schema_pass_rate,
        "by_category": by_category,
        "latency_ms": {
            "avg": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            "p50": _percentile(latencies, 50),
            "p95": _percentile(latencies, 95),
        },
    }


def render_markdown(dataset_name: str, summary: dict[str, Any], records: list[dict[str, Any]]) -> str:
    lines = [
        "# CampusCare 测试 5：全角色工具调用模块在线评测报告",
        "",
        f"- **数据集**：`{dataset_name}`（共 `{summary['total']}` 题）",
        f"- **模型**：`{summary['model']}`",
        f"- **生成时间（UTC）**：`{summary['generated_at']}`",
        f"- **总通过率**：**{summary['passed']}/{summary['total']}（{summary['overall_pass_rate']:.2%}）**",
        f"- **正例工具必调与参数通过率**：`{summary['positive_tool_recall_rate']:.2%}`",
        f"- **负例乱调工具率（Over-Calling Rate）**：`{summary['no_tool_overcall_rate']:.2%}`（{summary['no_tool_overcall_count']} 题）",
        f"- **工具调用总次数 / Schema 一次通过率**：`{summary['total_tool_calls']}` 次 / `{summary['schema_pass_rate']:.2%}`（参数报错 `{summary['schema_error_count']}` 次）",
        f"- **延迟（ms）**：avg `{summary['latency_ms']['avg']}` / P50 `{summary['latency_ms']['p50']}` / P95 `{summary['latency_ms']['p95']}`",
        "",
        "## 分角色工具类别表现",
        "",
        "| 工具类别 | 通过/总数 | 通过率 |",
        "| :--- | :---: | :---: |",
    ]
    for cat, stat in summary["by_category"].items():
        lines.append(f"| {stat['label']} (`{cat}`) | {stat['passed']}/{stat['total']} | {stat['pass_rate']:.2%} |")

    failed = [r for r in records if not r["passed"]]
    lines.extend(["", f"## 未通过用例诊断（共 {len(failed)} 条）", ""])
    if not failed:
        lines.append("全部 22 道工具调用正反例均通过，Schema 零报错。")
    else:
        for r in failed:
            lines.append(
                f"- **`{r['id']}`**（`{r['category']}`）{r['title']}：{r['message']}\n"
                f"  - 路由：`primary={r['actual']['primary_agent']}`, `supporting={r['actual']['supporting_agents']}`, `intent={r['actual']['intent']}`\n"
                f"  - 实际调用工具：`{r['actual']['tools_used']}`\n"
                f"  - 原因：{'；'.join(r['failures'])}"
            )
    return "\n".join(lines) + "\n"


def print_console(summary: dict[str, Any], records: list[dict[str, Any]]) -> None:
    print("\n=== CampusCare 测试 5：全角色工具调用模块在线评测结果 ===")
    print(
        f"总通过: {summary['passed']}/{summary['total']} ({summary['overall_pass_rate']:.2%}) | "
        f"正例通过: {summary['positive_tool_recall_rate']:.2%} | 负例乱调: {summary['no_tool_overcall_rate']:.2%} | "
        f"Schema通过率: {summary['schema_pass_rate']:.2%} ({summary['total_tool_calls']}次调用)"
    )
    print("-" * 74)
    print(f"{'工具类别':<28} | {'通过/总数':>10} | {'通过率':>10}")
    print("-" * 74)
    for stat in summary["by_category"].values():
        print(f"{stat['label']:<25} | {stat['passed']:>4}/{stat['total']:<5} | {stat['pass_rate']:>10.2%}")
    print("-" * 74)

    failed = [r for r in records if not r["passed"]]
    if failed:
        print(f"\n未通过用例 ({len(failed)} 条):")
        for r in failed:
            print(
                f"  - [{r['id']}] primary={r['actual']['primary_agent']} tools={r['actual']['tools_used']} -> "
                f"{'；'.join(r['failures'])}"
            )


async def run_eval(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    categories: list[str] | None = None,
    output_dir: Path = DEFAULT_RESULTS_DIR,
    output_prefix: str = "tool_calling",
) -> dict[str, Any]:
    dataset = load_dataset(dataset_path)
    cases = list(dataset["cases"])
    if categories:
        allowed = set(categories)
        cases = [c for c in cases if c["category"] in allowed]

    config = load_model_config()
    model = config["model"]
    skills = load_skills(PROJECT_DIR / "skills")
    documents = load_knowledge_documents(PROJECT_DIR / "knowledge")
    chunks = split_knowledge_documents(documents)
    knowledge_client = create_ephemeral_knowledge_client()
    collection = await asyncio.to_thread(import_knowledge_chunks, knowledge_client, chunks)
    knowledge_retriever = partial(query_knowledge_collection, collection) if chunks else None

    records: list[dict[str, Any]] = []
    async with create_model_client(config) as client:
        orchestrator = AgentOrchestrator(
            client,
            model,
            knowledge_retriever=knowledge_retriever,
        )
        total = len(cases)
        for idx, case in enumerate(cases, start=1):
            print(f"[{idx}/{total}] 评测 {case['id']} ({case['category']}) ...", flush=True)
            records.append(await evaluate_one(case, orchestrator, skills))

    summary = summarize(records, model)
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
    parser = argparse.ArgumentParser(description="CampusCare 测试 5：全角色工具调用模块专项在线评测")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="工具调用数据集路径")
    parser.add_argument("--category", action="append", help="按角色工具类别过滤")
    parser.add_argument("--output-prefix", default="tool_calling", help="报告文件名前缀")
    args = parser.parse_args()
    asyncio.run(
        run_eval(dataset_path=args.dataset, categories=args.category, output_prefix=args.output_prefix)
    )


if __name__ == "__main__":
    main()
