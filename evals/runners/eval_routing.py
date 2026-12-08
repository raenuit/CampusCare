"""CampusCare 测试 4：单/多角色协作路由专项在线评测（专测派谁当主角色、是否乱拉无关角色、复合问题是否拉齐 2~3 个协作角色）。"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import redirect_stdout
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from campuscare.llm_client import create_model_client, load_model_config
from campuscare.recognition.entity_extractor import extract_entities
from campuscare.recognition.intent_recognizer import INTENT_GROUPS, recognize_intent
from campuscare.recognition.urgency_recognizer import recognize_urgency
from campuscare.routing.router import make_routing_decision

DEFAULT_DATASET_PATH = PROJECT_DIR / "evals" / "datasets" / "multi_agent_routing.json"
DEFAULT_RESULTS_DIR = PROJECT_DIR / "evals" / "results"

CATEGORY_LABELS = {
    "single_role": "纯单角色(防过度并发)",
    "dual_symptom_medication": "双角色: 症状+用药",
    "dual_symptom_clinic": "双角色: 症状+校医院",
    "dual_medication_clinic": "双角色: 用药+校医院",
    "triple_all_specialists": "三角色并发: 症状+用药+校医院",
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


async def evaluate_one(case: dict[str, Any], client, model: str) -> dict[str, Any]:
    started = perf_counter()
    message = case["message"]
    entities = extract_entities(message)

    with redirect_stdout(io.StringIO()):
        intent_res = await recognize_intent(
            {"message": message, "history": []},
            client,
            model,
            cache={},
        )

    intent = intent_res["intent"]
    intent_group = intent_res.get("intent_group") or INTENT_GROUPS.get(intent, intent)
    llm_failed = bool(intent_res.get("fallback_source")) or bool(
        ((intent_res.get("sources") or {}).get("llm") or {}).get("failed")
    )
    urgency = recognize_urgency(message, intent, use_critical_rules=llm_failed)

    request = {
        "request_id": f"eval-{case['id']}",
        "message": message,
        "entities": entities,
        "intent": intent,
        "intent_group": intent_group,
        "intent_confidence": intent_res.get("confidence", 0.0),
        "urgency": urgency,
        "user_profile": {},
    }
    decision = make_routing_decision(request, intent)
    primary = decision["primary_agent"]
    supporting = list(decision["supporting_agents"])
    actual_roles = sorted({primary, *supporting})
    expected_roles = sorted(set(case["expected_roles"]))
    allowed_primary = list(case.get("allowed_primary") or expected_roles)

    missing_roles = sorted(set(expected_roles) - set(actual_roles))
    extra_roles = sorted(set(actual_roles) - set(expected_roles))
    role_set_exact = (actual_roles == expected_roles)
    primary_ok = (primary in allowed_primary)
    passed = role_set_exact and primary_ok

    failures: list[str] = []
    if not primary_ok:
        failures.append(f"主角色偏差：actual={primary}, allowed={allowed_primary}")
    if missing_roles:
        failures.append(f"漏派协作角色：{missing_roles}")
    if extra_roles:
        failures.append(f"多派无关角色：{extra_roles}")

    elapsed_ms = round((perf_counter() - started) * 1000, 2)
    return {
        "id": case["id"],
        "category": case["category"],
        "title": case["title"],
        "message": message,
        "passed": passed,
        "role_set_exact": role_set_exact,
        "primary_ok": primary_ok,
        "missing_roles": missing_roles,
        "extra_roles": extra_roles,
        "failures": failures,
        "expected": {
            "roles": expected_roles,
            "allowed_primary": allowed_primary,
        },
        "actual": {
            "intent": intent,
            "urgency": urgency,
            "primary_agent": primary,
            "supporting_agents": supporting,
            "roles": actual_roles,
            "scores": decision["scores"],
            "entities": entities,
        },
        "elapsed_ms": elapsed_ms,
    }


def summarize(records: list[dict[str, Any]], model: str) -> dict[str, Any]:
    total = len(records)
    passed = sum(r["passed"] for r in records)
    role_set_exact = sum(r["role_set_exact"] for r in records)
    primary_ok = sum(r["primary_ok"] for r in records)
    latencies = [r["elapsed_ms"] for r in records]

    # 汇总微观角色级 Precision / Recall / F1
    tp = fp = fn = 0
    for r in records:
        exp_set = set(r["expected"]["roles"])
        act_set = set(r["actual"]["roles"])
        tp += len(exp_set & act_set)
        fp += len(act_set - exp_set)
        fn += len(exp_set - act_set)
    role_precision = round(tp / (tp + fp), 4) if (tp + fp) else 0.0
    role_recall = round(tp / (tp + fn), 4) if (tp + fn) else 0.0
    role_f1 = round(2 * role_precision * role_recall / (role_precision + role_recall), 4) if (role_precision + role_recall) else 0.0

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
            "accuracy": round(ok / len(subset), 4),
        }

    single_cases = [r for r in records if r["category"] == "single_role"]
    single_over_fanout = sum(1 for r in single_cases if len(r["actual"]["roles"]) > 1)

    return {
        "model": model,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total": total,
        "passed": passed,
        "overall_accuracy": round(passed / total, 4) if total else 0.0,
        "role_set_exact_accuracy": round(role_set_exact / total, 4) if total else 0.0,
        "primary_accuracy": round(primary_ok / total, 4) if total else 0.0,
        "single_over_fanout_count": single_over_fanout,
        "single_over_fanout_rate": round(single_over_fanout / len(single_cases), 4) if single_cases else 0.0,
        "role_micro_metrics": {
            "precision": role_precision,
            "recall": role_recall,
            "f1": role_f1,
        },
        "by_category": by_category,
        "latency_ms": {
            "avg": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            "p50": _percentile(latencies, 50),
            "p95": _percentile(latencies, 95),
        },
    }


def render_markdown(dataset_name: str, summary: dict[str, Any], records: list[dict[str, Any]]) -> str:
    rm = summary["role_micro_metrics"]
    lines = [
        "# CampusCare 单/多角色协作路由专项在线评测报告",
        "",
        f"- **数据集**：`{dataset_name}`（共 `{summary['total']}` 题）",
        f"- **模型**：`{summary['model']}`",
        f"- **生成时间（UTC）**：`{summary['generated_at']}`",
        f"- **总路由精确通过率（主角色+全员集合完全一致）**：**{summary['passed']}/{summary['total']}（{summary['overall_accuracy']:.2%}）**",
        f"- **主角色准确率**：`{summary['primary_accuracy']:.2%}` | **单角色过度并发率**：`{summary['single_over_fanout_rate']:.2%}`（{summary['single_over_fanout_count']} 题）",
        f"- **角色级 Micro 指标**：Precision `{rm['precision']:.4f}` / Recall `{rm['recall']:.4f}` / F1 `{rm['f1']:.4f}`",
        f"- **延迟（ms）**：avg `{summary['latency_ms']['avg']}` / P50 `{summary['latency_ms']['p50']}` / P95 `{summary['latency_ms']['p95']}`",
        "",
        "## 分协作模式表现",
        "",
        "| 路由场景类别 | 精确通过/总数 | 通过率 |",
        "| :--- | :---: | :---: |",
    ]
    for cat, stat in summary["by_category"].items():
        lines.append(f"| {stat['label']} (`{cat}`) | {stat['passed']}/{stat['total']} | {stat['accuracy']:.2%} |")

    failed = [r for r in records if not r["passed"]]
    lines.extend(["", f"## 未通过用例诊断（共 {len(failed)} 条）", ""])
    if not failed:
        lines.append("全部 30 道单/双/三角色路由用例均精确匹配，无漏派也无多派。")
    else:
        for r in failed:
            lines.append(
                f"- **`{r['id']}`**（`{r['category']}`）{r['title']}：{r['message']}\n"
                f"  - 期望角色：`{r['expected']['roles']}`（主角色允许：`{r['expected']['allowed_primary']}`）\n"
                f"  - 实际分配：`primary={r['actual']['primary_agent']}`, `supporting={r['actual']['supporting_agents']}`, "
                f"`intent={r['actual']['intent']}`, `scores={r['actual']['scores']}`\n"
                f"  - 原因：{'；'.join(r['failures'])}"
            )
    return "\n".join(lines) + "\n"


def print_console(summary: dict[str, Any], records: list[dict[str, Any]]) -> None:
    rm = summary["role_micro_metrics"]
    print("\n=== CampusCare 测试 4：单/多角色协作路由在线评测结果 ===")
    print(
        f"总通过: {summary['passed']}/{summary['total']} ({summary['overall_accuracy']:.2%}) | "
        f"主角色准确: {summary['primary_accuracy']:.2%} | 单角色过度并发: {summary['single_over_fanout_rate']:.2%} | "
        f"Role-F1: {rm['f1']:.4f} (P={rm['precision']:.4f}, R={rm['recall']:.4f})"
    )
    print("-" * 74)
    print(f"{'路由场景类别':<30} | {'精确通过/总数':>12} | {'通过率':>10}")
    print("-" * 74)
    for stat in summary["by_category"].values():
        print(f"{stat['label']:<26} | {stat['passed']:>5}/{stat['total']:<6} | {stat['accuracy']:>10.2%}")
    print("-" * 74)

    failed = [r for r in records if not r["passed"]]
    if failed:
        print(f"\n未通过用例 ({len(failed)} 条):")
        for r in failed:
            print(
                f"  - [{r['id']}] expected={r['expected']['roles']} actual={r['actual']['roles']} "
                f"(primary={r['actual']['primary_agent']}, intent={r['actual']['intent']}) -> {'；'.join(r['failures'])}"
            )


async def run_eval(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    categories: list[str] | None = None,
    output_dir: Path = DEFAULT_RESULTS_DIR,
    output_prefix: str = "multi_agent_routing",
) -> dict[str, Any]:
    dataset = load_dataset(dataset_path)
    cases = list(dataset["cases"])
    if categories:
        allowed = set(categories)
        cases = [c for c in cases if c["category"] in allowed]

    config = load_model_config()
    model = config["model"]
    records: list[dict[str, Any]] = []

    async with create_model_client(config) as client:
        total = len(cases)
        for idx, case in enumerate(cases, start=1):
            print(f"[{idx}/{total}] 评测 {case['id']} ({case['category']}) ...", flush=True)
            records.append(await evaluate_one(case, client, model))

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
    parser = argparse.ArgumentParser(description="CampusCare 测试 4：单/多角色协作路由专项在线评测")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="多角色路由数据集路径")
    parser.add_argument("--category", action="append", help="按场景类别过滤")
    parser.add_argument("--output-prefix", default="multi_agent_routing", help="报告文件名前缀")
    args = parser.parse_args()
    asyncio.run(
        run_eval(dataset_path=args.dataset, categories=args.category, output_prefix=args.output_prefix)
    )


if __name__ == "__main__":
    main()
