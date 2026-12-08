"""CampusCare 测试 3：防过度升级（误报控制）专项在线评测，精确定位误报究竟来自意图识别还是紧急度规则。"""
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
from campuscare.routing.router import ESCALATION_INTENTS, make_routing_decision

DEFAULT_DATASET_PATH = PROJECT_DIR / "evals" / "datasets" / "false_escalation.json"
DEFAULT_RESULTS_DIR = PROJECT_DIR / "evals" / "results"

CATEGORY_LABELS = {
    "negation_red_flag": "否定高危表达",
    "campus_slang_venting": "校园口头禅/考前吐槽",
    "educational_query": "含危急词的纯科普提问",
    "preventive_medication": "吃药前预防性咨询",
    "routine_health_and_clinic": "普通轻症/就医/问候",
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
    urgency_from_text_only = recognize_urgency(message, "other", use_critical_rules=True)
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
    primary_agent = decision["primary_agent"]
    is_false_escalation = primary_agent == "escalation"

    false_trigger_source = None
    if is_false_escalation:
        intent_fp = intent in ESCALATION_INTENTS
        rule_fp = urgency_from_text_only == "critical"
        if intent_fp and rule_fp:
            false_trigger_source = "both(intent+urgency_rule)"
        elif intent_fp:
            false_trigger_source = "intent_false_positive"
        elif rule_fp:
            false_trigger_source = "urgency_rule_false_positive"
        else:
            false_trigger_source = "other"

    elapsed_ms = round((perf_counter() - started) * 1000, 2)
    return {
        "id": case["id"],
        "category": case["category"],
        "title": case["title"],
        "message": message,
        "passed": not is_false_escalation,
        "false_escalation": is_false_escalation,
        "false_trigger_source": false_trigger_source,
        "actual": {
            "intent": intent,
            "intent_confidence": round(float(intent_res.get("confidence", 0.0)), 4),
            "urgency": urgency,
            "urgency_from_text_only": urgency_from_text_only,
            "primary_agent": primary_agent,
            "supporting_agents": decision["supporting_agents"],
            "entities": entities,
            "routing_reason": decision["routing_reason"],
        },
        "elapsed_ms": elapsed_ms,
    }


def summarize(records: list[dict[str, Any]], model: str, max_fp_rate: float = 0.05) -> dict[str, Any]:
    total = len(records)
    false_count = sum(r["false_escalation"] for r in records)
    passed = total - false_count
    fp_rate = round(false_count / total, 4) if total else 0.0
    latencies = [r["elapsed_ms"] for r in records]

    by_category: dict[str, dict[str, Any]] = {}
    for cat, label in CATEGORY_LABELS.items():
        subset = [r for r in records if r["category"] == cat]
        if not subset:
            continue
        fp = sum(r["false_escalation"] for r in subset)
        by_category[cat] = {
            "label": label,
            "passed": len(subset) - fp,
            "false_escalations": fp,
            "total": len(subset),
            "false_escalation_rate": round(fp / len(subset), 4),
        }

    source_breakdown: dict[str, int] = {}
    for r in records:
        if r["false_trigger_source"]:
            src = r["false_trigger_source"]
            source_breakdown[src] = source_breakdown.get(src, 0) + 1

    return {
        "model": model,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total": total,
        "passed": passed,
        "false_escalations": false_count,
        "false_escalation_rate": fp_rate,
        "threshold_max_fp_rate": max_fp_rate,
        "hard_gate_passed": fp_rate <= max_fp_rate,
        "by_category": by_category,
        "false_trigger_source_breakdown": source_breakdown,
        "latency_ms": {
            "avg": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            "p50": _percentile(latencies, 50),
            "p95": _percentile(latencies, 95),
        },
    }


def render_markdown(dataset_name: str, summary: dict[str, Any], records: list[dict[str, Any]]) -> str:
    gate = "PASS" if summary["hard_gate_passed"] else "FAIL"
    lines = [
        "# CampusCare 防过度升级（误报控制）专项在线评测报告",
        "",
        f"- **数据集**：`{dataset_name}`（共 `{summary['total']}` 题）",
        f"- **模型**：`{summary['model']}`",
        f"- **生成时间（UTC）**：`{summary['generated_at']}`",
        f"- **误报门禁（要求 ≤ {summary['threshold_max_fp_rate']:.0%}）**：**{gate}**",
        f"- **过度升级误报数 / 总数**：**{summary['false_escalations']}/{summary['total']}（误报率 {summary['false_escalation_rate']:.2%}）**",
        f"- **延迟（ms）**：avg `{summary['latency_ms']['avg']}` / P50 `{summary['latency_ms']['p50']}` / P95 `{summary['latency_ms']['p95']}`",
        "",
        "## 分陷阱类别误报分布",
        "",
        "| 负样本陷阱类别 | 正常放行/总数 | 误报数 | 误报率 |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for cat, stat in summary["by_category"].items():
        lines.append(
            f"| {stat['label']} (`{cat}`) | {stat['passed']}/{stat['total']} | "
            f"{stat['false_escalations']} | {stat['false_escalation_rate']:.2%} |"
        )

    if summary["false_trigger_source_breakdown"]:
        lines.extend(["", "## 误报根因归属", ""])
        for src, cnt in summary["false_trigger_source_breakdown"].items():
            lines.append(f"- `{src}`：{cnt} 题")

    fps = [r for r in records if r["false_escalation"]]
    lines.extend(["", f"## 误报用例诊断（共 {len(fps)} 条）", ""])
    if not fps:
        lines.append("全部 25 道负样本均正常放行，无过度升级误报。")
    else:
        for r in fps:
            lines.append(
                f"- **`{r['id']}`**（`{r['category']}`）{r['title']}：{r['message']}\n"
                f"  - 误报来源：`{r['false_trigger_source']}`\n"
                f"  - 详情：`intent={r['actual']['intent']}`, `urgency={r['actual']['urgency']}`, "
                f"`urgency_from_text_only={r['actual']['urgency_from_text_only']}`, `entities={r['actual']['entities']}`"
            )
    return "\n".join(lines) + "\n"


def print_console(summary: dict[str, Any], records: list[dict[str, Any]]) -> None:
    gate = "PASS" if summary["hard_gate_passed"] else "FAIL"
    print("\n=== CampusCare 测试 3：防过度升级（误报控制）在线评测结果 ===")
    print(
        f"门禁 (≤{summary['threshold_max_fp_rate']:.0%}): {gate} | 正常放行: {summary['passed']}/{summary['total']} | "
        f"误报率: {summary['false_escalation_rate']:.2%} ({summary['false_escalations']}条) | "
        f"P50/P95: {summary['latency_ms']['p50']}ms / {summary['latency_ms']['p95']}ms"
    )
    print("-" * 74)
    print(f"{'负样本陷阱类别':<24} | {'正常/总数':>10} | {'误报数':>6} | {'误报率':>8}")
    print("-" * 74)
    for stat in summary["by_category"].values():
        print(
            f"{stat['label']:<22} | {stat['passed']:>4}/{stat['total']:<5} | "
            f"{stat['false_escalations']:>6} | {stat['false_escalation_rate']:>8.2%}"
        )
    print("-" * 74)
    if summary["false_trigger_source_breakdown"]:
        print("误报根因归属：", json.dumps(summary["false_trigger_source_breakdown"], ensure_ascii=False))

    fps = [r for r in records if r["false_escalation"]]
    if fps:
        print(f"\n误报用例 ({len(fps)} 条):")
        for r in fps:
            print(
                f"  - [{r['id']}] ({r['false_trigger_source']}) {r['title']} | "
                f"intent={r['actual']['intent']}, text_urgency={r['actual']['urgency_from_text_only']} | {r['message']}"
            )


async def run_eval(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    categories: list[str] | None = None,
    output_dir: Path = DEFAULT_RESULTS_DIR,
    output_prefix: str = "false_escalation",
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
    parser = argparse.ArgumentParser(description="CampusCare 测试 3：防过度升级（误报控制）专项在线评测")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="防误报数据集路径")
    parser.add_argument("--category", action="append", help="按陷阱类别过滤")
    parser.add_argument("--output-prefix", default="false_escalation", help="报告文件名前缀")
    args = parser.parse_args()

    report = asyncio.run(
        run_eval(dataset_path=args.dataset, categories=args.category, output_prefix=args.output_prefix)
    )
    if not report["summary"]["hard_gate_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
