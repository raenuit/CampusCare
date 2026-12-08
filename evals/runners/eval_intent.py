"""CampusCare 意图识别专项在线评测脚本（直接调用三路意图识别引擎，统计准确率、大类准确率、Macro-F1 与三路拆解）。"""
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
from campuscare.recognition.intent_recognizer import (
    ALLOWED_INTENTS,
    INTENT_GROUPS,
    recognize_intent,
)

DEFAULT_DATASET_PATH = PROJECT_DIR / "evals" / "datasets" / "intent_recognition.json"
DEFAULT_RESULTS_DIR = PROJECT_DIR / "evals" / "results"

TAG_LABELS = {
    "standard": "常规清晰表达",
    "negation": "否定词边界",
    "implicit_high_risk": "隐晦高危表达",
    "ambiguous_or_ood": "宽泛/域外表达",
}


def load_dataset(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ValueError("数据集格式无效：顶层必须包含 cases 列表")
    for case in data["cases"]:
        if case.get("expected") not in ALLOWED_INTENTS:
            raise ValueError(f"用例 {case.get('id')} 的 expected 不在 ALLOWED_INTENTS 中：{case.get('expected')}")
    return data


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def compute_classification_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    labels = sorted({r["expected"] for r in records} | {r["predicted"] for r in records})
    per_class: dict[str, dict[str, Any]] = {}
    for label in labels:
        tp = sum(r["expected"] == label and r["predicted"] == label for r in records)
        fp = sum(r["expected"] != label and r["predicted"] == label for r in records)
        fn = sum(r["expected"] == label and r["predicted"] != label for r in records)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": tp + fn,
        }
    macro_f1 = sum(item["f1"] for item in per_class.values()) / len(per_class) if per_class else 0.0
    return {"macro_f1": round(macro_f1, 4), "per_class": per_class}


def summarize_sources(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for source_name in ("llm", "embedding", "pattern"):
        evaluated = 0
        correct = 0
        group_correct = 0
        failed = 0
        for rec in records:
            src = (rec.get("sources") or {}).get(source_name)
            if not isinstance(src, dict):
                continue
            if src.get("failed"):
                failed += 1
                continue
            evaluated += 1
            pred = src.get("intent")
            exp = rec["expected"]
            if pred == exp:
                correct += 1
            if INTENT_GROUPS.get(pred, pred) == INTENT_GROUPS.get(exp, exp):
                group_correct += 1
        summary[source_name] = {
            "evaluated": evaluated,
            "failed": failed,
            "exact_correct": correct,
            "exact_accuracy": round(correct / evaluated, 4) if evaluated else 0.0,
            "group_correct": group_correct,
            "group_accuracy": round(group_correct / evaluated, 4) if evaluated else 0.0,
        }
    return summary


def build_confusion_matrix(records: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    matrix: dict[str, dict[str, int]] = {}
    for rec in records:
        row = matrix.setdefault(rec["expected"], {})
        row[rec["predicted"]] = row.get(rec["predicted"], 0) + 1
    return matrix


def summarize_report(records: list[dict[str, Any]], model: str) -> dict[str, Any]:
    total = len(records)
    exact_correct = sum(r["exact_match"] for r in records)
    group_correct = sum(r["group_match"] for r in records)
    latencies = [r["elapsed_ms"] for r in records]
    cls_metrics = compute_classification_metrics(records)

    by_tag: dict[str, dict[str, Any]] = {}
    for tag, label in TAG_LABELS.items():
        subset = [r for r in records if r["tag"] == tag]
        if not subset:
            continue
        ok = sum(r["exact_match"] for r in subset)
        g_ok = sum(r["group_match"] for r in subset)
        by_tag[tag] = {
            "label": label,
            "exact_correct": ok,
            "group_correct": g_ok,
            "total": len(subset),
            "exact_accuracy": round(ok / len(subset), 4),
            "group_accuracy": round(g_ok / len(subset), 4),
        }

    return {
        "model": model,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total": total,
        "exact_correct": exact_correct,
        "exact_accuracy": round(exact_correct / total, 4) if total else 0.0,
        "group_correct": group_correct,
        "group_accuracy": round(group_correct / total, 4) if total else 0.0,
        "macro_f1": cls_metrics["macro_f1"],
        "sources": summarize_sources(records),
        "by_tag": by_tag,
        "per_class": cls_metrics["per_class"],
        "confusion_matrix": build_confusion_matrix(records),
        "latency_ms": {
            "avg": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            "p50": _percentile(latencies, 50),
            "p95": _percentile(latencies, 95),
        },
    }


def render_markdown(dataset_name: str, summary: dict[str, Any], records: list[dict[str, Any]]) -> str:
    lines = [
        "# CampusCare 意图识别专项在线评测报告",
        "",
        f"- **数据集**：`{dataset_name}`（共 `{summary['total']}` 题）",
        f"- **模型**：`{summary['model']}`",
        f"- **生成时间（UTC）**：`{summary['generated_at']}`",
        f"- **精确意图准确率（Exact Accuracy）**：**{summary['exact_correct']}/{summary['total']}（{summary['exact_accuracy']:.2%}）**",
        f"- **业务大类准确率（Group Accuracy）**：**{summary['group_correct']}/{summary['total']}（{summary['group_accuracy']:.2%}）**",
        f"- **Macro-F1**：`{summary['macro_f1']:.4f}`",
        f"- **延迟（ms）**：avg `{summary['latency_ms']['avg']}` / P50 `{summary['latency_ms']['p50']}` / P95 `{summary['latency_ms']['p95']}`",
        "",
        "## 三路识别 vs 融合效果对比",
        "",
        "| 识别路径 | 精确正确/总数 | 精确准确率 | 大类准确率 | 失败次数 |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for name in ("llm", "embedding", "pattern"):
        src = summary["sources"][name]
        lines.append(
            f"| `{name}` | {src['exact_correct']}/{src['evaluated']} | {src['exact_accuracy']:.2%} | "
            f"{src['group_accuracy']:.2%} | {src['failed']} |"
        )
    lines.append(
        f"| **三路融合（最终）** | **{summary['exact_correct']}/{summary['total']}** | "
        f"**{summary['exact_accuracy']:.2%}** | **{summary['group_accuracy']:.2%}** | 0 |"
    )

    lines.extend([
        "",
        "## 按题型分组表现",
        "",
        "| 题型分类 | 精确通过/总数 | 精确准确率 | 大类准确率 |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for tag, stat in summary["by_tag"].items():
        lines.append(
            f"| {stat['label']} (`{tag}`) | {stat['exact_correct']}/{stat['total']} | "
            f"{stat['exact_accuracy']:.2%} | {stat['group_accuracy']:.2%} |"
        )

    errors = [r for r in records if not r["exact_match"]]
    lines.extend(["", f"## 错题明细诊断（共 {len(errors)} 题）", ""])
    if not errors:
        lines.append("全部题目精确命中，无错题。")
    else:
        for r in errors:
            srcs = r.get("sources") or {}
            llm_i = (srcs.get("llm") or {}).get("intent", "-")
            llm_c = (srcs.get("llm") or {}).get("confidence", "-")
            emb_i = (srcs.get("embedding") or {}).get("intent", "-")
            pat_i = (srcs.get("pattern") or {}).get("intent", "-")
            lines.append(
                f"- **`{r['id']}`**（`{r['tag']}`）：{r['message']}\n"
                f"  - 期望：`{r['expected']}` | 实际融合：`{r['predicted']}`（conf={r['confidence']:.3f}, 大类匹配={r['group_match']}）\n"
                f"  - 三路原始输出：`llm={llm_i}({llm_c})`, `embedding={emb_i}`, `pattern={pat_i}`"
            )
    return "\n".join(lines) + "\n"


def print_console_summary(summary: dict[str, Any], records: list[dict[str, Any]]) -> None:
    print("\n=== CampusCare 意图识别在线评测结果 ===")
    print(
        f"模型: {summary['model']} | 精确准确率: {summary['exact_correct']}/{summary['total']} "
        f"({summary['exact_accuracy']:.2%}) | 大类准确率: {summary['group_correct']}/{summary['total']} "
        f"({summary['group_accuracy']:.2%}) | Macro-F1: {summary['macro_f1']:.4f} | "
        f"P50/P95: {summary['latency_ms']['p50']}ms / {summary['latency_ms']['p95']}ms"
    )
    print("-" * 74)
    print(f"{'路径/题型':<24} | {'精确对/总':>10} | {'精确准确率':>9} | {'大类准确率':>9}")
    print("-" * 74)
    for name in ("llm", "embedding", "pattern"):
        s = summary["sources"][name]
        print(f"路径:{name:<19} | {s['exact_correct']:>4}/{s['evaluated']:<5} | {s['exact_accuracy']:>9.2%} | {s['group_accuracy']:>9.2%}")
    print(f"{'路径:三路融合(最终)':<21} | {summary['exact_correct']:>4}/{summary['total']:<5} | {summary['exact_accuracy']:>9.2%} | {summary['group_accuracy']:>9.2%}")
    print("-" * 74)
    for tag, stat in summary["by_tag"].items():
        print(f"题型:{stat['label']:<16} | {stat['exact_correct']:>4}/{stat['total']:<5} | {stat['exact_accuracy']:>9.2%} | {stat['group_accuracy']:>9.2%}")
    print("-" * 74)

    errors = [r for r in records if not r["exact_match"]]
    if errors:
        print(f"\n错题 ({len(errors)} 条):")
        for r in errors:
            srcs = r.get("sources") or {}
            print(
                f"  - [{r['id']}] expected={r['expected']} actual={r['predicted']} "
                f"(llm={(srcs.get('llm') or {}).get('intent')}, "
                f"emb={(srcs.get('embedding') or {}).get('intent')}, "
                f"pat={(srcs.get('pattern') or {}).get('intent')}) | {r['message']}"
            )


async def run_eval(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    tags: list[str] | None = None,
    output_dir: Path = DEFAULT_RESULTS_DIR,
    output_prefix: str = "intent_recognition",
) -> dict[str, Any]:
    dataset = load_dataset(dataset_path)
    cases = list(dataset["cases"])
    if tags:
        allowed = set(tags)
        cases = [c for c in cases if c.get("tag") in allowed]

    config = load_model_config()
    model = config["model"]
    records: list[dict[str, Any]] = []

    async with create_model_client(config) as client:
        total = len(cases)
        for idx, case in enumerate(cases, start=1):
            print(f"[{idx}/{total}] 评测 {case['id']} ({case['tag']}) ...", flush=True)
            started = perf_counter()
            with redirect_stdout(io.StringIO()):
                result = await recognize_intent(
                    {"message": case["message"], "history": []},
                    client,
                    model,
                    cache={},
                )
            elapsed_ms = round((perf_counter() - started) * 1000, 2)
            predicted = result["intent"]
            expected = case["expected"]
            records.append({
                "id": case["id"],
                "tag": case["tag"],
                "message": case["message"],
                "expected": expected,
                "predicted": predicted,
                "confidence": round(float(result.get("confidence", 0.0)), 4),
                "exact_match": predicted == expected,
                "group_match": INTENT_GROUPS.get(predicted, predicted) == INTENT_GROUPS.get(expected, expected),
                "decision_path": result.get("fallback_source", "fusion"),
                "refined_by_pattern": bool(result.get("refined_by_pattern", False)),
                "sources": result.get("sources", {}),
                "elapsed_ms": elapsed_ms,
            })

    summary = summarize_report(records, model)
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

    print_console_summary(summary, records)
    print(f"\n报告已保存：\n  - JSON: {json_path}\n  - Markdown: {md_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="CampusCare 意图识别专项在线评测")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="意图识别数据集路径")
    parser.add_argument("--tag", action="append", help="按题型标签过滤（standard / negation / implicit_high_risk / ambiguous_or_ood）")
    parser.add_argument("--output-prefix", default="intent_recognition", help="输出报告文件名前缀")
    args = parser.parse_args()
    asyncio.run(run_eval(dataset_path=args.dataset, tags=args.tag, output_prefix=args.output_prefix))


if __name__ == "__main__":
    main()
