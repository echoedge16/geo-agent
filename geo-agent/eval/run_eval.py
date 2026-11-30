"""离线评测：工具选择准确率 + 答案关键词命中率 + 响应延迟。

两组用例：
- qa_set.json  基础用例（高频、单意图）
- qa_hard.json 边界用例（聚合、对比、闲聊、未实现能力）

用法：
    cd geo-agent
    python eval/run_eval.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from app.agent import agent  # noqa: E402


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round(p * (len(ordered) - 1))))
    return round(ordered[idx], 1)


def evaluate(filename: str) -> dict:
    items = json.loads((BASE / "eval" / filename).read_text(encoding="utf-8"))
    rows = []
    for item in items:
        result = agent.run(item["question"], session_id=f"{filename}-{item['id']}")
        tools = result["tools_used"]
        predicted = tools[0] if tools else ""
        missed = [k for k in item["keywords"] if k not in result["answer"]]
        rows.append({
            "id": item["id"],
            "question": item["question"],
            "expected": item["expected_tool"],
            "predicted": predicted,
            "tool_ok": predicted == item["expected_tool"],
            "keywords_ok": not missed,
            "missed": missed,
            "elapsed_ms": result["elapsed_ms"],
            "answer": result["answer"],
        })

    total = len(rows)
    latencies = [r["elapsed_ms"] for r in rows]
    summary = {
        "set": filename,
        "total": total,
        "tool_accuracy": round(sum(r["tool_ok"] for r in rows) / total, 4),
        "keyword_hit_rate": round(sum(r["keywords_ok"] for r in rows) / total, 4),
        "joint_accuracy": round(sum(r["tool_ok"] and r["keywords_ok"] for r in rows) / total, 4),
        "avg_latency_ms": round(sum(latencies) / total, 1),
        "p95_latency_ms": percentile(latencies, 0.95),
    }

    print(f"\n=== {filename} ===")
    print(f"{'#':>4}  {'预测工具':<22}{'预期工具':<22}{'工具':<5}{'关键词':<7}{'耗时':>7}")
    print("-" * 76)
    for r in rows:
        print(
            f"{r['id']:>4}  {r['predicted']:<22}{r['expected']:<22}"
            f"{'✓' if r['tool_ok'] else '✗':<5}"
            f"{'✓' if r['keywords_ok'] else '✗':<7}"
            f"{r['elapsed_ms']:>6.1f}ms"
        )
    print("-" * 76)
    print(f"工具选择准确率 : {summary['tool_accuracy']:.1%}")
    print(f"答案关键词命中 : {summary['keyword_hit_rate']:.1%}")
    print(f"端到端联合准确 : {summary['joint_accuracy']:.1%}")
    print(f"平均 / P95 耗时: {summary['avg_latency_ms']} ms / {summary['p95_latency_ms']} ms")

    return {"summary": summary, "details": rows}


def main() -> None:
    sets = [evaluate("qa_set.json"), evaluate("qa_hard.json")]
    report = {
        "mode": agent.run("健康检查", session_id="probe")["mode"],
        "sets": sets,
    }
    out = BASE / "eval" / "report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n明细已写入 {out}")


if __name__ == "__main__":
    main()
