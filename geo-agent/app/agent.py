"""Agent 核心：在线走 LLM function calling，离线走规则路由。

两种模式的输出结构完全一致（answer + trace），
所以前端、评测脚本都不需要区分模式。
"""
from __future__ import annotations

import json
import time
from typing import Any

from .config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, LLM_TIMEOUT, MAX_AGENT_STEPS, MODE
from . import data
from .tools import TOOL_SCHEMAS, execute, resolve_site

SYSTEM_PROMPT = """你是「智慧地质监测预警分析系统」的智能助手，服务对象是县级地灾防治值班人员。

工作要求：
1. 涉及站点风险、预警清单、传感器趋势、巡检派单时，必须先调用工具获取真实数据，严禁编造数字。
2. 涉及处置流程、规范要求、分级标准时，先用 search_docs 检索制度文档，回答时注明出自哪份文档。
3. 回答用中文，先给结论，再给依据，最后给建议；控制在 200 字以内，能用列表就用列表。
4. 工具返回 error 时，如实说明并提示可用站点，不要强行作答。
5. 创建巡检任务属于写操作，只有在用户明确要求派单时才调用。"""


class Agent:
    def __init__(self) -> None:
        self._client = None
        self._history: dict[str, list[dict[str, Any]]] = {}

    # ---------------- 对外入口 ----------------
    def run(self, message: str, session_id: str = "default") -> dict[str, Any]:
        started = time.perf_counter()
        if MODE == "online":
            try:
                answer, trace = self._run_online(message, session_id)
            except Exception as exc:  # 网络/额度/模型异常时自动降级
                answer, trace = self._run_offline(message)
                trace.insert(0, {"type": "fallback", "reason": f"在线模式失败：{exc}"})
        else:
            answer, trace = self._run_offline(message)

        total_ms = round((time.perf_counter() - started) * 1000, 1)
        return {
            "answer": answer,
            "trace": trace,
            "mode": MODE,
            "elapsed_ms": total_ms,
            "tools_used": [t["tool"] for t in trace if t.get("type") == "tool_call"],
        }

    # ---------------- 在线：function calling ----------------
    def _client_or_raise(self):
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=LLM_API_KEY,
                base_url=LLM_BASE_URL,
                timeout=LLM_TIMEOUT,
            )
        return self._client

    def _run_online(self, message: str, session_id: str) -> tuple[str, list[dict[str, Any]]]:
        client = self._client_or_raise()
        history = self._history.setdefault(session_id, [])
        messages: list[dict[str, Any]] = (
            [{"role": "system", "content": SYSTEM_PROMPT}] + history + [{"role": "user", "content": message}]
        )
        trace: list[dict[str, Any]] = []

        for _ in range(MAX_AGENT_STEPS):
            resp = client.chat.completions.create(
                model=LLM_MODEL,
                messages=messages,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
                temperature=0.2,
            )
            msg = resp.choices[0].message

            if not msg.tool_calls:
                answer = (msg.content or "").strip()
                trace.append({"type": "answer", "content": answer})
                history.extend([{"role": "user", "content": message}, {"role": "assistant", "content": answer}])
                self._history[session_id] = history[-6:]
                return answer, trace

            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in msg.tool_calls
                ],
            })

            for tc in msg.tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                trace.append({"type": "tool_call", "tool": name, "args": args})
                result = execute(name, args)
                trace.append({
                    "type": "tool_result",
                    "tool": name,
                    "elapsed_ms": result.get("_elapsed_ms"),
                    "preview": _preview(result),
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result, ensure_ascii=False),
                })

        return "抱歉，多步推理未能在限定轮次内收敛，请把问题拆得更具体一些。", trace

    # ---------------- 离线：规则路由 + 模板作答 ----------------
    def _run_offline(self, message: str) -> tuple[str, list[dict[str, Any]]]:
        trace: list[dict[str, Any]] = []
        name, args = route(message)
        trace.append({"type": "tool_call", "tool": name, "args": args})
        result = execute(name, args)
        trace.append({
            "type": "tool_result",
            "tool": name,
            "elapsed_ms": result.get("_elapsed_ms"),
            "preview": _preview(result),
        })
        answer = compose(name, result, message)
        trace.append({"type": "answer", "content": answer})
        return answer, trace


# ---------------- 意图路由 ----------------
LEVEL_WORDS = ["红色", "橙色", "黄色", "蓝色", "绿色"]

# 问「怎么做」而不是「现在怎样」，应走知识库检索
DOC_INTENT = (
    "处置", "怎么办", "怎么处理", "如何", "流程", "步骤", "规范",
    "要求", "标准", "多久", "频次", "注意什么", "注意事项", "依据",
)

SENSOR_WORDS = {
    "displacement": ["位移", "沉降"],
    "rainfall": ["雨量", "降雨", "下雨"],
    "crack": ["裂缝"],
    "tilt": ["倾角", "倾斜"],
    "soil": ["含水", "土壤"],
}


def route(message: str) -> tuple[str, dict[str, Any]]:
    text = message.strip()
    site = resolve_site(text)
    site_name = site["name"] if site else ""

    # 写操作优先识别
    if "巡检" in text and any(w in text for w in ("创建", "派单", "派发", "派一个", "派个", "下发", "安排", "生成任务")):
        priority = "紧急" if "紧急" in text else ("高" if "高" in text else "普通")
        return "create_inspection_task", {
            "site_name": site_name or "城西滑坡监测站",
            "priority": priority,
            "note": text[:40],
        }

    # 趋势类问题优先于制度类：问到具体传感器时，用户要的是走势而不是条文
    if any(w in text for w in ("趋势", "走势", "变化", "最近", "持续", "恶化")):
        for stype, words in SENSOR_WORDS.items():
            if any(w in text for w in words):
                return "get_sensor_trend", {"site_name": site_name or "城西滑坡监测站", "sensor_type": stype}

    # 制度流程类问题走知识库：这类问题问的是「怎么做」，不是「现在什么情况」
    if any(w in text for w in DOC_INTENT):
        return "search_docs", {"query": text}

    if any(w in text for w in ("预警", "告警", "报警")):
        if site and any(w in text for w in ("为什么", "原因", "评分", "怎么算")):
            return "get_site_risk", {"site_name": site["name"]}
        level = next((lv for lv in LEVEL_WORDS if lv in text), "")
        return "list_warnings", ({"level": level} if level else {})

    if site and any(w in text for w in ("风险", "等级", "评分", "分数", "危险", "怎么样", "情况")):
        return "get_site_risk", {"site_name": site["name"]}

    if any(w in text for w in ("有哪些站", "所有站", "站点列表", "监测点", "哪些监测站", "全部站点", "哪个站")):
        return "list_sites", {}

    if site and len(text) <= 12:
        return "get_site_risk", {"site_name": site["name"]}

    return "search_docs", {"query": text}


def _preview(result: dict[str, Any]) -> str:
    if "error" in result:
        return f"错误：{result['error']}"
    if "sites" in result:
        return f"返回 {result['count']} 个站点"
    if "warnings" in result:
        return f"返回 {result['count']} 条预警"
    if "factors" in result:
        return f"{result['site_name']} 风险 {result['score']} 分（{result['level']}）"
    if "points" in result:
        return f"{result['site']} / {result['sensor_type']} 趋势 {result['change_percent']}%"
    if "hits" in result:
        return f"命中 {len(result['hits'])} 个文档片段"
    if "task" in result:
        return f"已创建任务 #{result['task']['id']}"
    return "ok"


# ---------------- 离线作答模板 ----------------
def compose(name: str, result: dict[str, Any], message: str) -> str:
    if "error" in result:
        extra = ""
        if result.get("available"):
            extra = "\n可用站点：" + "、".join(result["available"])
        return f"{result['error']}。{extra}".strip()

    if name == "list_sites":
        lines = [
            f"- {s['name']}（{s['region']}）：{s['score']} 分 / {s['level']}{s['label']}"
            for s in result["sites"]
        ]
        top = result["sites"][0]
        return (
            f"当前共 {result['count']} 个监测站点，风险最高的是 **{top['name']}**（{top['score']} 分，{top['level']}）。\n"
            + "\n".join(lines)
        )

    if name == "get_site_risk":
        factors = sorted(result["factors"], key=lambda f: f["weighted"], reverse=True)[:3]
        detail = "；".join(
            f"{f['label']} {f['value']}{f['unit']}（阈值 {f['threshold']}，占比 {f['percent']}%）" for f in factors
        )
        return (
            f"**{result['site_name']}** 当前风险 **{result['score']} 分**，等级为 **{result['level']}（{result['label']}）**。\n"
            f"主要贡献项：{detail}。\n"
            f"处置建议：{result['advice']}\n"
            f"站点责任人：{result['manager']}。"
        )

    if name == "list_warnings":
        if not result["warnings"]:
            return "当前没有处于处理中的预警。"
        lines = [
            f"- {w['site_name']}：{w['level']}（{w['score']} 分），责任人 {w['owner']}，状态 {w['status']}"
            for w in result["warnings"]
        ]
        return f"当前处理中的预警共 {result['count']} 条：\n" + "\n".join(lines)

    if name == "get_sensor_trend":
        pts = result["points"]
        label = data.SENSOR_META.get(result["sensor_type"], {}).get("label", result["sensor_type"])
        return (
            f"**{result['site']}** 的{label}最近 {len(pts)} 个时间桶："
            f"由 {pts[0]['avg']}{result['unit']} 变化到 {pts[-1]['avg']}{result['unit']}，"
            f"整体 **{result['change_percent']}%**，判定为「{result['verdict']}」（阈值 {result['threshold']}{result['unit']}）。"
        )

    if name == "search_docs":
        if result.get("empty"):
            return "知识库里没有检索到相关内容，建议换个说法或补充关键词。"
        hits = result["hits"]
        top_score = hits[0]["score"] or 1.0
        # 分数接近的片段一并给出：一条规范的相关条款常被切在相邻块里
        picked = [h for h in hits[:3] if h["score"] >= 0.55 * top_score]
        lines = [
            f"**{h['title']}**：{h['text'][:150].replace(chr(10), ' ').strip()}……"
            for h in picked
        ]
        source = "、".join(dict.fromkeys(h["source"] for h in picked))
        return "\n\n".join(lines) + f"\n\n（来源：{source}；如需完整条款可继续追问）"

    if name == "create_inspection_task":
        t = result["task"]
        return (
            f"已创建巡检任务 **#{t['id']}**：{t['site']}，优先级「{t['priority']}」，"
            f"指派给 {t['assignee']}，当前状态 {t['status']}。任务说明：{t['note']}。"
        )

    return "已完成查询。"


agent = Agent()
