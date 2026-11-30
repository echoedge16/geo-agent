"""Agent 可调用的工具集合。

每个工具 = 一份 JSON Schema（给 LLM 看）+ 一个执行函数（真跑）。
工具层与 Agent 层解耦，方便单独测试。
"""
from __future__ import annotations

import time
from typing import Any, Callable

from . import data, retriever

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_sites",
            "description": "列出全部监测站点及其当前风险分数、等级、责任人。用户问『有哪些站点/哪个站最危险』时使用。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_site_risk",
            "description": "查询指定站点的风险评分明细：总分、预警等级、各传感器占比与加权分。用户问某站点风险高低、为什么报警时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "site_name": {"type": "string", "description": "站点名称，可用简称，例如『城西』『北岭尾矿库』"},
                },
                "required": ["site_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_warnings",
            "description": "查询当前处于处理中的预警事件，可按等级过滤。用户问有哪些预警、红色/橙色预警是什么时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "level": {"type": "string", "description": "预警等级：红色/橙色/黄色/蓝色，不填则返回全部"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_sensor_trend",
            "description": "查询某站点某类传感器最近 12 个时间桶的均值与峰值，用于判断是否持续恶化。",
            "parameters": {
                "type": "object",
                "properties": {
                    "site_name": {"type": "string", "description": "站点名称或简称"},
                    "sensor_type": {
                        "type": "string",
                        "enum": ["displacement", "rainfall", "crack", "tilt", "soil"],
                        "description": "传感器类型：displacement 位移 / rainfall 雨量 / crack 裂缝 / tilt 倾角 / soil 土壤含水率",
                    },
                },
                "required": ["site_name", "sensor_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "检索应急预案、预警分级标准、巡查规范等制度文档。凡涉及『怎么处置/流程/规范/要求』的问题先用它。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词，尽量保留原文中的业务名词"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_inspection_task",
            "description": "为指定站点创建巡检任务（写操作）。仅在用户明确要求派单、安排巡检时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "site_name": {"type": "string", "description": "站点名称或简称"},
                    "priority": {"type": "string", "enum": ["紧急", "高", "普通"], "description": "任务优先级"},
                    "note": {"type": "string", "description": "任务说明，例如『复核位移数据并检查裂缝』"},
                },
                "required": ["site_name", "priority"],
            },
        },
    },
]


def resolve_site(site_name: str) -> dict[str, Any] | None:
    if not site_name:
        return None
    text = site_name.strip()
    for site in data.SITES:
        if text == site["name"]:
            return site
    for site in data.SITES:
        if text in site["name"] or site["name"] in text:
            return site
    # 简称匹配：取站点名前两个字，如「城西」「北岭」
    for site in data.SITES:
        if site["name"][:2] in text:
            return site
    return None


def list_sites() -> dict[str, Any]:
    rows = data.risk_matrix()
    return {
        "count": len(rows),
        "sites": [
            {
                "name": r["site_name"],
                "region": r["region"],
                "score": r["score"],
                "level": r["level"],
                "label": r["label"],
            }
            for r in rows
        ],
    }


def get_site_risk(site_name: str) -> dict[str, Any]:
    site = resolve_site(site_name)
    if not site:
        return {"error": f"未找到站点『{site_name}』", "available": [s["name"] for s in data.SITES]}
    risk = data.compute_site_risk(site["id"])
    risk["advice"] = data.advice_for(risk["level"])
    risk["manager"] = site["manager"]
    return risk


def list_warnings(level: str = "") -> dict[str, Any]:
    rows = data.WARNINGS
    if level:
        rows = [w for w in rows if w["level"] == level]
    return {
        "count": len(rows),
        "warnings": [
            {k: w[k] for k in ("site_name", "level", "label", "score", "status", "owner", "advice")}
            for w in rows
        ],
    }


def get_sensor_trend(site_name: str, sensor_type: str) -> dict[str, Any]:
    site = resolve_site(site_name)
    if not site:
        return {"error": f"未找到站点『{site_name}』"}
    points = data.trend(site["id"], sensor_type)
    if not points:
        return {"error": f"站点『{site['name']}』没有 {sensor_type} 类型的传感器"}
    first, last = points[0]["avg"], points[-1]["avg"]
    change = round((last - first) / first * 100, 1) if first else 0.0
    return {
        "site": site["name"],
        "sensor_type": sensor_type,
        "unit": data.SENSOR_META[sensor_type]["unit"],
        "threshold": data.SENSOR_META[sensor_type]["threshold"],
        "points": points,
        "change_percent": change,
        "verdict": "持续恶化" if change > 10 else ("明显回落" if change < -10 else "基本平稳"),
    }


def search_docs(query: str) -> dict[str, Any]:
    hits = retriever.search(query, top_k=3)
    return {
        "query": query,
        "hits": [
            {"title": h["title"], "source": h["doc"], "score": h["score"], "text": h["text"]}
            for h in hits
        ],
        "empty": not hits,
    }


def create_inspection_task(site_name: str, priority: str, note: str = "") -> dict[str, Any]:
    site = resolve_site(site_name)
    if not site:
        return {"error": f"未找到站点『{site_name}』"}
    task = {
        "id": len(data.TASKS) + 1,
        "site": site["name"],
        "priority": priority,
        "note": note or "现场核查",
        "assignee": site["manager"],
        "status": "待执行",
        "created_at": time.strftime("%Y-%m-%d %H:%M"),
    }
    data.TASKS.insert(0, task)
    return {"created": True, "task": task}


EXECUTORS: dict[str, Callable[..., dict[str, Any]]] = {
    "list_sites": list_sites,
    "get_site_risk": get_site_risk,
    "list_warnings": list_warnings,
    "get_sensor_trend": get_sensor_trend,
    "search_docs": search_docs,
    "create_inspection_task": create_inspection_task,
}


def execute(name: str, args: dict[str, Any]) -> dict[str, Any]:
    fn = EXECUTORS.get(name)
    if not fn:
        return {"error": f"未知工具 {name}"}
    started = time.perf_counter()
    try:
        result = fn(**args)
    except TypeError as exc:
        result = {"error": f"参数不匹配：{exc}"}
    result["_elapsed_ms"] = round((time.perf_counter() - started) * 1000, 1)
    return result
