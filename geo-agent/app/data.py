"""演示用种子数据 + 风险评分。

真实系统里这部分来自数据库与传感器上报；这里用确定性随机生成，
保证离线也能跑出稳定、可复现的评测结果。
"""
from __future__ import annotations

import math
import random
from datetime import datetime, timedelta
from typing import Any

from .config import RISK_WEIGHTS, WARNING_LEVELS

SENSOR_META = {
    "displacement": {"label": "地表位移", "unit": "mm", "threshold": 20.0},
    "rainfall": {"label": "小时雨量", "unit": "mm/h", "threshold": 50.0},
    "crack": {"label": "裂缝宽度", "unit": "mm", "threshold": 5.0},
    "tilt": {"label": "倾角变化", "unit": "°", "threshold": 3.0},
    "soil": {"label": "土壤含水率", "unit": "%", "threshold": 35.0},
}

# 每个站点：传感器类型 -> 当前值 / 阈值 的比例（用来制造不同风险档位）
SITES: list[dict[str, Any]] = [
    {
        "id": 1, "name": "城西滑坡监测站", "region": "临江县", "grade": "一级",
        "lng": 104.12, "lat": 30.66, "manager": "李国强", "status": "运行中",
        "desc": "坡体为碎石土滑坡，雨季位移明显，为重点防控点。",
        "ratios": {"displacement": 1.12, "rainfall": 0.95, "crack": 0.80, "tilt": 0.70, "soil": 0.60},
    },
    {
        "id": 2, "name": "北岭尾矿库", "region": "安平县", "grade": "一级",
        "lng": 105.31, "lat": 31.02, "manager": "周敏", "status": "运行中",
        "desc": "三等尾矿库，重点关注坝体位移与浸润线。",
        "ratios": {"displacement": 0.70, "rainfall": 0.65, "crack": 0.50, "soil": 0.50},
    },
    {
        "id": 3, "name": "清水河堤防", "region": "青川县", "grade": "二级",
        "lng": 104.88, "lat": 30.21, "manager": "陈立", "status": "运行中",
        "desc": "河道堤防段，汛期加密监测。",
        "ratios": {"displacement": 0.30, "rainfall": 0.35, "soil": 0.28},
    },
    {
        "id": 4, "name": "云台山危岩体", "region": "云台县", "grade": "一级",
        "lng": 106.05, "lat": 31.44, "manager": "赵海", "status": "运行中",
        "desc": "高位危岩体，下方为通村公路，落石风险突出。",
        "ratios": {"displacement": 0.92, "crack": 0.88, "tilt": 0.80, "rainfall": 0.60},
    },
    {
        "id": 5, "name": "老鹰嘴不稳定斜坡", "region": "临江县", "grade": "二级",
        "lng": 104.19, "lat": 30.71, "manager": "王倩", "status": "运行中",
        "desc": "斜坡中部有拉张裂缝，受降雨影响较大。",
        "ratios": {"displacement": 0.62, "rainfall": 0.50, "tilt": 0.45, "crack": 0.40},
    },
    {
        "id": 6, "name": "南湖地面沉降区", "region": "南湖区", "grade": "三级",
        "lng": 103.77, "lat": 29.55, "manager": "孙鹏", "status": "运行中",
        "desc": "城市建成区，以水准测量与 GNSS 监测为主。",
        "ratios": {"displacement": 0.25, "soil": 0.20},
    },
]

ANCHOR = datetime(2026, 11, 29, 18, 0)
HOURS = 72


def _build_sensors() -> list[dict[str, Any]]:
    sensors: list[dict[str, Any]] = []
    sid = 1
    for site in SITES:
        for idx, (stype, ratio) in enumerate(site["ratios"].items(), start=1):
            meta = SENSOR_META[stype]
            sensors.append({
                "id": sid,
                "site_id": site["id"],
                "code": f"D{site['id']:02d}-{stype[:3].upper()}{idx}",
                "type": stype,
                "label": meta["label"],
                "unit": meta["unit"],
                "threshold": meta["threshold"],
                "latest_value": round(meta["threshold"] * ratio, 2),
                "status": "在线",
            })
            sid += 1
    return sensors


def _build_readings(sensors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """生成 72 小时逐时读数：确定性随机游走 + 周期波动。"""
    rng = random.Random(20261129)
    readings: list[dict[str, Any]] = []
    for sensor in sensors:
        threshold = sensor["threshold"]
        target = sensor["latest_value"]
        base = target / threshold if threshold else 0.1
        drift = rng.uniform(-0.06, 0.06)
        for h in range(HOURS, 0, -1):
            ts = ANCHOR - timedelta(hours=h)
            # 最后一个点固定为目标值，保证评分可复现；其余点叠加周期与噪声
            if h == 1:
                ratio = base
            else:
                ratio = base + drift * (h / HOURS) + 0.05 * math.sin(h / 4.0) + rng.uniform(-0.02, 0.02)
            ratio = max(0.02, ratio)
            readings.append({
                "site_id": sensor["site_id"],
                "sensor_id": sensor["id"],
                "type": sensor["type"],
                "value": round(threshold * ratio, 2),
                "ts": ts.strftime("%Y-%m-%d %H:%M"),
            })
    readings.sort(key=lambda r: (r["site_id"], r["type"], r["ts"]))
    return readings


SENSORS = _build_sensors()
READINGS = _build_readings(SENSORS)


def normalize(value: float, threshold: float) -> float:
    if threshold <= 0:
        return 0.0
    return min(100.0, round(value / threshold * 100, 2))


def level_for(score: float) -> dict[str, str]:
    for floor, level, label in WARNING_LEVELS:
        if score >= floor:
            return {"level": level, "label": label}
    return {"level": "绿色", "label": "稳定"}


def latest_reading(site_id: int, stype: str) -> dict[str, Any] | None:
    for reading in reversed(READINGS):
        if reading["site_id"] == site_id and reading["type"] == stype:
            return reading
    return None


def compute_site_risk(site_id: int) -> dict[str, Any]:
    site = next((s for s in SITES if s["id"] == site_id), None)
    if not site:
        return {"error": f"站点 {site_id} 不存在"}
    factors = []
    total = 0.0
    for sensor in SENSORS:
        if sensor["site_id"] != site_id:
            continue
        reading = latest_reading(site_id, sensor["type"])
        value = reading["value"] if reading else sensor["latest_value"]
        percent = normalize(value, sensor["threshold"])
        weighted = round(percent * RISK_WEIGHTS.get(sensor["type"], 0.1), 2)
        total += weighted
        factors.append({
            "type": sensor["type"],
            "label": sensor["label"],
            "value": value,
            "unit": sensor["unit"],
            "threshold": sensor["threshold"],
            "percent": percent,
            "weighted": weighted,
        })
    score = min(100.0, round(total, 2))
    grade = level_for(score)
    return {
        "site_id": site["id"],
        "site_name": site["name"],
        "region": site["region"],
        "score": score,
        "level": grade["level"],
        "label": grade["label"],
        "factors": factors,
    }


def risk_matrix() -> list[dict[str, Any]]:
    rows = [compute_site_risk(s["id"]) for s in SITES]
    return sorted(rows, key=lambda r: r["score"], reverse=True)


def trend(site_id: int, stype: str, buckets: int = 12) -> list[dict[str, Any]]:
    grouped: dict[str, list[float]] = {}
    for reading in READINGS:
        if reading["site_id"] != site_id or reading["type"] != stype:
            continue
        grouped.setdefault(reading["ts"][:13], []).append(reading["value"])
    keys = sorted(grouped.keys())[-buckets:]
    return [
        {"time": k, "avg": round(sum(grouped[k]) / len(grouped[k]), 2), "max": max(grouped[k])}
        for k in keys
    ]


def _build_warnings() -> list[dict[str, Any]]:
    warnings: list[dict[str, Any]] = []
    for row in risk_matrix():
        if row["score"] < 50:
            continue
        warnings.append({
            "id": len(warnings) + 1,
            "site_id": row["site_id"],
            "site_name": row["site_name"],
            "level": row["level"],
            "label": row["label"],
            "score": row["score"],
            "status": "处理中",
            "owner": next(s["manager"] for s in SITES if s["id"] == row["site_id"]),
            "advice": advice_for(row["level"]),
            "created_at": (ANCHOR - timedelta(minutes=37 * (len(warnings) + 1))).strftime("%Y-%m-%d %H:%M"),
        })
    return warnings


def advice_for(level: str) -> str:
    return {
        "红色": "立即启动应急响应，组织受威胁人员撤离，保持连续监测并上报主管部门。",
        "橙色": "组织专家会商，划定警戒范围，复核关键传感器数据并加密监测频次。",
        "黄色": "加密巡查频次，检查排水系统与裂缝扩展情况，做好物资准备。",
        "蓝色": "保持远程关注，安排常规巡检。",
        "绿色": "维持正常监测节奏。",
    }.get(level, "保持远程关注，安排常规巡检。")


WARNINGS = _build_warnings()
TASKS: list[dict[str, Any]] = []
