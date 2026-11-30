"""全局配置：LLM 接入参数、风险评分权重、路径。"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

try:  # python-dotenv 只是便利项，缺失时读系统环境变量也能跑
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")
except ImportError:
    pass

# ---- LLM 接入（OpenAI 兼容协议，可换 DeepSeek / 通义 / 智谱 / OpenAI）----
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat").strip()
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "30"))
MAX_AGENT_STEPS = int(os.getenv("MAX_AGENT_STEPS", "5"))

# ---- 业务配置：5 类传感器权重，合计 1.0 ----
RISK_WEIGHTS = {
    "displacement": 0.30,  # 位移
    "rainfall": 0.22,      # 雨量
    "crack": 0.20,         # 裂缝
    "tilt": 0.18,          # 倾角
    "soil": 0.10,          # 土壤含水率
}

# 五级预警：下限分数 -> 等级
WARNING_LEVELS = [
    (85, "红色", "重大风险"),
    (70, "橙色", "高风险"),
    (50, "黄色", "较高风险"),
    (30, "蓝色", "关注风险"),
    (0, "绿色", "稳定"),
]

DOCS_DIR = BASE_DIR / "docs"
WEB_DIR = BASE_DIR / "web"
DATA_DIR = BASE_DIR / "data"

MODE = "online" if LLM_API_KEY else "offline"
