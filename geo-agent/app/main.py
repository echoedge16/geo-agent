from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import data
from .agent import agent
from .config import MODE, WEB_DIR

app = FastAPI(title="GeoAgent · 地质监测智能助手", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=500)
    session_id: str = "default"


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "mode": MODE,
        "sites": len(data.SITES),
        "warnings": len(data.WARNINGS),
        "docs_indexed": True,
    }


@app.get("/api/sites")
def sites() -> dict:
    return {"data": data.risk_matrix()}


@app.get("/api/warnings")
def warnings(level: str = "") -> dict:
    rows = [w for w in data.WARNINGS if not level or w["level"] == level]
    return {"count": len(rows), "data": rows}


@app.get("/api/tasks")
def tasks() -> dict:
    return {"count": len(data.TASKS), "data": data.TASKS}


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict:
    return agent.run(req.message, req.session_id)


@app.get("/api/chat/stream")
async def chat_stream(
    message: str = Query(..., min_length=1),
    session_id: str = "default",
) -> StreamingResponse:
    """SSE：先推送工具调用轨迹，再逐段推送答案，方便前端做过程可视化。"""
    import asyncio
    import json

    result = await asyncio.to_thread(agent.run, message, session_id)

    async def event_gen():
        for step in result["trace"]:
            if step.get("type") == "tool_call":
                yield f"event: trace\ndata: {json.dumps(step, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0.05)
        answer = result["answer"]
        for i in range(0, len(answer), 12):
            chunk = answer[i:i + 12]
            yield f"event: delta\ndata: {json.dumps({'text': chunk}, ensure_ascii=False)}\n\n"
            await asyncio.sleep(0.01)
        yield f"event: done\ndata: {json.dumps({'mode': result['mode'], 'elapsed_ms': result['elapsed_ms']}, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
