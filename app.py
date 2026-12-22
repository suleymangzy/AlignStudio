from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pathlib import Path
import json
import asyncio

from src.config import CONFIG, discover_adapters
from src.model_engine import model_engine
from src.preferences import preference_store
from src.benchmark_data import benchmark_payload

BASE_DIR = Path(__file__).resolve().parent
app = FastAPI(title="AlignStudio", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class GenerateRequest(BaseModel):
    prompt: str
    model_a: str = "Model_SFT-GP-Strat1k"
    model_b: str = "Model_GP-DPO"
    profile: str = "concise"
    max_new_tokens: int = 512
    temperature: float = 0.7
    seed: int = 42


class VoteRequest(BaseModel):
    prompt: str
    chosen: str
    rejected: str
    model_a: str | None = None
    model_b: str | None = None
    profile: str | None = None


@app.get("/api/status")
async def status():
    return model_engine.status()


@app.get("/api/config")
async def config():
    return CONFIG


@app.get("/api/adapters")
async def adapters():
    return {"adapters": discover_adapters()}


@app.get("/api/benchmark")
async def benchmark():
    return benchmark_payload()


@app.post("/api/generate")
async def generate(req: GenerateRequest):
    async def event_stream():
        yield f"data: {json.dumps({'type': 'start', 'seed': req.seed})}\n\n"
        try:
            async for payload in model_engine.generate_stream(
                prompt=req.prompt,
                adapter_name=req.model_a,
                profile=req.profile,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                seed=req.seed,
            ):
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type':'error','message':str(exc)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/compare")
async def compare(req: GenerateRequest):
    async def event_stream():
        yield f"data: {json.dumps({'type': 'start', 'seed': req.seed})}\n\n"
        for side in ("A", "B"):
            try:
                adapter = req.model_a if side == "A" else req.model_b
                yield f"data: {json.dumps({'type':'side','side':side,'model':adapter})}\n\n"
                async for payload in model_engine.generate_stream(
                    prompt=req.prompt,
                    adapter_name=adapter,
                    profile=req.profile,
                    max_new_tokens=req.max_new_tokens,
                    temperature=req.temperature,
                    seed=req.seed,
                ):
                    payload["side"] = side
                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                    if payload["type"] == "error":
                        break
            except Exception as exc:
                yield f"data: {json.dumps({'type':'error','side':side,'message':str(exc)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/preferences")
async def add_preference(req: VoteRequest):
    return preference_store.add(req.model_dump())


@app.get("/api/preferences")
async def preference_summary():
    return preference_store.summary()


@app.get("/api/preferences/export/jsonl")
async def export_jsonl():
    path = preference_store.export_jsonl()
    return FileResponse(path, media_type="application/x-ndjson", filename="alignstudio_preferences.jsonl")


@app.get("/api/preferences/export/markdown")
async def export_markdown():
    path = preference_store.export_markdown()
    return FileResponse(path, media_type="text/markdown", filename="alignstudio_session.md")


app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.get("/")
async def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
