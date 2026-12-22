import json
import logging
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from src.config import SEED
from src.model_engine import model_engine

BASE_DIR = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)
app = FastAPI(title="AlignStudio", version="2.0")

ModelName = Literal[
    "Model_IFD-GRPO", "Model_IFD-DPO", "Model_IFD-RDPO",
    "Model_GP-GRPO", "Model_GP-DPO", "Model_GP-RDPO",
]


class CompareRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=12000)
    model_a: ModelName
    model_b: ModelName

    @field_validator("prompt")
    @classmethod
    def prompt_not_blank(cls, value):
        if not value.strip():
            raise ValueError("Prompt boş olamaz.")
        return value


def sse(payload):
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.get("/api/status")
async def status():
    return model_engine.status()


@app.post("/api/compare")
async def compare(req: CompareRequest):
    async def event_stream():
        yield sse({"type": "start", "seed": SEED})
        for side, adapter in (("A", req.model_a), ("B", req.model_b)):
            yield sse({"type": "side", "side": side, "model": adapter})
            try:
                async for payload in model_engine.generate_stream(req.prompt, adapter):
                    yield sse({**payload, "side": side})
            except Exception as exc:
                logger.exception("Model üretimi başarısız: %s", adapter)
                yield sse({
                    "type": "error",
                    "side": side,
                    "message": f"{adapter} için üretim başarısız: {exc}",
                })
                return

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.get("/")
async def index():
    return FileResponse(BASE_DIR / "static" / "index.html", headers={"Cache-Control": "no-store"})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
