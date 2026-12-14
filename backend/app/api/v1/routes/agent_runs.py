"""
/api/v1/agent/runs: the runtime-based research agent.

POST /agent/runs                 start a run          -> {run_id}
GET  /agent/runs                 recent runs
GET  /agent/runs/{id}            status, answer, metrics, plan
GET  /agent/runs/{id}/events     SSE: every event as it's appended (replays history first)
GET  /agent/runs/{id}/trace      self-contained HTML trace viewer
POST /agent/runs/{id}/resume     resume a stopped/interrupted run
POST /agent/runs/{id}/cancel
"""

from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from hivemind.observability import build_trace, to_html

router = APIRouter(prefix="/agent/runs", tags=["Agent runtime"])


class StartRun(BaseModel):
    query: str = Field(..., min_length=3, max_length=4000)


def _svc(request: Request):  # type: ignore[no-untyped-def]
    svc = getattr(request.app.state, "agent_runs", None)
    if svc is None:
        raise HTTPException(503, "agent runtime not initialised")
    return svc


@router.post("")
async def start_run(body: StartRun, request: Request) -> dict[str, str]:
    return {"run_id": _svc(request).start(body.query)}


@router.get("")
async def list_runs(request: Request, limit: int = 30) -> list[dict]:
    return [r for r in _svc(request).runtime.store.runs(limit) if not r["parent_run_id"]]


@router.get("/{run_id}")
async def get_run(run_id: str, request: Request) -> dict:
    st = _svc(request).runtime.load(run_id)
    if not st.task:
        raise HTTPException(404, "run not found")
    return {**st.summary(), "task": st.task, "answer": st.answer, "plan": st.plan}


@router.get("/{run_id}/events")
async def stream_events(run_id: str, request: Request) -> StreamingResponse:
    store = _svc(request).runtime.store
    if not store.exists(run_id):
        raise HTTPException(404, "run not found")

    async def gen():  # type: ignore[no-untyped-def]
        sent = 0
        while not await request.is_disconnected():
            evs = store.events(run_id)
            for e in evs[sent:]:
                yield f"event: {e.type}\ndata: {json.dumps(e.model_dump(), default=str)}\n\n"
                if e.type == "run_finished":
                    return
            sent = len(evs)
            await asyncio.sleep(0.5)

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.get("/{run_id}/trace", response_class=HTMLResponse)
async def trace(run_id: str, request: Request) -> str:
    try:
        return to_html([build_trace(_svc(request).runtime.store, run_id)], title=f"HiveMind run {run_id}")
    except KeyError:
        raise HTTPException(404, "run not found") from None


@router.post("/{run_id}/resume")
async def resume(run_id: str, request: Request) -> dict[str, str]:
    _svc(request).resume(run_id)
    return {"status": "resuming"}


@router.post("/{run_id}/cancel")
async def cancel(run_id: str, request: Request) -> dict[str, str]:
    _svc(request).runtime.cancel(run_id)
    return {"status": "cancel requested"}
