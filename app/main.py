"""FastAPI server hosting both the Interactive MS Delta Allocation Command Center UI
and the live Google ADK + BigQuery MCP + BigQuery ML conversational API.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types as genai_types
from pydantic import BaseModel, Field

from agent.agent import root_agent
from agent import planner_engine as engine

APP_NAME = "ms_delta_closure_triage"
STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(
    title="MS Delta Post-Closure Telehealth & Broadband Equity Assistant",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

session_service = InMemorySessionService()
adk_runner = Runner(
    agent=root_agent,
    app_name=APP_NAME,
    session_service=session_service,
)


class PlanRequest(BaseModel):
    budget_usd: int = Field(default=1_800_000, ge=50_000, le=20_000_000)
    include_urban_comparator: bool = False
    counties: list[str] | None = None
    max_closure_distance_km: float | None = None
    max_tablet_tracts: int | None = None
    max_kiosk_tracts: int | None = None
    max_van_tracts: int | None = None
    max_wireline_tracts: int | None = None
    min_kiosk_near_fqhc: int = 0
    unit_costs: dict[str, int] | None = None


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "project": engine.PROJECT_ID,
        "dataset": engine.DATASET_ID,
        "agent": root_agent.name,
        "model": root_agent.model,
    }


@app.get("/api/bootstrap")
def bootstrap_data() -> dict[str, Any]:
    """Returns full MS Delta tracts (with GeoJSON polygons & ML.EXPLAIN_PREDICT drivers),
    90 active organizational facilities, 18 historical closures, default $1.8M plan,
    and BigQuery ML model diagnostics in one fast payload."""
    bundle = engine.load_tracts_and_facilities()
    default_plan = engine.optimize_allocation_plan(budget_usd=1_800_000)
    diagnostics = engine.get_model_diagnostics()
    memo_md = engine.generate_board_memo_markdown(default_plan, diagnostics)
    return {
        "tracts": bundle["tracts"],
        "facilities": bundle["facilities"],
        "closures": bundle["closures"],
        "plan": default_plan,
        "diagnostics": diagnostics,
        "memo_markdown": memo_md,
    }


@app.post("/api/plan")
def compute_plan(req: PlanRequest) -> dict[str, Any]:
    plan = engine.optimize_allocation_plan(
        budget_usd=req.budget_usd,
        include_urban_comparator=req.include_urban_comparator,
        counties=req.counties,
        max_closure_distance_km=req.max_closure_distance_km,
        max_tablet_tracts=req.max_tablet_tracts,
        max_kiosk_tracts=req.max_kiosk_tracts,
        max_van_tracts=req.max_van_tracts,
        max_wireline_tracts=req.max_wireline_tracts,
        min_kiosk_near_fqhc=req.min_kiosk_near_fqhc,
        unit_costs=req.unit_costs,
    )
    memo_md = engine.generate_board_memo_markdown(plan)
    return {"plan": plan, "memo_markdown": memo_md}


@app.get("/api/tract/{geoid}")
def get_tract_detail(geoid: str) -> dict[str, Any]:
    bundle = engine.load_tracts_and_facilities()
    match = next((t for t in bundle["tracts"] if t["census_tract_geoid"] == geoid), None)
    if not match:
        raise HTTPException(status_code=404, detail=f"Tract {geoid} not found")
    scored = engine.score_interventions_for_tract(match)
    return {"tract": match, "triage": scored}


@app.post("/api/chat")
async def chat_with_agent(req: ChatRequest) -> dict[str, Any]:
    """Runs a multi-turn conversation against the Python ADK `root_agent` (with BigQuery MCP
    + custom BQML/GIS tools) and returns both the final Markdown answer and live tool-call trace."""
    msg = (req.message or "").strip()
    if not msg:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    sid = req.session_id or f"planner-{uuid.uuid4().hex[:10]}"
    user_id = "ms_planner"

    existing = await session_service.get_session(app_name=APP_NAME, user_id=user_id, session_id=sid)
    if existing is None:
        await session_service.create_session(app_name=APP_NAME, user_id=user_id, session_id=sid)

    content = genai_types.Content(role="user", parts=[genai_types.Part.from_text(text=msg)])
    tool_calls: list[dict[str, Any]] = []
    final_chunks: list[str] = []

    async for event in adk_runner.run_async(user_id=user_id, session_id=sid, new_message=content):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if getattr(part, "function_call", None):
                    fc = part.function_call
                    tool_calls.append({
                        "tool": fc.name,
                        "args": dict(fc.args) if fc.args else {},
                    })
        if event.is_final_response() and event.content and event.content.parts:
            for part in event.content.parts:
                if getattr(part, "text", None):
                    final_chunks.append(part.text)

    reply = "\n".join(final_chunks).strip() or "Completed tool analysis — ask a follow-up for details."
    return {
        "session_id": sid,
        "reply": reply,
        "tool_calls": tool_calls,
    }


if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def serve_index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.is_file():
        return HTMLResponse("<h1>UI building...</h1>")
    return FileResponse(str(index_file))
