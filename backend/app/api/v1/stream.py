"""Server-Sent Events (SSE) streaming endpoint for real-time conditional 4-agent pipeline progress."""
from __future__ import annotations

import asyncio
import json
from typing import AsyncGenerator

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import select
from sse_starlette.sse import EventSourceResponse

from app.database import AsyncSessionLocal
from app.models.contract import Contract
from app.services.orchestrator import run_contract_analysis

router = APIRouter(prefix="/stream", tags=["stream"])


@router.get("/{contract_id}")
@router.post("/{contract_id}")
async def stream_contract_analysis(
    contract_id: str,
    negotiation_stance: str = Query("balanced"),
) -> EventSourceResponse:
    """Run multi-round analysis while streaming live 4-agent StateGraph events over SSE."""
    # Verify contract exists before opening SSE stream
    async with AsyncSessionLocal() as check_db:
        res = await check_db.execute(select(Contract).where(Contract.id == contract_id))
        if not res.scalars().first():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Contract '{contract_id}' not found",
            )

    async def event_generator() -> AsyncGenerator[dict[str, str], None]:
        queue: asyncio.Queue[dict] = asyncio.Queue()

        async def _cb(ev: dict) -> None:
            await queue.put(ev)

        async def _runner() -> Contract:
            # Dedicated session isolated from FastAPI request lifecycle so client disconnect is safe
            async with AsyncSessionLocal() as task_db:
                res = await task_db.execute(
                    select(Contract).where(Contract.id == contract_id)
                )
                contract = res.scalars().first()
                if not contract:
                    raise ValueError(f"Contract '{contract_id}' not found")
                return await run_contract_analysis(
                    task_db,
                    contract,
                    progress_callback=_cb,
                    negotiation_stance=negotiation_stance,
                )

        task = asyncio.create_task(_runner())

        while not task.done() or not queue.empty():
            try:
                ev = await asyncio.wait_for(queue.get(), timeout=0.25)
                yield {"event": "progress", "data": json.dumps(ev)}
            except asyncio.TimeoutError:
                continue

        exc = task.exception()
        if exc:
            yield {
                "event": "error",
                "data": json.dumps({"status": "failed", "error": str(exc)}),
            }
        else:
            updated = task.result()
            yield {
                "event": "completed",
                "data": json.dumps(
                    {
                        "status": "completed",
                        "contract_id": updated.id,
                        "overall_risk_score": updated.overall_risk_score,
                        "negotiation_rounds": (updated.risk_summary or {}).get(
                            "negotiation_rounds", 1
                        ),
                        "engine_mode": (updated.risk_summary or {}).get(
                            "engine_mode", "fallback"
                        ),
                    }
                ),
            }

    return EventSourceResponse(event_generator())
