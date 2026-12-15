"""
Typed FastAPI v2 Simulator Routes sharing the unified blinded submission pipeline:
- MANUAL: preview sender/receiver profiles, submit single tx, step through manual chain hop by hop
- AUTOMATED: start / pause / resume / stop / speed / deterministic batch
- SCENARIO / ATTACKER & MIXED: list versioned YAMLs, run scenario, run mixed, inspect decisions, replay
- HOLD LIFECYCLE: operator release / refund
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Literal, Optional
from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from adsl_core.db import get_conn
from adsl_core.errors import NotFoundError
from .scenario_loader import PolicyType, load_all_scenarios
from .submission_pipeline import GLOBAL_SUBMISSION_PIPELINE, SubmitTransactionRequest
from .telemetry import (
    build_dashboard_snapshot,
    get_transaction_drawer_detail,
    sample_accounts_by_bank,
)
from .unified_orchestrator import AutomatedConfig, GLOBAL_ORCHESTRATOR, ManualHopSpec

simulator_v2_router = APIRouter(prefix="/api/simulator/v2", tags=["Simulator v2 (Unified)"])


class ManualChainCreateRequest(BaseModel):
    hops: List[ManualHopSpec] = Field(min_length=1)


class SpeedUpdateRequest(BaseModel):
    speed: float = Field(gt=0.0, le=50.0)


class ScenarioRunRequest(BaseModel):
    scenario_id: str
    policy_type: PolicyType = "scripted"
    seed: int = 101
    param_overrides: Optional[Dict[str, Any]] = None


class MixedRunRequest(BaseModel):
    benign_count: int = Field(default=12, ge=1, le=500)
    scenario_ids: Optional[List[str]] = None
    policy_type: PolicyType = "bandit"
    seed: int = 2026
    hard_negative_ratio: float = Field(default=0.25, ge=0.0, le=0.5)
    noise_ratio: float = Field(default=0.10, ge=0.0, le=0.5)


class HoldActionRequest(BaseModel):
    sender_bank: Literal["SBI", "AXIS", "IOB"]
    transaction_id: str
    actor: str = "OPERATOR"


@simulator_v2_router.get("/preview")
def preview_sender_receiver(
    sender_bank: str,
    sender_account_id: str,
    receiver_bank: str,
    receiver_account_id: str,
):
    return GLOBAL_ORCHESTRATOR.preview_pair(sender_bank, sender_account_id, receiver_bank, receiver_account_id)


@simulator_v2_router.post("/manual/submit")
def submit_manual_transaction(req: SubmitTransactionRequest):
    return GLOBAL_ORCHESTRATOR.submit_manual(req).model_dump(mode="json")


@simulator_v2_router.post("/manual/chain")
def create_manual_chain(req: ManualChainCreateRequest):
    return GLOBAL_ORCHESTRATOR.create_manual_chain(req.hops)


@simulator_v2_router.get("/manual/chain/{chain_id}")
def get_manual_chain(chain_id: str):
    return GLOBAL_ORCHESTRATOR.get_manual_chain(chain_id)


@simulator_v2_router.post("/manual/chain/{chain_id}/step")
def step_manual_chain(chain_id: str):
    return GLOBAL_ORCHESTRATOR.step_manual_chain(chain_id)


@simulator_v2_router.post("/automated/start")
def start_automated(cfg: AutomatedConfig):
    return GLOBAL_ORCHESTRATOR.start_automated(cfg)


@simulator_v2_router.post("/automated/pause")
def pause_automated():
    return GLOBAL_ORCHESTRATOR.pause_automated()


@simulator_v2_router.post("/automated/resume")
def resume_automated():
    return GLOBAL_ORCHESTRATOR.resume_automated()


@simulator_v2_router.post("/automated/stop")
def stop_automated():
    return GLOBAL_ORCHESTRATOR.stop_automated()


@simulator_v2_router.post("/automated/speed")
def speed_automated(req: SpeedUpdateRequest):
    return GLOBAL_ORCHESTRATOR.set_automated_speed(req.speed)


@simulator_v2_router.get("/automated/status")
def status_automated():
    return GLOBAL_ORCHESTRATOR.get_automated_status()


@simulator_v2_router.get("/scenarios")
def list_scenarios():
    catalog = load_all_scenarios()
    return {
        "count": len(catalog),
        "scenarios": [s.model_dump() for s in catalog.values()],
    }


@simulator_v2_router.post("/scenario/run")
def run_attacker_scenario(req: ScenarioRunRequest):
    return GLOBAL_ORCHESTRATOR.attacker_runner.run_scenario(
        scenario_id=req.scenario_id,
        policy_type=req.policy_type,
        seed=req.seed,
        param_overrides=req.param_overrides,
    )


@simulator_v2_router.post("/mixed/run")
def run_mixed_simulation(req: MixedRunRequest):
    return GLOBAL_ORCHESTRATOR.run_mixed(
        benign_count=req.benign_count,
        scenario_ids=req.scenario_ids,
        policy_type=req.policy_type,
        seed=req.seed,
        hard_negative_ratio=req.hard_negative_ratio,
        noise_ratio=req.noise_ratio,
    )


@simulator_v2_router.post("/replay/{run_id}")
def replay_scenario_run(run_id: str):
    return GLOBAL_ORCHESTRATOR.attacker_runner.replay_run(run_id)


@simulator_v2_router.get("/runs/{run_id}")
def get_run_details(run_id: str):
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                SELECT run_id, mode, seed, status, scenario_id, scenario_version, policy_type, config, stats, replay_of_run_id, started_at, ended_at
                FROM simulator_runs WHERE run_id = %s
                """,
                (run_id,),
            )
            r = cur.fetchone()
            if not r:
                raise NotFoundError(f"Run {run_id} not found")
            cur.execute(
                """
                SELECT step_idx, hop_idx, fsm_state, scenario_id, policy_type, action_chosen, parameters_used, transaction_id, observable_outcome, reward, created_at
                FROM attacker_decisions WHERE run_id = %s ORDER BY step_idx ASC
                """,
                (run_id,),
            )
            decisions = [
                {
                    "step_idx": d[0],
                    "hop_idx": d[1],
                    "fsm_state": d[2],
                    "scenario_id": d[3],
                    "policy_type": d[4],
                    "action_chosen": d[5],
                    "parameters_used": d[6],
                    "transaction_id": d[7],
                    "observable_outcome": d[8],
                    "reward": float(d[9]),
                    "created_at": d[10].isoformat() if d[10] else None,
                }
                for d in cur.fetchall()
            ]
    return {
        "run_id": r[0],
        "mode": r[1],
        "seed": int(r[2]),
        "status": r[3],
        "scenario_id": r[4],
        "scenario_version": r[5],
        "policy_type": r[6],
        "config": r[7],
        "stats": r[8],
        "replay_of_run_id": r[9],
        "started_at": r[10].isoformat() if r[10] else None,
        "ended_at": r[11].isoformat() if r[11] else None,
        "attacker_decisions": decisions,
    }


@simulator_v2_router.post("/holds/release")
def release_hold(req: HoldActionRequest):
    return GLOBAL_SUBMISSION_PIPELINE.release_held_transaction(req.sender_bank, req.transaction_id, actor=req.actor)


@simulator_v2_router.post("/holds/refund")
def refund_hold(req: HoldActionRequest):
    return GLOBAL_SUBMISSION_PIPELINE.refund_held_transaction(req.sender_bank, req.transaction_id, actor=req.actor)


@simulator_v2_router.get("/dashboard")
def get_live_dashboard_snapshot(limit: int = Query(40, ge=1, le=200)):
    return build_dashboard_snapshot(limit=limit)


@simulator_v2_router.get("/transactions/{transaction_id}/detail")
def get_transaction_detail(transaction_id: str):
    return get_transaction_drawer_detail(transaction_id)


@simulator_v2_router.get("/accounts/sample")
def get_sample_accounts(limit_per_bank: int = Query(8, ge=1, le=25)):
    return sample_accounts_by_bank(limit_per_bank=limit_per_bank)


@simulator_v2_router.get("/stream")
async def sse_live_stream(limit: int = Query(40, ge=1, le=200), once: bool = Query(False)):
    async def event_gen():
        while True:
            payload = build_dashboard_snapshot(limit=limit)
            yield f"event: snapshot\ndata: {json.dumps(payload, default=str)}\n\n"
            if once:
                break
            await asyncio.sleep(1.0)

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@simulator_v2_router.websocket("/ws")
async def websocket_live_feed(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            payload = build_dashboard_snapshot(limit=40)
            await websocket.send_json(payload)
            try:
                msg = await asyncio.wait_for(websocket.receive_text(), timeout=1.0)
                if msg == "close":
                    break
            except asyncio.TimeoutError:
                pass
    except WebSocketDisconnect:
        return
