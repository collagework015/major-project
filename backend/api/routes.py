"""
FastAPI REST routes and WebSocket endpoint.

REST endpoints
--------------
  GET  /map                  – full grid map snapshot
  GET  /drones               – all drone states
  GET  /drones/{id}          – single drone state
  GET  /network              – mesh network topology + recent messages
  GET  /feed/{drone_id}      – camera + thermal base64 images
  GET  /debug/ground_truth   – reveals hidden ground truth (debug only)
  GET  /stats                – exploration progress + danger cell count

WebSocket
---------
  WS   /ws                   – streams full state at tick rate
"""
import asyncio
import logging
from typing import Set

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)

router = APIRouter()

# The swarm manager and AirSim bridge are injected at startup (set by main.py)
_swarm = None
_bridge = None


def set_swarm(swarm) -> None:
    global _swarm
    _swarm = swarm


def set_bridge(bridge) -> None:
    global _bridge
    _bridge = bridge


# ------------------------------------------------------------------
# REST endpoints
# ------------------------------------------------------------------

@router.get("/map")
async def get_map():
    if _swarm is None:
        raise HTTPException(503, "Swarm not initialised")
    return JSONResponse({"cells": _swarm.get_map()})


@router.get("/drones")
async def get_drones():
    if _swarm is None:
        raise HTTPException(503, "Swarm not initialised")
    return JSONResponse({"drones": _swarm.get_all_drone_states()})


@router.get("/drones/{drone_id}")
async def get_drone(drone_id: str):
    if _swarm is None:
        raise HTTPException(503, "Swarm not initialised")
    state = _swarm.get_drone_state(drone_id)
    if state is None:
        raise HTTPException(404, f"Drone '{drone_id}' not found")
    return JSONResponse(state)


@router.get("/network")
async def get_network():
    if _swarm is None:
        raise HTTPException(503, "Swarm not initialised")
    return JSONResponse(_swarm.get_network())


@router.get("/feed/{drone_id}")
async def get_feed(drone_id: str):
    if _swarm is None:
        raise HTTPException(503, "Swarm not initialised")
    if _bridge is None:
        raise HTTPException(503, "AirSim bridge not initialised")
    if drone_id not in _swarm.drones:
        raise HTTPException(404, f"Drone '{drone_id}' not found")
    rgb = _bridge.get_camera_feed(drone_id)
    thermal = _bridge.get_thermal_feed(drone_id)
    return JSONResponse({"drone_id": drone_id, "rgb": rgb, "thermal": thermal})


@router.get("/stats")
async def get_stats():
    if _swarm is None:
        raise HTTPException(503, "Swarm not initialised")
    danger = _swarm.get_danger_cells()
    return JSONResponse(
        {
            "exploration_progress": round(_swarm.grid_map.exploration_progress(), 3),
            "danger_cell_count": len(danger),
            "danger_cells": danger,
            "drone_count": len(_swarm.drones),
            "tick": _swarm._tick_count,
        }
    )


@router.get("/debug/ground_truth")
async def get_ground_truth():
    """Debug-only: exposes the hidden ground truth. Remove in production."""
    if _swarm is None:
        raise HTTPException(503, "Swarm not initialised")
    return JSONResponse({"cells": _swarm.ground_truth.to_list()})


# ------------------------------------------------------------------
# WebSocket – live state broadcast
# ------------------------------------------------------------------

_ws_clients: Set[WebSocket] = set()


@router.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    _ws_clients.add(ws)
    logger.info("WebSocket client connected (total: %d)", len(_ws_clients))
    try:
        while True:
            # Keep connection alive; actual data is pushed by the broadcaster
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        _ws_clients.discard(ws)
        logger.info("WebSocket client disconnected (total: %d)", len(_ws_clients))


async def broadcast_loop(tick_rate: float = 0.5) -> None:
    """
    Background task that pushes state to all connected WebSocket clients.
    Launched from main.py's startup event.
    """
    global _ws_clients
    while True:
        await asyncio.sleep(tick_rate)
        if not _ws_clients or _swarm is None:
            continue
        payload = _swarm.get_state()
        # Attach camera/detection data to each drone entry
        if _bridge is not None:
            for drone in payload.get("drones", []):
                did = drone["id"]
                drone["rgb_frame"]     = _bridge.get_camera_feed(did)
                drone["thermal_frame"] = _bridge.get_thermal_feed(did)
                detections = _swarm.get_drone_detections(did)
                drone["person_count"]  = detections.get("person_count", 0)
                drone["bboxes"]        = detections.get("bboxes", [])
        dead: Set[WebSocket] = set()
        for ws in list(_ws_clients):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.add(ws)
        _ws_clients -= dead
