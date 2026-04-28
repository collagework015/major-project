import asyncio
import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes import broadcast_loop, router, set_bridge, set_swarm
from backend.airsim_bridge.airsim_client import AirSimBridge
from backend.config import CONFIG
from backend.drone.swarm_manager import SwarmManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=== Drone Swarm Backend Starting ===")

    # 1. AirSim bridge
    bridge = AirSimBridge(drone_ids=CONFIG.drone.names)
    bridge.connect()
    set_bridge(bridge)

    # 2. Swarm manager
    swarm = SwarmManager()
    swarm.initialize(bridge=bridge)
    set_swarm(swarm)

    # 3. Background loops
    tick_task = asyncio.create_task(swarm.run_loop())
    broadcast_task = asyncio.create_task(
        broadcast_loop(tick_rate=CONFIG.server.ws_tick_rate)
    )

    logger.info("Backend running on port %d", CONFIG.server.port)

    yield

    logger.info("Shutting down...")
    swarm.stop()
    tick_task.cancel()
    broadcast_task.cancel()


def create_app():
    app = FastAPI(lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)
    return app


app = create_app()


if __name__ == "__main__":
    uvicorn.run(
        "backend.main:app",
        host=CONFIG.server.host,
        port=CONFIG.server.port,
    )