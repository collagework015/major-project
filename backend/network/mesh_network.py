"""
Mesh network for drone-to-drone communication.

Architecture
------------
* Each drone registers itself with a (drone_id, position) pair.
* Two drones are *neighbours* when their Euclidean distance is within
  `communication_range`.
* Messages are routed greedily via multi-hop flooding with deduplication.
* The network tracks every message it has seen so the dashboard can
  visualise message flows.
"""
import asyncio
import math
import time
from collections import deque
from typing import Callable, Deque, Dict, List, Optional, Set, Tuple

from backend.config import CONFIG
from backend.network.message import Message, MessageType


# Type alias: handler receives (message, receiving_drone_id)
MessageHandler = Callable[[Message, str], None]


class DroneNode:
    """Represents a drone registered on the mesh."""

    def __init__(self, drone_id: str, position: Tuple[float, float]):
        self.drone_id = drone_id
        self.position = position           # (x, y) in grid coordinates
        self._handler: Optional[MessageHandler] = None
        self.inbox: asyncio.Queue = asyncio.Queue()

    def register_handler(self, handler: MessageHandler) -> None:
        self._handler = handler

    def update_position(self, position: Tuple[float, float]) -> None:
        self.position = position


class MeshNetwork:
    """
    Simulated mesh network.

    Usage
    -----
    net = MeshNetwork()
    net.register_drone("D0", (0, 0))
    net.register_drone("D1", (3, 4))
    net.send(message_from_D0)
    """

    def __init__(self):
        self._nodes: Dict[str, DroneNode] = {}
        self._seen_ids: Set[str] = set()          # dedup
        self._message_log: Deque[dict] = deque(maxlen=500)   # for dashboard
        self._handlers: Dict[str, MessageHandler] = {}
        self._range = CONFIG.network.communication_range
        self._max_hops = CONFIG.network.max_hops

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register_drone(
        self,
        drone_id: str,
        position: Tuple[float, float],
        handler: Optional[MessageHandler] = None,
    ) -> None:
        node = DroneNode(drone_id, position)
        if handler:
            node.register_handler(handler)
            self._handlers[drone_id] = handler
        self._nodes[drone_id] = node

    def update_position(self, drone_id: str, position: Tuple[float, float]) -> None:
        if drone_id in self._nodes:
            self._nodes[drone_id].update_position(position)

    def register_handler(self, drone_id: str, handler: MessageHandler) -> None:
        if drone_id in self._nodes:
            self._nodes[drone_id].register_handler(handler)
            self._handlers[drone_id] = handler

    # ------------------------------------------------------------------
    # Neighbour resolution
    # ------------------------------------------------------------------

    def _distance(self, a: str, b: str) -> float:
        px, py = self._nodes[a].position
        qx, qy = self._nodes[b].position
        # positions are grid coords; convert to metres
        cell = CONFIG.grid.cell_size
        return math.hypot((px - qx) * cell, (py - qy) * cell)

    def neighbours(self, drone_id: str) -> List[str]:
        """Return IDs of all drones within communication range."""
        if drone_id not in self._nodes:
            return []
        return [
            nid
            for nid in self._nodes
            if nid != drone_id and self._distance(drone_id, nid) <= self._range
        ]

    def get_all_links(self) -> List[Tuple[str, str]]:
        """Return unique pairs (a, b) where a and b are neighbours."""
        links = []
        ids = list(self._nodes.keys())
        for i, a in enumerate(ids):
            for b in ids[i + 1 :]:
                if self._distance(a, b) <= self._range:
                    links.append((a, b))
        return links

    # ------------------------------------------------------------------
    # Sending / routing
    # ------------------------------------------------------------------

    def send(self, message: Message) -> int:
        """
        Flood-broadcast the message from its source.

        Returns the number of drones that received the message.
        """
        if message.id in self._seen_ids:
            return 0
        self._seen_ids.add(message.id)
        self._message_log.append(
            {"event": "sent", "msg": message.to_dict(), "time": time.time()}
        )
        return self._flood(message, origin=message.source)

    def _flood(self, message: Message, origin: str) -> int:
        """Recursively relay the message to all reachable drones."""
        if message.hop_count >= self._max_hops:
            return 0

        delivered = 0
        for neighbour_id in self.neighbours(origin):
            # Don't send back to nodes already in the path
            if neighbour_id in message.path:
                continue
            # Directed message: skip if not the target and target is known
            if message.target and message.target != neighbour_id:
                # Still relay so it can reach the target via multi-hop
                pass

            relayed = message.hop(neighbour_id)

            # Deliver to the neighbour's handler
            handler = self._handlers.get(neighbour_id)
            if handler:
                handler(relayed, neighbour_id)
                delivered += 1
                self._message_log.append(
                    {
                        "event": "delivered",
                        "msg": relayed.to_dict(),
                        "time": time.time(),
                    }
                )

            # Continue flooding from this neighbour
            delivered += self._flood(relayed, origin=neighbour_id)

        return delivered

    # ------------------------------------------------------------------
    # Dashboard data
    # ------------------------------------------------------------------

    def get_network_state(self) -> dict:
        """Return a snapshot for the dashboard /network endpoint."""
        nodes = [
            {
                "id": did,
                "position": list(node.position),
            }
            for did, node in self._nodes.items()
        ]
        links = [
            {"source": a, "target": b} for a, b in self.get_all_links()
        ]
        recent_messages = list(self._message_log)[-50:]
        return {"nodes": nodes, "links": links, "recent_messages": recent_messages}

    def get_drone_ids(self) -> List[str]:
        return list(self._nodes.keys())
