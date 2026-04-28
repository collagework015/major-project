"""
Message definitions for the mesh network.

Each message travelling through the swarm carries:
  - A unique ID (used for deduplication)
  - Source and optional target drone IDs
  - The path it has already traversed (for loop detection & visualisation)
  - A typed payload
"""
import uuid
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, List, Optional


class MessageType(str, Enum):
    MAP_UPDATE = "map_update"          # share grid-cell probability updates
    DETECTION_ALERT = "detection_alert"  # high-confidence human detection
    HEARTBEAT = "heartbeat"            # periodic alive signal
    TASK_ASSIGN = "task_assign"        # swarm coordinator assigns a zone
    SYNC_REQUEST = "sync_request"      # request full map snapshot
    SYNC_RESPONSE = "sync_response"    # full map snapshot reply


@dataclass
class Message:
    type: MessageType
    source: str                            # drone_id of originator
    payload: Any                           # content depends on type
    target: Optional[str] = None          # None = broadcast
    path: List[str] = field(default_factory=list)   # relay path (drone IDs)
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: float = field(default_factory=time.time)
    hop_count: int = 0

    def hop(self, relay_id: str) -> "Message":
        """Return a new Message with relay_id appended to path and hop_count incremented."""
        return Message(
            type=self.type,
            source=self.source,
            payload=self.payload,
            target=self.target,
            path=self.path + [relay_id],
            id=self.id,
            timestamp=self.timestamp,
            hop_count=self.hop_count + 1,
        )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "type": self.type.value,
            "source": self.source,
            "target": self.target,
            "path": self.path,
            "payload": self.payload,
            "timestamp": self.timestamp,
            "hop_count": self.hop_count,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Message":
        return cls(
            id=d["id"],
            type=MessageType(d["type"]),
            source=d["source"],
            payload=d["payload"],
            target=d.get("target"),
            path=d.get("path", []),
            timestamp=d.get("timestamp", time.time()),
            hop_count=d.get("hop_count", 0),
        )
