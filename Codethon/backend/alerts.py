"""
alerts.py — Alert Generation Engine
=====================================
Generates structured alert objects for PPE violations.
Maintains a rolling history of the last N alerts.
"""

import logging
from datetime import datetime, timezone
from collections import deque
from typing import Optional

logger = logging.getLogger(__name__)

# ── Alert severity mapping ──────────────────────────────────────────────────
SEVERITY_MAP: dict[str, str] = {
    "helmet_missing":      "high",
    "vest_missing":        "high",
    "ppe_missing":         "critical",   # both missing
    "worker_fall":         "critical",   # USP: Fall detection
    "wrong_zone":          "warning",    # Shift management zone mismatch
    "no_workers":          "info",
}

# ── Alert type → human-readable message ─────────────────────────────────────
MESSAGE_MAP: dict[str, str] = {
    "helmet_missing":  "Helmet Missing — Worker exposed to head injury risk",
    "vest_missing":    "Safety Vest Missing — Worker has low visibility",
    "ppe_missing":     "No PPE Detected — Immediate intervention required",
    "worker_fall":     "EMERGENCY: Worker Fall Detected! Immediate assistance required.",
    "wrong_zone":      "Wrong Zone Violation — Worker present in unassigned area",
    "no_workers":      "No workers currently detected in frame",
}


def build_alert(
    alert_type: str,
    worker_id: Optional[int] = None,
    extra: Optional[dict] = None,
) -> dict:
    """
    Build a single structured alert dictionary.

    Args:
        alert_type: One of the keys in SEVERITY_MAP / MESSAGE_MAP.
        worker_id:  Optional integer index of the affected worker.
        extra:      Any additional metadata to embed in the alert.

    Returns:
        Fully populated alert dict ready for JSON serialisation.
    """
    now = datetime.now(tz=timezone.utc).isoformat()

    alert: dict = {
        "id":        f"{alert_type}_{now}",
        "type":      alert_type,
        "message":   MESSAGE_MAP.get(alert_type, alert_type.replace("_", " ").title()),
        "severity":  SEVERITY_MAP.get(alert_type, "medium"),
        "timestamp": now,
        "worker_id": worker_id,
    }

    if extra:
        alert["meta"] = extra

    logger.debug("Alert generated: type=%s severity=%s worker=%s",
                 alert_type, alert["severity"], worker_id)
    return alert


# ── Alert History Manager ────────────────────────────────────────────────────

class AlertHistory:
    """
    Thread-safe rolling buffer for recent alerts.
    Keeps only the latest `max_size` alerts in memory.
    """

    def __init__(self, max_size: int = 10) -> None:
        self._buffer: deque[dict] = deque(maxlen=max_size)
        self.max_size = max_size

    def push(self, alert: dict) -> None:
        """Add an alert to the history buffer."""
        self._buffer.append(alert)

    def push_many(self, alerts: list[dict]) -> None:
        """Bulk-insert multiple alerts."""
        for alert in alerts:
            self._buffer.append(alert)

    def get_recent(self) -> list[dict]:
        """Return a snapshot of the current alert buffer (newest last)."""
        return list(self._buffer)

    def clear(self) -> None:
        """Flush all stored alerts."""
        self._buffer.clear()

    def __len__(self) -> int:
        return len(self._buffer)


def generate_violation_alerts(
    worker_id: int,
    has_helmet: bool,
    has_vest: bool,
    is_falling: bool = False,
    risk_score: int = 0,
    wrong_zone: bool = False,
    worker_name: str = "Unknown",
    assigned_zone: str = "Unknown",
) -> list[dict]:
    """
    Generate the correct set of alerts for a single worker
    based on which PPE items are missing, if they have fallen,
    or if they are in the wrong zone.
    """
    alerts: list[dict] = []
    
    extra_meta = {"risk_score": risk_score}

    if is_falling:
        alerts.append(build_alert("worker_fall", worker_id=worker_id, extra=extra_meta))

    if not has_helmet and not has_vest:
        alerts.append(build_alert("ppe_missing", worker_id=worker_id, extra=extra_meta))
    elif not has_helmet:
        alerts.append(build_alert("helmet_missing", worker_id=worker_id, extra=extra_meta))
    elif not has_vest:
        alerts.append(build_alert("vest_missing", worker_id=worker_id, extra=extra_meta))

    if wrong_zone:
        zone_meta = extra_meta.copy()
        zone_meta.update({"worker_name": worker_name, "assigned_zone": assigned_zone})
        alerts.append(build_alert("wrong_zone", worker_id=worker_id, extra=zone_meta))

    return alerts
