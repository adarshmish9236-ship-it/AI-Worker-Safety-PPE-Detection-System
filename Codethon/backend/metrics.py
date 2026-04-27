"""
metrics.py — Real-Time Metrics Engine
=======================================
Maintains and calculates live safety compliance statistics.
Thread-safe counter updates with atomic snapshot reads.
"""

import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone

logger = logging.getLogger(__name__)


@dataclass
class FrameMetrics:
    """Immutable per-frame snapshot passed between pipeline stages."""
    total_workers:       int
    safe_workers:        int
    violation_workers:   int
    compliance_pct:      float
    timestamp:           str = field(default_factory=lambda: datetime.now(tz=timezone.utc).isoformat())


class MetricsEngine:
    """
    Accumulates rolling statistics across frames.

    All write operations are protected by a threading.Lock so the engine
    can be updated from a background thread while the API reads snapshots
    from the main thread without data races.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()

        # ── Cumulative session counters ──────────────────────────────────
        self._session_workers_seen:    int = 0
        self._session_violations_seen: int = 0
        self._frames_processed:        int = 0

        # ── Latest frame values (replaced each frame) ────────────────────
        self._current_workers:     int   = 0
        self._current_violations:  int   = 0
        self._current_compliance:  float = 100.0

        # ── FPS tracking ─────────────────────────────────────────────────
        self._fps:           float = 0.0
        self._last_tick:     float = 0.0   # epoch seconds

    # ── Public write API ─────────────────────────────────────────────────────

    def update(
        self,
        total_workers: int,
        violation_count: int,
    ) -> FrameMetrics:
        """
        Ingest per-frame detection results and compute derived metrics.

        Args:
            total_workers:   Number of persons detected in this frame.
            violation_count: Number of workers with one or more PPE violations.

        Returns:
            FrameMetrics snapshot for the current frame.
        """
        import time

        safe_workers = max(0, total_workers - violation_count)
        compliance   = _compute_compliance(total_workers, safe_workers)

        with self._lock:
            self._current_workers    = total_workers
            self._current_violations = violation_count
            self._current_compliance = compliance
            self._frames_processed  += 1

            # Session totals: accumulate only when workers are visible
            if total_workers > 0:
                self._session_workers_seen    += total_workers
                self._session_violations_seen += violation_count

            # FPS calculation (exponential moving average)
            now = time.monotonic()
            if self._last_tick > 0:
                frame_time  = now - self._last_tick
                instant_fps = 1.0 / frame_time if frame_time > 0 else 0.0
                # α = 0.2 → smooth but responsive
                self._fps = 0.8 * self._fps + 0.2 * instant_fps
            self._last_tick = now

        logger.debug(
            "Metrics updated | workers=%d violations=%d compliance=%.1f%%",
            total_workers, violation_count, compliance,
        )

        return FrameMetrics(
            total_workers=total_workers,
            safe_workers=safe_workers,
            violation_workers=violation_count,
            compliance_pct=round(compliance, 2),
        )

    # ── Public read API ──────────────────────────────────────────────────────

    def snapshot(self) -> dict:
        """
        Return a thread-safe point-in-time snapshot of all metrics.
        Safe to call from any thread at any time.
        """
        with self._lock:
            return {
                "workers":            self._current_workers,
                "violations":         self._current_violations,
                "safe_workers":       max(0, self._current_workers - self._current_violations),
                "compliance":         round(self._current_compliance, 2),
                "fps":                round(self._fps, 1),
                "frames_processed":   self._frames_processed,
                "session_stats": {
                    "total_workers_seen":    self._session_workers_seen,
                    "total_violations_seen": self._session_violations_seen,
                    "session_compliance":    _compute_compliance(
                        self._session_workers_seen,
                        self._session_workers_seen - self._session_violations_seen,
                    ),
                },
            }

    def reset_session(self) -> None:
        """Reset cumulative session counters (e.g., on a new shift start)."""
        with self._lock:
            self._session_workers_seen    = 0
            self._session_violations_seen = 0
            self._frames_processed        = 0
        logger.info("Session metrics reset.")

    @property
    def fps(self) -> float:
        with self._lock:
            return self._fps

    @property
    def frames_processed(self) -> int:
        with self._lock:
            return self._frames_processed


# ── Private helpers ──────────────────────────────────────────────────────────

def _compute_compliance(total: int, safe: int) -> float:
    """
    Compute compliance percentage.
    Returns 100.0 when no workers are present (no violations = safe).
    """
    if total == 0:
        return 100.0
    return (safe / total) * 100.0
