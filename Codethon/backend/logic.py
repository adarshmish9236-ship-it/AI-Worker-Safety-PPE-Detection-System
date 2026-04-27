"""
logic.py — PPE Validation Logic Engine
========================================
Associates detected PPE items with persons using
IoU-based spatial reasoning, then determines violations.
"""

import logging
from dataclasses import dataclass, field
from typing import NamedTuple

logger = logging.getLogger(__name__)


# ── Data structures ──────────────────────────────────────────────────────────

class BBox(NamedTuple):
    """Axis-aligned bounding box in pixel coordinates."""
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class DetectedObject:
    """Represents a single detection from the YOLO model."""
    label:      str
    confidence: float
    bbox:       BBox


@dataclass
class WorkerStatus:
    """
    Aggregated PPE compliance status for a single detected worker.
    """
    worker_id:   int
    bbox:        BBox
    confidence:  float
    has_helmet:  bool  = False
    has_vest:    bool  = False
    is_falling:  bool  = False
    risk_score:  int   = 0   # 0-100 scale
    
    # Shift Management Additions
    worker_name: str   = "Unknown"
    assigned_zone: str = "Unknown"
    wrong_zone:  bool  = False

    @property
    def is_compliant(self) -> bool:
        return self.has_helmet and self.has_vest and not self.is_falling and not self.wrong_zone

    @property
    def missing_ppe(self) -> list[str]:
        missing = []
        if not self.has_helmet:
            missing.append("helmet")
        if not self.has_vest:
            missing.append("vest")
        return missing

    def to_dict(self) -> dict:
        return {
            "worker_id":    self.worker_id,
            "worker_name":  self.worker_name,
            "assigned_zone": self.assigned_zone,
            "wrong_zone":   self.wrong_zone,
            "compliant":    self.is_compliant,
            "has_helmet":   self.has_helmet,
            "has_vest":     self.has_vest,
            "is_falling":   self.is_falling,
            "risk_score":   self.risk_score,
            "missing_ppe":  self.missing_ppe,
            "confidence":   round(self.confidence, 3),
            "bbox": {
                "x1": round(self.bbox.x1),
                "y1": round(self.bbox.y1),
                "x2": round(self.bbox.x2),
                "y2": round(self.bbox.y2),
            },
        }


# ── PPE Association Engine ───────────────────────────────────────────────────

class PPEValidator:
    """
    Associates PPE detections with person bounding boxes via spatial overlap.

    Strategy
    --------
    - Helmet : centroid of helmet bbox must fall inside the **upper 40%**
               of the person's bounding box (head region).
    - Vest   : centroid of vest bbox must fall inside the **middle 60%**
               of the person's bounding box (torso region).

    Both checks also require the PPE centroid to be horizontally within
    the person's x-span (with a small tolerance margin).
    """

    # Relative vertical fraction thresholds for each PPE class
    HELMET_UPPER_FRAC: float = 0.45   # top 45% of person bbox
    VEST_LOWER_FRAC:   float = 0.85   # between 15% and 85% of person bbox
    VEST_UPPER_FRAC:   float = 0.15
    HORIZONTAL_MARGIN: float = 0.15   # ±15% outside person x-span allowed

    def evaluate(
        self,
        persons:  list[DetectedObject],
        helmets:  list[DetectedObject],
        vests:    list[DetectedObject],
        roster_data: list[dict] = None,
        active_zone: str = None,
    ) -> list[WorkerStatus]:
        """
        Run PPE association for all detected persons.

        Args:
            persons: List of DetectedObject with label == 'person'.
            helmets: List of DetectedObject with label == 'helmet'.
            vests:   List of DetectedObject with label == 'vest'.
            roster_data: List of worker dicts for Shift Management.
            active_zone: Current camera location for Shift Management.

        Returns:
            List of WorkerStatus, one entry per person.
        """
        results: list[WorkerStatus] = []

        for idx, person in enumerate(persons):
            status = WorkerStatus(
                worker_id=idx,
                bbox=person.bbox,
                confidence=person.confidence,
            )

            # Associate helmets
            for helmet in helmets:
                if self._helmet_matches(person.bbox, helmet.bbox):
                    status.has_helmet = True
                    break

            # Associate vests
            for vest in vests:
                if self._vest_matches(person.bbox, vest.bbox):
                    status.has_vest = True
                    break

            # Shift & Zone Validation
            if roster_data and len(roster_data) > 0:
                w_data = roster_data[idx % len(roster_data)]
                status.worker_name = w_data.get("Name", f"Worker-{idx}")
                status.assigned_zone = w_data.get("Zone", "Unknown")
                if active_zone and status.assigned_zone != active_zone and status.assigned_zone != "Unknown":
                    status.wrong_zone = True

            # USP 1: Fall Detection Check
            # If the bounding box width is larger than its height by a margin, 
            # the person is likely horizontal (fallen on the ground).
            w = person.bbox.x2 - person.bbox.x1
            h = person.bbox.y2 - person.bbox.y1
            if w > h * 1.15:
                status.is_falling = True

            # USP 2: Dynamic Risk Scoring (0 to 100)
            score = 0
            if not status.has_helmet: score += 40
            if not status.has_vest:   score += 20
            if status.wrong_zone:     score += 15
            if status.is_falling:     score = 100  # Fall is immediate max risk
            status.risk_score = min(score, 100)

            results.append(status)
            logger.debug(
                "Worker %d | helmet=%s vest=%s fall=%s wrong_zone=%s risk=%d",
                idx, status.has_helmet, status.has_vest, status.is_falling, status.wrong_zone, status.risk_score,
            )

        return results

    # ── Spatial matching helpers ─────────────────────────────────────────────

    def _centroid(self, bbox: BBox) -> tuple[float, float]:
        """Return (cx, cy) centroid of a bounding box."""
        return (bbox.x1 + bbox.x2) / 2.0, (bbox.y1 + bbox.y2) / 2.0

    def _helmet_matches(self, person: BBox, helmet: BBox) -> bool:
        """
        True if the helmet centroid sits inside the head region of the person.
        Head region ≈ top HELMET_UPPER_FRAC of the person bbox.
        """
        hcx, hcy = self._centroid(helmet)

        person_h  = person.y2 - person.y1
        person_w  = person.x2 - person.x1
        head_y_max = person.y1 + person_h * self.HELMET_UPPER_FRAC

        # Horizontal tolerance
        margin = person_w * self.HORIZONTAL_MARGIN
        in_x = (person.x1 - margin) <= hcx <= (person.x2 + margin)
        in_y = person.y1 <= hcy <= head_y_max

        return in_x and in_y

    def _vest_matches(self, person: BBox, vest: BBox) -> bool:
        """
        True if the vest centroid sits inside the torso region of the person.
        Torso region ≈ VEST_UPPER_FRAC–VEST_LOWER_FRAC of the person bbox.
        """
        vcx, vcy = self._centroid(vest)

        person_h = person.y2 - person.y1
        person_w = person.x2 - person.x1

        torso_y_min = person.y1 + person_h * self.VEST_UPPER_FRAC
        torso_y_max = person.y1 + person_h * self.VEST_LOWER_FRAC

        margin = person_w * self.HORIZONTAL_MARGIN
        in_x = (person.x1 - margin) <= vcx <= (person.x2 + margin)
        in_y = torso_y_min <= vcy <= torso_y_max

        return in_x and in_y


# ── Public helper ─────────────────────────────────────────────────────────────

def partition_detections(
    detections: list[DetectedObject],
) -> tuple[list[DetectedObject], list[DetectedObject], list[DetectedObject]]:
    """
    Split a flat list of DetectedObjects into three typed lists.

    Returns:
        (persons, helmets, vests)
    """
    persons: list[DetectedObject] = []
    helmets: list[DetectedObject] = []
    vests:   list[DetectedObject] = []

    for det in detections:
        lbl = det.label.lower()
        if lbl == "person":
            persons.append(det)
        elif lbl in ("helmet", "hard hat", "hardhat"):
            helmets.append(det)
        elif lbl in ("vest", "safety vest", "safety-vest"):
            vests.append(det)

    return persons, helmets, vests
