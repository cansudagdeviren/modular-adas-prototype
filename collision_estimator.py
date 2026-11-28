from dataclasses import dataclass


@dataclass
class VehicleBox:
    x1: int
    y1: int
    x2: int
    y2: int
    label: str = "vehicle"
    confidence: float = 1.0


@dataclass
class CollisionResult:
    target_box: VehicleBox | None
    proximity_score: float | None
    warning_level: str  # "NONE" | "CAUTION" | "CRITICAL"
    warning_text: str | None


class CollisionEstimator:
    def __init__(
        self,
        frame_width: int = 1280,
        frame_height: int = 720,
        caution_threshold: float = 0.52,
        critical_threshold: float = 0.70,
    ) -> None:
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.caution_threshold = caution_threshold
        self.critical_threshold = critical_threshold

    def estimate(self, boxes: list[VehicleBox]) -> CollisionResult:
        if not boxes:
            return CollisionResult(
                target_box=None,
                proximity_score=None,
                warning_level="NONE",
                warning_text=None,
            )

        center_x = self.frame_width / 2.0
        corridor_half_width = self.frame_width * 0.25

        forward_candidates = []
        for box in boxes:
            box_center_x = (box.x1 + box.x2) / 2.0
            if abs(box_center_x - center_x) <= corridor_half_width:
                forward_candidates.append(box)

        pool = forward_candidates if forward_candidates else boxes
        target = max(
            pool,
            key=lambda b: (b.y2 / self.frame_height) * 0.7 + ((b.x2 - b.x1) / self.frame_width) * 0.3,
        )

        height_ratio = max(0.0, min(1.0, target.y2 / self.frame_height))
        width_ratio = max(0.0, min(1.0, (target.x2 - target.x1) / self.frame_width))
        proximity_score = round(0.65 * height_ratio + 0.35 * width_ratio, 2)

        warning_level = "NONE"
        warning_text = None

        if proximity_score >= self.critical_threshold:
            warning_level = "CRITICAL"
            warning_text = "CARPISMA RISKI! FREN YAPIN"
        elif proximity_score >= self.caution_threshold:
            warning_level = "CAUTION"
            warning_text = "YAKIN TAKIP UYARISI"

        return CollisionResult(
            target_box=target,
            proximity_score=proximity_score,
            warning_level=warning_level,
            warning_text=warning_text,
        )