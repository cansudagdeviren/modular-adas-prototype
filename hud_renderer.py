import cv2
import numpy as np
from collision_estimator import CollisionResult, VehicleBox
from lane_detector import LaneResult


class HudRenderer:
    def __init__(self, lane_fill_alpha: float = 0.22) -> None:
        self.lane_fill_alpha = lane_fill_alpha

    def _draw_lane_corridor(self, frame: np.ndarray, lane_res: LaneResult) -> np.ndarray:
        if lane_res.left_line is None or lane_res.right_line is None:
            return frame

        lx1, ly1, lx2, ly2 = lane_res.left_line
        rx1, ry1, rx2, ry2 = lane_res.right_line

        overlay = frame.copy()
        polygon = np.array([[(lx1, ly1), (lx2, ly2), (rx2, ry2), (rx1, ry1)]], dtype=np.int32)

        fill_color = (0, 210, 90) if lane_res.departure_warning is None else (0, 120, 255)
        cv2.fillPoly(overlay, polygon, fill_color)
        blended = cv2.addWeighted(overlay, self.lane_fill_alpha, frame, 1 - self.lane_fill_alpha, 0)

        cv2.line(blended, (lx1, ly1), (lx2, ly2), (0, 255, 0), 5)
        cv2.line(blended, (rx1, ry1), (rx2, ry2), (0, 255, 0), 5)

        if lane_res.lane_center_x is not None:
            height = blended.shape[0]
            cv2.circle(blended, (int(lane_res.lane_center_x), height - 25), 8, (255, 255, 0), -1)

        return blended

    def _draw_all_boxes(
        self,
        frame: np.ndarray,
        boxes: list[VehicleBox],
        col_res: CollisionResult,
    ) -> None:
        all_color = (220, 180, 0)
        box_scores = getattr(col_res, "box_scores", None)
        h, w = frame.shape[:2]

        for idx, b in enumerate(boxes):
            if isinstance(box_scores, dict) and idx in box_scores:
                score = box_scores[idx]
            else:
                height_ratio = max(0.0, min(1.0, b.y2 / max(1, h)))
                width_ratio = max(0.0, min(1.0, (b.x2 - b.x1) / max(1, w)))
                score = round(0.65 * height_ratio + 0.35 * width_ratio, 2)

            text = f"{b.label} | {score:.2f}" if score is not None else b.label
            cv2.rectangle(frame, (b.x1, b.y1), (b.x2, b.y2), all_color, 2)
            cv2.putText(
                frame,
                text,
                (b.x1, max(20, b.y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                all_color,
                1,
            )
    

     

    def _draw_target_box(self, frame: np.ndarray, col_res: CollisionResult) -> None:
        if col_res.target_box is None:
            return

        b = col_res.target_box
        color = (0, 220, 0)
        if col_res.warning_level == "CAUTION":
            color = (0, 200, 255)
        elif col_res.warning_level == "CRITICAL":
            color = (0, 0, 230)

        cv2.rectangle(frame, (b.x1, b.y1), (b.x2, b.y2), color, 3)

        label = (
            f"{b.label} | {col_res.proximity_score:.2f}"
            if col_res.proximity_score is not None
            else b.label
        )
        cv2.putText(
            frame,
            label,
            (b.x1, max(25, b.y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
        )

    def _draw_telemetry_panel(
        self,
        frame: np.ndarray,
        lane_res: LaneResult,
        col_res: CollisionResult,
        fps: float,
    ) -> None:
        cv2.rectangle(frame, (15, 15), (365, 118), (20, 20, 20), -1)

        fps_text = f"FPS: {fps:.1f}"
        offset_text = (
            f"Offset: {lane_res.offset_ratio:+.2f}"
            if lane_res.offset_ratio is not None
            else "Offset: N/A"
        )
        prox_text = (
            f"Proximity: {col_res.proximity_score:.2f} [{col_res.warning_level}]"
            if col_res.proximity_score is not None
            else "Proximity: N/A"
        )

        cv2.putText(frame, fps_text, (25, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 255, 120), 2)
        cv2.putText(frame, offset_text, (25, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, prox_text, (25, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    def _draw_warnings(
        self,
        frame: np.ndarray,
        lane_res: LaneResult,
        col_res: CollisionResult,
    ) -> None:
        banner_y = 132
        warnings: list[tuple[str, tuple[int, int, int]]] = []

        if lane_res.departure_warning is not None:
            warnings.append((lane_res.departure_warning, (0, 0, 220)))

        if col_res.warning_text is not None:
            bg = (0, 180, 235) if col_res.warning_level == "CAUTION" else (0, 0, 220)
            warnings.append((col_res.warning_text, bg))

        for text, bg_color in warnings:
            cv2.rectangle(frame, (15, banner_y), (465, banner_y + 42), bg_color, -1)
            cv2.putText(
                frame,
                text,
                (25, banner_y + 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
            )
            banner_y += 52

    def render(
        self,
        frame: np.ndarray,
        lane_res: LaneResult,
        col_res: CollisionResult,
        fps: float,
        vehicle_boxes: list[VehicleBox] | None = None,
    ) -> np.ndarray:
        output = self._draw_lane_corridor(frame, lane_res)
        if vehicle_boxes:
            self._draw_all_boxes(output, vehicle_boxes, col_res)
        self._draw_target_box(output, col_res)
        self._draw_telemetry_panel(output, lane_res, col_res, fps)
        self._draw_warnings(output, lane_res, col_res)
        return output