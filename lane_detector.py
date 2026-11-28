from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class LaneResult:  # data type
    left_line: tuple[int, int, int, int] | None
    right_line: tuple[int, int, int, int] | None
    lane_center_x: float | None
    offset_ratio: float | None
    departure_warning: str | None


class LaneDetector:
    def __init__(
        self,
        canny_low: int = 50,
        canny_high: int = 150,
        roi_top_y: float = 0.62,
        departure_threshold: float = 0.25,
        smoothing_alpha: float = 0.7, #70% weight on the new measurement, 30% on the historical value
    ) -> None:
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.roi_top_y = roi_top_y
        self.departure_threshold = departure_threshold
        self.smoothing_alpha = smoothing_alpha

        self._prev_left: tuple[float, float] | None = None
        self._prev_right: tuple[float, float] | None = None

    def _region_of_interest(self, edges: np.ndarray) -> np.ndarray:
        height, width = edges.shape
        mask = np.zeros_like(edges)

        polygon = np.array([[
            (int(width * 0.12), height),
            (int(width * 0.44), int(height * self.roi_top_y)),
            (int(width * 0.56), int(height * self.roi_top_y)),
            (int(width * 0.90), height),
        ]], dtype=np.int32)

        cv2.fillPoly(mask, polygon, 255)
        return cv2.bitwise_and(edges, mask)

    def _smooth_params(
        self,
        current: tuple[float, float] | None,
        previous: tuple[float, float] | None,
    ) -> tuple[float, float] | None:
        if current is None:
            return previous
        if previous is None:
            return current

        a = self.smoothing_alpha
        slope = float(a * current[0] + (1 - a) * previous[0])
        intercept = float(a * current[1] + (1 - a) * previous[1])
        return (slope, intercept)

    def _params_to_line(
        self,
        params: tuple[float, float] | None,
        height: int,
    ) -> tuple[int, int, int, int] | None:
        if params is None:
            return None

        slope, intercept = params
        if abs(slope) < 1e-3:
            return None

        y_bottom = height
        y_top = int(height * 0.63)

        x_bottom = int((y_bottom - intercept) / slope)
        x_top = int((y_top - intercept) / slope)
        return (x_bottom, y_bottom, x_top, y_top)

    def detect(self, frame: np.ndarray) -> LaneResult:
        height, width, _ = frame.shape

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) #single-channel grayscale
        blur = cv2.GaussianBlur(gray, (5, 5), 0) #asphalt texture smoothing
        edges = cv2.Canny(blur, self.canny_low, self.canny_high)
        cropped = self._region_of_interest(edges) #image coordinates

        lines = cv2.HoughLinesP(
            cropped,
            rho=1,
            theta=np.pi / 180,
            threshold=40,
            minLineLength=40,
            maxLineGap=100,
        )

        left_candidates = []
        right_candidates = []

        if lines is not None:
            pts = np.asarray(lines).reshape(-1, 4)
            for x1, y1, x2, y2 in pts:
                if x2 == x1:
                    continue
                slope = (y2 - y1) / (x2 - x1)
                intercept = y1 - slope * x1

                if slope < -0.5 and x1 < width * 0.45 and x2 < width * 0.45:
                    left_candidates.append((slope, intercept))
                elif slope > 0.5 and x1 > width * 0.55 and x2 > width * 0.55:
                    right_candidates.append((slope, intercept))

        raw_left = tuple(np.mean(left_candidates, axis=0)) if left_candidates else None
        raw_right = tuple(np.mean(right_candidates, axis=0)) if right_candidates else None

        self._prev_left = self._smooth_params(raw_left, self._prev_left)
        self._prev_right = self._smooth_params(raw_right, self._prev_right)

        left_line = self._params_to_line(self._prev_left, height)
        right_line = self._params_to_line(self._prev_right, height)

        lane_center_x: float | None = None
        offset_ratio: float | None = None
        departure_warning: str | None = None

        if left_line is not None and right_line is not None:
            left_bottom_x = left_line[0]
            right_bottom_x = right_line[0]
            lane_width = right_bottom_x - left_bottom_x

            if lane_width > 0:
                lane_center_x = (left_bottom_x + right_bottom_x) / 2.0
                vehicle_center_x = width / 2.0
                offset_ratio = (vehicle_center_x - lane_center_x) / (lane_width / 2.0)

                if offset_ratio > self.departure_threshold:
                    departure_warning = "SOLA SAPMA UYARISI"
                elif offset_ratio < -self.departure_threshold:
                    departure_warning = "SAGA SAPMA UYARISI"

        return LaneResult(
            left_line=left_line,
            right_line=right_line,
            lane_center_x=lane_center_x,
            offset_ratio=offset_ratio,
            departure_warning=departure_warning,
        )