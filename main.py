import time
import cv2
from collision_estimator import CollisionEstimator
from config import CONFIG
from hud_renderer import HudRenderer
from lane_detector import LaneDetector
from vehicle_detector import VehicleDetector


def run_video(source: str | int = CONFIG.video_source) -> None:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Video kaynagi acilamadi: {source}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720

    lane_detector = LaneDetector(
        canny_low=CONFIG.canny_low,
        canny_high=CONFIG.canny_high,
        roi_top_y=CONFIG.roi_top_y,
        departure_threshold=CONFIG.departure_threshold,
        smoothing_alpha=CONFIG.smoothing_alpha,
    )
    vehicle_detector = VehicleDetector(
        model_path=CONFIG.model_path,
        conf_threshold=CONFIG.conf_threshold,
    )
    collision_estimator = CollisionEstimator(
        frame_width=width,
        frame_height=height,
        caution_threshold=CONFIG.caution_threshold,
        critical_threshold=CONFIG.critical_threshold,
    )
    hud = HudRenderer(lane_fill_alpha=CONFIG.lane_fill_alpha)

    frame_idx = 0
    prev_time = time.perf_counter()
    fps = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        now = time.perf_counter()
        dt = now - prev_time
        prev_time = now
        if dt > 0:
            instant_fps = 1.0 / dt
            fps = instant_fps if fps == 0.0 else (0.85 * fps + 0.15 * instant_fps)

        lane_res = lane_detector.detect(frame)
        vehicle_boxes = vehicle_detector.detect(frame)
        col_res = collision_estimator.estimate(vehicle_boxes)

        vis = hud.render(frame, lane_res, col_res, fps, vehicle_boxes)
        cv2.imshow(CONFIG.window_title, vis)

        frame_idx += 1
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_video()