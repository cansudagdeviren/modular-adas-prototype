from dataclasses import dataclass


@dataclass(frozen=True)
class AppConfig:
    video_source: str | int = "video.mp4"
    window_title: str = "ADAS Prototype - Real Road Video"

    # Lane detection parameters
    canny_low: int = 50
    canny_high: int = 150
    roi_top_y: float = 0.55
    departure_threshold: float = 0.22
    smoothing_alpha: float = 0.6

    # Vehicle detection parameters
    model_path: str = "yolov8n.pt"
    conf_threshold: float = 0.40

    # Collision / proximity estimation parameters
    caution_threshold: float = 0.55
    critical_threshold: float = 0.75

    # HUD rendering parameters
    lane_fill_alpha: float = 0.22

CONFIG = AppConfig()


