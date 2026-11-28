from ultralytics import YOLO
import numpy as np
from collision_estimator import VehicleBox


class VehicleDetector:
    VEHICLE_CLASS_IDS = {2, 3, 5, 7}

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf_threshold: float = 0.27,
    ) -> None:
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold

    def detect(self, frame: np.ndarray) -> list[VehicleBox]:
        results = self.model(frame, conf=self.conf_threshold, verbose=False)
        boxes: list[VehicleBox] = []

        if not results:
            return boxes

        for box in results[0].boxes:
            cls_id = int(box.cls[0].item())
            if cls_id not in self.VEHICLE_CLASS_IDS:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0].item())
            label = self.model.names.get(cls_id, "vehicle")

            boxes.append(
                VehicleBox(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    label=label,
                    confidence=conf,
                )
            )

        return boxes