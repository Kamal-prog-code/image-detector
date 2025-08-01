from ultralytics import YOLO
import numpy as np

class YoloDetector:
    def __init__(self, weights="yolov8n.pt", device=None):
        self.model = YOLO(weights)
        if device:
            self.model.to(device)

    def __call__(self, img_np: np.ndarray):
        res = self.model.predict(img_np, verbose=True, conf=0.4)[0]
        label_idx = int(res.boxes.cls[0])
        
        return [
            {"x1": float(b[0]), "y1": float(b[1]),
                "x2": float(b[2]), "y2": float(b[3]),
                "score": float(s),
                "label": self.model.model.names[label_idx]
                }
            for b, s in zip(res.boxes.xyxy.cpu(), res.boxes.conf.cpu())
        ]
