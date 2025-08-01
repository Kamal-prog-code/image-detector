import torch, numpy as np
from facenet_pytorch import MTCNN

class MtcnnDetector:
    """
    Detects human faces; if ≥ 1 face with conf ≥ conf_th, labels the image 'person',
    otherwise 'other'.  Returns both the coarse label and the raw boxes.
    """
    def __init__(self,
                 conf_th: float = 0.90,
                 device: str = ("cuda" if torch.cuda.is_available() else "cpu")):
        self.mtcnn = MTCNN(keep_all=True, device=device)
        self.conf_th = conf_th

    @torch.no_grad()
    def __call__(self, img_np: np.ndarray) -> dict:
        boxes, probs = self.mtcnn.detect(img_np)
        detections = []

        if boxes is not None and probs is not None:
            for box, p in zip(boxes, probs):
                if p is None or p < self.conf_th:
                    continue
                detections.append({
                    "x1": float(box[0]), "y1": float(box[1]),
                    "x2": float(box[2]), "y2": float(box[3]),
                    "score": float(p),
                    "label": "person"
                })
        else:
            detections.append({
                "label": "other"
            })

        return detections