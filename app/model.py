from ultralytics import YOLO
import numpy as np

class Detector:
    def __init__(self, model_path: str = 'models/best.pt', conf: float = 0.25, imgsz: int = 640):
        self.model_path = model_path
        self.conf = conf
        self.imgsz = imgsz
        self.model = None
        self.names = []
        self._load()

    def _load(self):
        self.model = YOLO(self.model_path)
        try:
            self.names = self.model.names
        except Exception:
            self.names = {}

    def predict(self, img):
        results = self.model.predict(source=img, conf=self.conf, imgsz=self.imgsz)
        r = results[0]
        out = []
        if hasattr(r, 'boxes') and r.boxes is not None:
            boxes = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            classes = r.boxes.cls.cpu().numpy().astype(int)
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = box.tolist()
                label = self.names[classes[i]] if classes[i] in self.names else str(classes[i])
                out.append({
                    'label': label,
                    'confidence': float(confs[i]),
                    'bbox': [float(x1), float(y1), float(x2), float(y2)]
                })
        return out
