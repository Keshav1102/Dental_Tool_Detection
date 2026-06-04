# from ultralytics import YOLO
# import cv2
# import numpy as np

# class YOLOModel:
#     def __init__(self, model_path: str):
#         self.model = YOLO(model_path)
#         self.names = self.model.names

#     def predict(self, image: np.ndarray, conf_threshold=0.25, iou_threshold=0.45):
#         results = self.model(image, conf=conf_threshold, iou=iou_threshold, verbose=False)
#         detections = []
#         for r in results:
#             if r.boxes is not None:
#                 for box in r.boxes:
#                     detections.append({
#                         "bbox": box.xyxy[0].tolist(),        # [x1, y1, x2, y2]
#                         "confidence": float(box.conf[0]),
#                         "class_id": int(box.cls[0]),
#                         "class_name": self.names[int(box.cls[0])]
#                     })
#         return detections



# inference.py
import torch
import torch.serialization
# Add the YOLO DetectionModel class to the safe globals list
# This tells PyTorch it's safe to load this specific class
from ultralytics.nn.tasks import DetectionModel as YOLODetectionModel

torch.serialization.add_safe_globals([YOLODetectionModel])

# Now your existing imports
from ultralytics import YOLO
import cv2
import numpy as np

class YOLOModel:
    def __init__(self, model_path: str):
        # This internal torch.load will now succeed
        self.model = YOLO(model_path)
        self.names = self.model.names
        if torch.cuda.is_available():
            self.model.to('cuda')
            print(f"✅ Model moved to GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("⚠️ GPU not available, using CPU.")

    def predict(self, image: np.ndarray, conf_threshold=0.25, iou_threshold=0.45):
        results = self.model(image, conf=conf_threshold, iou=iou_threshold, verbose=False)
        detections = []
        for r in results:
            if r.boxes is not None:
                for box in r.boxes:
                    detections.append({
                        "bbox": box.xyxy[0].tolist(),        # [x1, y1, x2, y2]
                        "confidence": float(box.conf[0]),
                        "class_id": int(box.cls[0]),
                        "class_name": self.names[int(box.cls[0])]
                    })
        return detections

# from ultralytics import YOLO
# import torch
# from ultralytics.nn.tasks import DetectionModel

# torch.serialization.add_safe_globals([DetectionModel])

# class YOLOModel:
#     def __init__(self, model_path: str):
#         self.model = YOLO(model_path)
#         self.names = self.model.names

#     def predict(self, image, conf_threshold=0.25, iou_threshold=0.45):
#         results = self.model(image, conf=conf_threshold, iou=iou_threshold, verbose=False)
#         detections = []
#         for r in results:
#             if r.boxes is not None:
#                 for box in r.boxes:
#                     detections.append({
#                         "bbox": box.xyxy[0].tolist(),
#                         "confidence": float(box.conf[0]),
#                         "class_id": int(box.cls[0]),
#                         "class_name": self.names[int(box.cls[0])]
#                     })
#         return detections