import cv2
import numpy as np
from ultralytics import YOLO

class ObjectDetector:
    def __init__(self, model_name='yolov8n.pt'):
        self.model = YOLO(model_name)
        
    def detect(self, image):
        """Run detection and return bboxes in format: [x1, y1, x2, y2, confidence, class]"""
        results = self.model(image)
        detections = []
        
        for result in results:
            if result.boxes is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy()
                
                for box, conf, cls in zip(boxes, confs, classes):
                    detections.append([*box, conf, cls])
        
        return detections
    
    def calculate_f1_score(self, det1, det2, iou_threshold=0.5):
        """Calculate F1 score between two detection sets"""
        if len(det1) == 0 and len(det2) == 0:
            return 1.0
        if len(det1) == 0 or len(det2) == 0:
            return 0.0
            
        # Simple matching based on IoU and same class
        matches = 0
        for d1 in det1:
            for d2 in det2:
                if d1[5] == d2[5]:  # Same class
                    iou = self.calculate_iou(d1[:4], d2[:4])
                    if iou > iou_threshold:
                        matches += 1
                        break
        
        precision = matches / len(det1) if len(det1) > 0 else 0
        recall = matches / len(det2) if len(det2) > 0 else 0
        
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)
    
    def calculate_iou(self, box1, box2):
        """Calculate Intersection over Union"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0
