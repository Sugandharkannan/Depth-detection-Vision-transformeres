import os
import cv2
import torch
import numpy as np
from PIL import Image
from ultralytics import YOLO
from transformers import pipeline

class DepthEstimator:
    """
    Depth estimation using Depth Anything v2
    """
    def __init__(self, model_name="depth-anything/Depth-Anything-V2-Small-hf", device=None):
        if device is None:
            if torch.cuda.is_available():
                device = 'cuda'
            elif hasattr(torch, 'backends') and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = 'mps'
            else:
                device = 'cpu'

        self.device = device

        if self.device == 'mps':
            os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
            self.pipe_device = 'cpu'
        else:
            self.pipe_device = self.device

        print(f"Loading Depth Anything v2 model: {model_name}")
        self.pipe = pipeline(
            task="depth-estimation",
            model=model_name,
            device=self.pipe_device
        )
        print(f"Depth model loaded successfully on {self.pipe_device}")

    def estimate_depth(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        result = self.pipe(pil_img)
        depth_map = result["depth"]

        if isinstance(depth_map, Image.Image):
            depth_map = np.array(depth_map)
        elif isinstance(depth_map, torch.Tensor):
            depth_map = depth_map.cpu().numpy()

        depth_map = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-8)
        return depth_map

    def colorize_depth(self, depth_map):
        depth_uint8 = (depth_map * 255).astype(np.uint8)
        colored = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_INFERNO)
        return colored


# ---------- Main Combined Inference ----------
if __name__ == "__main__":
    # Paths
    yolo_weights = r"C:\Users\ACER\Desktop\3d\YOLO-3D\yolo11n.pt"
    model_name = "depth-anything/Depth-Anything-V2-Small-hf"

    # Load models
    yolo_model = YOLO(yolo_weights)
    depth_estimator = DepthEstimator(model_name=model_name)

    # Initialize webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Webcam not found!")
        exit()

    print("Press 'q' to quit.")

    # Distance scaling factor (adjust experimentally)
    # Depth Anything returns normalized values (0–1). We'll assume 0–1 -> 0–10 meters
    max_distance_m = 10.0  

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # YOLO inference
        results = yolo_model(frame, verbose=False)
        boxes = results[0].boxes
        names = yolo_model.model.names

        # Depth estimation
        depth_map = depth_estimator.estimate_depth(frame)
        colorized_depth = depth_estimator.colorize_depth(depth_map)

        # Draw detections
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].int().tolist()
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = names[cls] if cls in names else "object"

            # Get center of box
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

            # Get normalized depth value at object center
            depth_val = depth_map[cy, cx]
            distance_m = depth_val * max_distance_m  # convert to meters

            # Draw bounding box and label
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} {distance_m:.2f}m", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            # Draw line from camera (bottom center) to object
            h, w, _ = frame.shape
            cam_center = (w // 2, h)
            cv2.line(frame, cam_center, (cx, cy), (255, 0, 0), 2)
            cv2.putText(frame, f"{distance_m:.2f}m", (cx + 10, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Combine YOLO + Depth view
        combined = np.hstack((frame, colorized_depth))
        cv2.imshow("YOLO (Left) | Depth Map (Right)", combined)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
