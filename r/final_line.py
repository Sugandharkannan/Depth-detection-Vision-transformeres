import cv2
import torch
import numpy as np
from PIL import Image
from transformers import pipeline
from ultralytics import YOLO
import os
from itertools import combinations

# -------------------------------
# User Input: RTSP / Webcam / Video File
# -------------------------------
input_source = r"rtsp://admin:Nvr@spritle@172.16.16.29:554/Streaming/Channels/1" # 0 for webcam, or RTSP/video path
output_path = r"C:\Users\ACER\Desktop\output\output_video.mp4"
os.makedirs(os.path.dirname(output_path), exist_ok=True)

# Distance range (meters) - calibrate
min_distance_m = 0.5
max_distance_m = 5.0

# Camera parameters (approximate)
# Focal length in pixels (approximate, can calibrate)
focal_length_px = 800  # adjust based on camera

# -------------------------------
# Initialize YOLO + Depth Model
# -------------------------------
yolo_model_path = r"C:\Users\ACER\Desktop\3d\YOLO-3D\yolo11n.pt"
depth_model_name = "depth-anything/Depth-Anything-V2-Small-hf"

print("🔹 Loading models...")
yolo = YOLO(yolo_model_path)
depth_pipe = pipeline("depth-estimation", model=depth_model_name)
print("✅ Models loaded successfully")

# -------------------------------
# Initialize Video Capture
# -------------------------------
if str(input_source) == "0":
    cap = cv2.VideoCapture(0)
else:
    cap = cv2.VideoCapture(input_source)

if not cap.isOpened():
    print(f"❌ Error: Could not open video source: {input_source}")
    exit()

# Video properties
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS) if cap.get(cv2.CAP_PROP_FPS) > 0 else 20.0

# Video writer
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out_writer = cv2.VideoWriter(output_path, fourcc, fps, (width*2, height))

print("✅ Press 'q' to quit")

# -------------------------------
# Main Loop
# -------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Frame not received. Stream may have ended or RTSP connection lost.")
        break

    cam_center = (width // 2, height)

    # ---- Depth Estimation ----
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    depth_result = depth_pipe(Image.fromarray(rgb))
    depth_map = np.array(depth_result["depth"])
    depth_map = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-8)
    distance_map = min_distance_m + (max_distance_m - min_distance_m) * depth_map

    # Colorize depth map
    depth_uint8 = (depth_map * 255).astype(np.uint8)
    depth_color = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_INFERNO)
    depth_color = cv2.resize(depth_color, (width, height))

    # ---- YOLO Detection ----
    results = yolo(frame, verbose=False)[0]
    boxes = results.boxes.xyxy.cpu().numpy()
    classes = results.boxes.cls.cpu().numpy()
    names = results.names

    # Store person centers and depths
    persons = []

    for i, box in enumerate(boxes):
        cls_id = int(classes[i])
        label = names[cls_id]

        if label.lower() != "person":
            continue

        x1, y1, x2, y2 = map(int, box)
        cx, cy = int((x1 + x2)/2), int((y1 + y2)/2)

        # Nearest depth in bounding box
        obj_depth_region = distance_map[y1:y2, x1:x2]
        if obj_depth_region.size == 0:
            continue
        depth_m = np.min(obj_depth_region)

        persons.append({'center': (cx, cy), 'depth': depth_m, 'bbox': (x1, y1, x2, y2)})

        # Draw person box and distance
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{depth_m:.2f} m", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # ---- Calculate Distances Between Persons ----
    for p1, p2 in combinations(persons, 2):
        (x1, y1), d1 = p1['center'], p1['depth']
        (x2, y2), d2 = p2['center'], p2['depth']

        # Approximate 3D distance using depth + pixel distance
        avg_depth = (d1 + d2) / 2
        dx = (x2 - x1) * avg_depth / focal_length_px
        dy = (y2 - y1) * avg_depth / focal_length_px
        dz = d2 - d1
        dist_3d = np.sqrt(dx**2 + dy**2 + dz**2)

        # Draw line between persons
        cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        mid_x, mid_y = (x1+x2)//2, (y1+y2)//2
        cv2.putText(frame, f"{dist_3d:.2f} m", (mid_x, mid_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

    # ---- Display & Save Combined Frame ----
    combined = np.hstack((frame, depth_color))
    cv2.imshow("YOLO + Depth Map (Persons Distance)", combined)
    out_writer.write(combined)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out_writer.release()
cv2.destroyAllWindows()
print(f"✅ Output video saved at: {output_path}")
