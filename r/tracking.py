from ultralytics import YOLO
import cv2
import numpy as np

# ---------------------------
# Configuration
# ---------------------------
model_path = r"C:\Users\ACER\Desktop\3d\YOLO-3D\yolo11n.pt"  # YOLOv11 weights
input_video = r"C:\Users\ACER\Videos\asm.mp4"
output_video = r"C:\Users\ACER\Videos\asm_output.mp4"
device = "cpu"  # use "cuda:0" if GPU available

# Tracking and visualization
cube_color = (0, 255, 0)
cube_thickness = 2
cube_depth = 50  # pseudo-3D cube depth in pixels

# ---------------------------
# Load YOLOv11 model
# ---------------------------
print("Loading YOLOv11 model...")
model = YOLO(model_path)
model.fuse()
print("Model loaded.")

# ---------------------------
# Helper: draw 3D cube & center
# ---------------------------
def draw_3d_cube(frame, bbox, depth=cube_depth, color=cube_color, thickness=cube_thickness):
    x1, y1, x2, y2 = map(int, bbox)
    
    # Base rectangle
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    
    # Cube corners
    pts_front = np.array([
        [x1, y1],
        [x2, y1],
        [x2, y2],
        [x1, y2]
    ])
    pts_back = pts_front - np.array([depth, depth])
    
    # Draw cube edges
    for i in range(4):
        cv2.line(frame, tuple(pts_front[i]), tuple(pts_back[i]), color, thickness)
    for i in range(4):
        cv2.line(frame, tuple(pts_back[i]), tuple(pts_back[(i+1)%4]), color, thickness)
    
    # Draw object center
    center_x = int((x1 + x2) / 2)
    center_y = int((y1 + y2) / 2)
    cv2.circle(frame, (center_x, center_y), 5, (0,0,255), -1)
    cv2.putText(frame, f"Center: ({center_x},{center_y})", 
                (center_x+5, center_y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

# ---------------------------
# Open video
# ---------------------------
cap = cv2.VideoCapture(input_video)
if not cap.isOpened():
    print(f"Error: Cannot open video {input_video}")
    exit()

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

print("Starting video inference...")

# ---------------------------
# Main loop
# ---------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # YOLOv11 inference with tracking
    results = model.track(frame, device=device)[0]  # tracking results

    # Filter for person class only (class 0 is usually 'person')
    for det, cls_id in zip(results.boxes.xyxy, results.boxes.cls):
        if int(cls_id) != 0:
            continue  # skip non-person
        draw_3d_cube(frame, det.cpu().numpy())
    
    # Write to output video
    out.write(frame)
    
    # Display frame
    cv2.imshow("YOLOv11 Person Tracking", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
out.release()
cv2.destroyAllWindows()
print(f"Inference complete. Output saved to {output_video}")
