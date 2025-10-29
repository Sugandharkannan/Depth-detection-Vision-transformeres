from ultralytics import YOLO
import cv2
import numpy as np

# ---------------------------
# Configuration
# ---------------------------
model_path = r"C:\Users\ACER\Desktop\3d\YOLO-3D\yolo11n.pt"
device = "cpu"  # use 'cpu' or 'cuda:0' if GPU available

cube_color = (0, 255, 0)
cube_thickness = 2
cube_depth = 50  # approximate depth for 3D cube in pixels

# ---------------------------
# Load YOLOv11 model
# ---------------------------
print("Loading YOLOv11 model...")
model = YOLO(model_path)
model.fuse()
print("Model loaded.")

# ---------------------------
# Helper function: draw 3D cube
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
# Open webcam
# ---------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Cannot open webcam")
    exit()

print("Starting webcam feed... Press 'q' to quit.")

# ---------------------------
# Main loop
# ---------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # YOLOv11 inference
    results = model(frame, device=device)[0]  # results[0] contains detections
    
    for det in results.boxes.xyxy:  # x1, y1, x2, y2
        draw_3d_cube(frame, det.cpu().numpy())
    
    # Show frame
    cv2.imshow("YOLOv11 3D Cube Detection", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("Program ended.")
