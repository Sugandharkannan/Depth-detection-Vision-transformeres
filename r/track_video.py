# -------------------------------
# YOLOv11 + ByteTrack Object Tracking (Webcam, Video, RTSP)
# -------------------------------
from ultralytics import YOLO
import cv2

# -------------------------------
# Configuration
# -------------------------------
model_path = r"C:\Users\ACER\Desktop\3d\YOLO-3D\yolo11n.pt"  # YOLOv11 weights
source = r"C:\Users\ACER\Downloads\saa.mp4"
output_video = r"C:\Users\ACER\Videos\output.mp4"  # save output (optional)
device = "cpu"  # change to "cuda:0" if GPU available

# -------------------------------
# Load YOLOv11 model
# -------------------------------
model = YOLO(model_path)
print("✅ Model loaded.")

# -------------------------------
# Open video source
# -------------------------------
cap = cv2.VideoCapture(source)
if not cap.isOpened():
    print(f"❌ Error: Cannot open source {source}")
    exit()

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0 or fps is None:
    fps = 30

# Video writer
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

print("✅ Press 'q' to exit")

# -------------------------------
# Main loop
# -------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ End of video or stream")
        break

    # Run YOLOv11 tracking on the frame
    results = model.track(source=frame, persist=True, device=device, show=False)

    # Get annotated frame
    annotated_frame = results[0].plot()

    # Filter only 'person' class (class 0)
    if results[0].boxes.cls is not None:
        for box, cls_id in zip(results[0].boxes.xyxy, results[0].boxes.cls):
            if int(cls_id) != 0:
                # Draw over non-person boxes (optional)
                x1, y1, x2, y2 = map(int, box.cpu().numpy())
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0,0,0), -1)

    # Show the frame
    cv2.imshow("YOLOv11 Tracking", annotated_frame)

    # Write to output video
    out.write(annotated_frame)

    # Exit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -------------------------------
# Cleanup
# -------------------------------
cap.release()
out.release()
cv2.destroyAllWindows()
print(f"✅ Processing complete. Output saved to {output_video}")
