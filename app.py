from ultralytics import YOLO
import cv2

# Load YOLO model
model = YOLO("yolov8n.pt")

# Open webcam
camera = cv2.VideoCapture(0)

while True:

    # Read webcam frame
    success, frame = camera.read()

    # If webcam fails
    if not success:
        break

    # Detect objects
    results = model(frame)

    # Draw detections
    annotated_frame = results[0].plot()

    # Show webcam
    cv2.imshow(
        "AI Object Detection",
        annotated_frame
    )

    # Quit on Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release webcam
camera.release()

# Close windows
cv2.destroyAllWindows()