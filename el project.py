from ultralytics import YOLO
import cv2

# 1. Load the model (The Brain)
# We use the 'Nano' model because it's the fastest for webcams
model = YOLO("yolo11n.pt") 

# 2. Access the Webcam
cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # 3. Predict & Identify
    # This identifies the objects and their locations
    results = model(frame, stream=True)

    # 4. Display the results
    for r in results:
        # This draws the boxes and the object names (e.g., "Person", "Cell Phone")
        annotated_frame = r.plot()

    cv2.imshow("YOLO Object Detection", annotated_frame)

    # Press 'q' to stop the program
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()