from ultralytics import YOLO
import cv2

# Load model (auto-downloads correctly)
model = YOLO("yolov8n.pt")   # ✅ stable model

# -------- SELECT MODE --------
mode = "webcam"   # "image", "video", "webcam"

# -------- IMAGE --------
if mode == "image":
    img = cv2.imread("test.jpg")  # change path
    results = model(img)

    frame = results[0].plot()
    cv2.imshow("Image Detection", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# -------- VIDEO FILE --------
elif mode == "video":
    cap = cv2.VideoCapture("video.mp4")  # change path

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)
        frame = results[0].plot()

        cv2.imshow("Video Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# -------- WEBCAM --------
elif mode == "webcam":
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Cannot access webcam")
        exit()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)
        frame = results[0].plot()

        cv2.imshow("YOLOv8 Webcam", frame)

        # press Q to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()