import cv2 # Pastikan OpenCV sudah terinstall: pip install opencv-python
from ultralytics import YOLO # Pastikan ultralytics sudah terinstall: pip install ultralytics

# Load model YOLO
model = YOLO("yolov8n.pt") # Model kecil untuk deteksi cepat

# Webcam laptop
cap = cv2.VideoCapture(0)

# Posisi garis batas
line_x = 350

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Resize agar ringan
    frame = cv2.resize(frame, (800, 600))

    # Deteksi objek
    results = model(frame)

    danger = False

    for r in results:
        boxes = r.boxes

        for box in boxes:
            cls = int(box.cls[0])

            # Class 0 = person
            if cls == 0:

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Titik tengah manusia
                center_x = int((x1 + x2) / 2)

                # Gambar kotak
                cv2.rectangle(frame, (x1, y1), (x2, y2),
                              (0, 255, 0), 2)

                cv2.putText(frame, "Person",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2)

                # Jika melewati garis
                if center_x > line_x:
                    danger = True

    # Area aman (hijau)
    cv2.rectangle(frame, (0, 0), (line_x, 600),
                  (0, 255, 0), 2)

    # Area bahaya (merah)
    cv2.rectangle(frame, (line_x, 0), (800, 600),
                  (0, 0, 255), 2)

    # Garis pembatas
    cv2.line(frame, (line_x, 0),
             (line_x, 600),
             (0, 255, 255), 3)

    cv2.putText(frame,
                "SAFE AREA",
                (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                3)

    cv2.putText(frame,
                "DANGER AREA",
                (500, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                3)

    # Jika ada orang masuk area bahaya
    if danger:
        cv2.putText(frame,
                    "WARNING! MACHINE STOP",
                    (180, 300),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    4)

        print("MESIN STOP")

    cv2.imshow("AI Safety Monitoring", frame)

    key = cv2.waitKey(1)

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()