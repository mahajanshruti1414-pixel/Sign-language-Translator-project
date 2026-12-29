
from flask import Flask, render_template, Response
import cv2
import mediapipe as mp
import joblib
import pandas as pd
import os
import time

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "sign_model.pkl")
TASK_PATH = os.path.join(BASE_DIR, "models", "hand_landmarker.task")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Train the model first!")

model = joblib.load(MODEL_PATH)

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=TASK_PATH),
    running_mode=RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5
)

CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17)
]

def generate_frames():

    cap = cv2.VideoCapture(2, cv2.CAP_DSHOW)

    if not cap.isOpened():
        cap = cv2.VideoCapture(2, cv2.CAP_MSMF)

    if not cap.isOpened():
        print("Camera not found!")
        return

    cap.set(cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    detector = HandLandmarker.create_from_options(options)
    last_timestamp = 0

    try:
        while True:

            success, frame = cap.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = time.monotonic_ns() // 1000000
            timestamp = max(timestamp, last_timestamp + 1)
            last_timestamp = timestamp

            result = detector.detect_for_video(
                mp_image, timestamp
            )

            prediction = "SHOW YOUR HAND"

            if result.hand_landmarks:

                hand = result.hand_landmarks[0]

                features = []
                points = []
                height, width, _ = frame.shape

                for p in hand:
                    features.extend([p.x, p.y, p.z])
                    points.append((
                        int(p.x * width),
                        int(p.y * height)
                    ))

                for start, end in CONNECTIONS:
                    cv2.line(frame, points[start],
                             points[end], (0,255,0), 2)

                for x, y in points:
                    cv2.circle(frame, (x,y), 5, (0,0,255), -1)

                columns = [
                    f"{axis}{i}"
                    for i in range(21)
                    for axis in ["x", "y", "z"]
                ]

                input_data = pd.DataFrame(
                    [features], columns=columns
                )

                prediction = str(model.predict(input_data)[0])

            cv2.rectangle(frame, (10,10), (430,85), (0,0,0), -1)

            cv2.putText(
                frame,
                "PREDICTION: " + prediction,
                (20,60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0,255,0),
                2
            )

            success, buffer = cv2.imencode(".jpg", frame)

            if not success:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buffer.tobytes() + b"\r\n"
            )

    finally:
        cap.release()
        detector.close()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False
    )
