
import cv2
import mediapipe as mp
import csv
import os
import time

# Dataset folder
os.makedirs("dataset", exist_ok=True)

CSV_FILE = "dataset/hand_landmarks.csv"
MODEL_PATH = os.path.join("models", "hand_landmarker.task")

# MediaPipe setup
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5
)

detector = HandLandmarker.create_from_options(options)

# CSV setup
file_exists = os.path.exists(CSV_FILE)

file = open(CSV_FILE, "a", newline="")
writer = csv.writer(file)

if not file_exists or os.path.getsize(CSV_FILE) == 0:
    header = ["label"]

    for i in range(21):
        header.extend([f"x{i}", f"y{i}", f"z{i}"])

    writer.writerow(header)

# Camera setup
cap = cv2.VideoCapture(2, cv2.CAP_DSHOW)

if not cap.isOpened():
    cap = cv2.VideoCapture(2, cv2.CAP_MSMF)

if not cap.isOpened():
    print("Camera not found!")
    file.close()
    detector.close()
    exit()

cap.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*"MJPG")
)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

last_timestamp = 0
message = "Show hand and press A-Z to save"

print("DATASET COLLECTION STARTED")
print("Show a sign and press its alphabet key.")
print("Press Q to exit.")

while True:

    success, frame = cap.read()

    if not success:
        print("Camera error!")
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

    if result.hand_landmarks:

        hand = result.hand_landmarks[0]

        h, w, _ = frame.shape

        points = []

        for landmark in hand:
            x = int(landmark.x * w)
            y = int(landmark.y * h)

            points.append((x, y))

        # Draw landmarks
        for start, end in [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19),
            (19, 20), (0, 17)
        ]:
            cv2.line(
                frame, points[start], points[end],
                (0, 255, 0), 2
            )

        for x, y in points:
            cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)

        cv2.putText(
            frame, "HAND DETECTED",
            (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 0), 2
        )

    else:
        hand = None

        cv2.putText(
            frame, "SHOW YOUR HAND",
            (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 0, 255), 2
        )

    cv2.putText(
        frame, message,
        (20, 80), cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (255, 255, 0), 2
    )

    cv2.imshow("SIGN LANGUAGE DATA COLLECTION", frame)


    cv2.imshow("SIGN LANGUAGE DATA COLLECTION", frame)

    key = cv2.waitKey(1) & 0xFF

    # Press Q to quit
    if key == ord("q"):
        break

    # Press A-Z to save samples
    if key in range(ord("a"), ord("z")+1):

        if hand is not None:

            label = chr(key).upper()
            row = [label]

            for landmark in hand:
                row.extend([
                    landmark.x,
                    landmark.y,
                    landmark.z
                ])

            writer.writerow(row)
            file.flush()

            print("Saved sample:", label)

        else:
            print("Hand not detected!")


cap.release()
file.close()
detector.close()
cv2.destroyAllWindows()

print("Dataset collection completed!")
