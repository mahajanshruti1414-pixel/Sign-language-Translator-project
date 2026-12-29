
import cv2
import mediapipe as mp
import time
import os

# Model file
MODEL_PATH = os.path.join("models", "hand_landmarker.task")

if not os.path.exists(MODEL_PATH):
    print("ERROR: hand_landmarker.task not found!")
    exit()

# MediaPipe Tasks API
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

# Hand connections (21 landmarks)
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

# Configure hand detector
options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

detector = HandLandmarker.create_from_options(options)

# Open laptop camera
cap = cv2.VideoCapture(2, cv2.CAP_DSHOW)

if not cap.isOpened():
    cap = cv2.VideoCapture(2, cv2.CAP_MSMF)

if not cap.isOpened():
    print("Camera not found!")
    detector.close()
    exit()

cap.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*'MJPG')
)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Hand Detection Started!")

last_timestamp = 0

while True:

    success, frame = cap.read()

    if not success:
        print("Camera frame error!")
        break

    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(
        frame, cv2.COLOR_BGR2RGB
    )

    # Convert frame to MediaPipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # Video timestamp in milliseconds
    timestamp = time.monotonic_ns() // 1000000
    timestamp = max(timestamp, last_timestamp + 1)
    last_timestamp = timestamp

    # Detect hands
    result = detector.detect_for_video(
        mp_image, timestamp
    )

    if result.hand_landmarks:

        for hand in result.hand_landmarks:

            height, width, _ = frame.shape
            points = []

            # Get 21 landmark coordinates
            for landmark in hand:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                points.append((x, y))

            # Draw connections
            for start, end in CONNECTIONS:

                cv2.line(
                    frame,
                    points[start],
                    points[end],
                    (0, 255, 0),
                    3
                )

            # Draw landmark points
            for x, y in points:

                cv2.circle(
                    frame,
                    (x, y),
                    5,
                    (0, 0, 255),
                    -1
                )

        cv2.putText(
            frame,
            "HAND DETECTED",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    else:

        cv2.putText(
            frame,
            "SHOW YOUR HAND",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    cv2.imshow(
        "SIGN LANGUAGE TRANSLATOR",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
detector.close()
cv2.destroyAllWindows()


