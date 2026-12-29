
import cv2
import time

# Camera index 2 was detected in your test
cap = cv2.VideoCapture(2, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Trying Media Foundation...")
    cap = cv2.VideoCapture(2, cv2.CAP_MSMF)

if not cap.isOpened():
    print("Camera not opened!")
    exit()

# Set camera video format
cap.set(cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*'MJPG'))

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

time.sleep(2)

print("Camera started!")

while True:

    ret, frame = cap.read()

    if ret and frame is not None:
        frame = cv2.resize(frame, (640, 480))

        cv2.imshow("SIGN LANGUAGE CAMERA", frame)

    else:
        print("Frame not received")

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


