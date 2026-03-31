import cv2
import dlib
import imutils
import time
import csv
import threading
import winsound
from scipy.spatial import distance as dist
from imutils import face_utils
from datetime import datetime

# --- CONFIGURATION ---
shape_predictor_path = "shape_predictor_68_face_landmarks.dat"
EYE_AR_THRESH = 0.25
MOUTH_AR_THRESH = 0.6  # Threshold for yawning
CONSEC_FRAMES = 30     # Frames for drowsiness
LOG_FILE = "driver_logs.csv"

# --- ALARM THREAD ---
def play_alarm():
    # Frequency 2500Hz, Duration 1000ms
    winsound.Beep(2500, 1000)

def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(mouth):
    # Vertical distance between inner lips
    A = dist.euclidean(mouth[13], mouth[19]) 
    B = dist.euclidean(mouth[14], mouth[18])
    C = dist.euclidean(mouth[15], mouth[17])
    # Horizontal distance
    D = dist.euclidean(mouth[12], mouth[16])
    return (A + B + C) / (3.0 * D)

# Initialize
print("[INFO] Loading Pro-Level Driver Monitor...")
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(shape_predictor_path)

(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
(mStart, mEnd) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]

vs = cv2.VideoCapture(0)
counter = 0
alarm_status = False

print("[INFO] System Active. Monitoring...")

while True:
    ret, frame = vs.read()
    frame = imutils.resize(frame, width=600)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rects = detector(gray, 0)

    for rect in rects:
        shape = predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)

        # Extract features
        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]
        mouth = shape[mStart:mEnd]

        # Calculate Ratios
        ear = (eye_aspect_ratio(leftEye) + eye_aspect_ratio(rightEye)) / 2.0
        mar = mouth_aspect_ratio(mouth)

        # Visual feedback (Pro-Look)
        cv2.drawContours(frame, [cv2.convexHull(leftEye)], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [cv2.convexHull(rightEye)], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [cv2.convexHull(mouth)], -1, (255, 255, 0), 1)

        # 1. Drowsiness Logic
        if ear < EYE_AR_THRESH:
            counter += 1
            if counter >= CONSEC_FRAMES:
                cv2.putText(frame, "!!! DROWSINESS ALERT !!!", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)
                if not alarm_status:
                    alarm_status = True
                    t = threading.Thread(target=play_alarm)
                    t.daemon = True
                    t.start()
                    # Log event
                    with open(LOG_FILE, "a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow([datetime.now(), "Drowsy"])
        else:
            counter = 0
            alarm_status = False

        # 2. Yawn Logic
        if mar > MOUTH_AR_THRESH:
            cv2.putText(frame, "YAWN DETECTED", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        # Telemetry Display
        cv2.putText(frame, f"EAR: {ear:.2f} | MAR: {mar:.2f}", (10, 380),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow("Driver Safety Monitor Pro", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

vs.release()
cv2.destroyAllWindows()
