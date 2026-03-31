from scipy.spatial import distance as dist
from imutils import face_utils
import imutils
import dlib
import cv2
import winsound

frequency = 2500
duration = 1000

def eyeAspectRatio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

count = 0

# ---------- ADAPTIVE THRESHOLD PARAMETERS ----------
baseline_ear = None            # Personal EAR baseline
baseline_frames = 30           # First 30 frames used for calibration
baseline_list = []             # EAR values collected for baseline
# ---------------------------------------------------

earThresh = 0.3                # Will be updated after calibration
earFrames = 15                 # Consecutive frames threshold
predictor = dlib.shape_predictor("C:/Users/renuk/OneDrive/Desktop/Drowsiness detection project/shape_predictor_68_face_landmarks.dat")

cam = cv2.VideoCapture(0)
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("C:/Users/renuk/OneDrive/Desktop/Drowsiness detection project/shape_predictor_68_face_landmarks.dat")

(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

while True:
    _, frame = cam.read()
    frame = imutils.resize(frame, width=500)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    rects = detector(gray, 0)

    for rect in rects:
        shape = predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)

        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]

        leftEAR = eyeAspectRatio(leftEye)
        rightEAR = eyeAspectRatio(rightEye)
        ear = (leftEAR + rightEAR) / 2.0

        # ---------------- ADAPTIVE EAR CALIBRATION -----------------
        if baseline_ear is None and len(baseline_list) < baseline_frames:
            baseline_list.append(ear)
            cv2.putText(frame, "Calibrating... Keep eyes open", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.imshow("Frame", frame)
            continue

        if baseline_ear is None:
            baseline_ear = sum(baseline_list) / len(baseline_list)
            earThresh = baseline_ear * 0.70     # Personalized threshold
        # ------------------------------------------------------------

        # ---------------- DROWSINESS PERCENTAGE ---------------------
        drowsy_percentage = (count / earFrames) * 100
        if drowsy_percentage > 100:
            drowsy_percentage = 100

        # COLOR METER
        if drowsy_percentage < 40:
            color = (0, 255, 0)        # Green
        elif drowsy_percentage < 70:
            color = (0, 255, 255)      # Yellow
        else:
            color = (0, 0, 255)        # Red

        # SHOW PERCENTAGE TEXT
        cv2.putText(frame, f"Drowsiness: {drowsy_percentage:.2f}%", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # PROGRESS BAR BG
        cv2.rectangle(frame, (10, 50), (210, 75), (50, 50, 50), -1)

        # PROGRESS BAR FILL
        bar_width = int((drowsy_percentage / 100) * 200)
        cv2.rectangle(frame, (10, 50), (10 + bar_width, 75), color, -1)
        # ------------------------------------------------------------

        # EYE CONTOURS
        leftEyeHull = cv2.convexHull(leftEye)
        rightEyeHull = cv2.convexHull(rightEye)
        cv2.drawContours(frame, [leftEyeHull], -1, (0, 0, 255), 1)
        cv2.drawContours(frame, [rightEyeHull], -1, (0, 0, 255), 1)

        # ---------------- DROWSINESS LOGIC --------------------------
        if ear < earThresh:
            count += 1

            if count >= earFrames:
                cv2.putText(frame, "DROWSINESS DETECTED!", (10, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

                winsound.Beep(frequency, duration * 2)  

        else:
            count = 0
        # ------------------------------------------------------------

    cv2.imshow("Frame", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()
