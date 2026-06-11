import cv2
import mediapipe as mp
import numpy as np
import math
import imutils
import requests

# ----------------- Configuration -----------------
url = "http://192.168.1.8:8080/shot.jpg"  # Your Android camera URL
width, height = 1000, 1800  # Resize frame for consistent processing
# -------------------------------------------------

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

def calculate_angle(a, b, c):
    """Calculate angle between three points (in degrees)."""
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = abs(radians * 180.0 / np.pi)
    if angle > 180.0:
        angle = 360 - angle
    return angle

with mp_pose.Pose(min_detection_confidence=0.7, min_tracking_confidence=0.7) as pose:
    while True:
        # ----------------- Get frame from Android camera -----------------
        try:
            img_resp = requests.get(url, timeout=1)
            img_arr = np.array(bytearray(img_resp.content), dtype=np.uint8)
            frame = cv2.imdecode(img_arr, -1)
            frame = imutils.resize(frame, width=width, height=height)
        except Exception as e:
            print("Error fetching frame:", e)
            continue

        # ----------------- MediaPipe processing -----------------
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if results.pose_landmarks:
            h, w, _ = frame.shape
            lm = results.pose_landmarks.landmark

            # Right-side landmarks (assuming side view)
            shoulder = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER]
            ear = lm[mp_pose.PoseLandmark.RIGHT_EAR]

            if shoulder.visibility > 0.5 and ear.visibility > 0.5:
                shoulder_px = (int(shoulder.x * w), int(shoulder.y * h))
                ear_px = (int(ear.x * w), int(ear.y * h))
                vertical_ref_px = (shoulder_px[0], shoulder_px[1] + 100)  # vertical reference

                # Neck angle
                neck_angle = calculate_angle(ear_px, shoulder_px, vertical_ref_px)

                if neck_angle > 160:
                    status = "✅ Good posture"
                else:
                    status = "⚠️ Slouch detected!"

                print(f"Neck angle: {neck_angle:.2f} → {status}")

                # Draw on frame
                cv2.circle(image, ear_px, 6, (0,0,255), -1)
                cv2.circle(image, shoulder_px, 6, (0,255,0), -1)
                cv2.line(image, ear_px, shoulder_px, (255,255,0), 2)
                cv2.line(image, shoulder_px, vertical_ref_px, (255,255,0), 2)
                cv2.putText(image, f"{status} ({int(neck_angle)}°)", (50,50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

            else:
                print("⚠️ Shoulder or ear not visible")

            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        # Show frame
        cv2.imshow("Side-view Neck Posture Tracker (IP Cam)", image)

        if cv2.waitKey(1) & 0xFF == 27:  # Esc key
            break

cv2.destroyAllWindows()
