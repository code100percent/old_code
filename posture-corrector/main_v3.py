import cv2
import mediapipe as mp
import numpy as np
import math
import requests
import imutils

url = "http://192.168.1.8:8080/shot.jpg"

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

def calculate_forward_angle(a, b):
    """Angle between vector a->b and vertical axis (y-axis) in degrees."""
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    angle = abs(math.degrees(math.atan2(dx, dy)))
    return angle

with mp_pose.Pose(min_detection_confidence=0.7, min_tracking_confidence=0.7) as pose:
    while True:
        try:
            img_resp = requests.get(url, timeout=1)
            img_arr = np.array(bytearray(img_resp.content), dtype=np.uint8)
            frame = cv2.imdecode(img_arr, -1)
            frame = imutils.resize(frame, width=1000, height=800)
        except:
            continue

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if results.pose_landmarks:
            h, w, _ = frame.shape
            lm = results.pose_landmarks.landmark

            shoulder = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER]
            ear = lm[mp_pose.PoseLandmark.RIGHT_EAR]

            if shoulder.visibility > 0.5 and ear.visibility > 0.5:
                shoulder_px = (int(shoulder.x * w), int(shoulder.y * h))
                ear_px = (int(ear.x * w), int(ear.y * h))

                neck_forward_angle = calculate_forward_angle(ear_px, shoulder_px)

                if neck_forward_angle < 25:  # upright threshold
                    status = "✅ Good posture"
                else:
                    status = "⚠️ Slouch detected!"

                print(f"Neck forward angle: {neck_forward_angle:.2f}° → {status}")

                cv2.circle(image, ear_px, 6, (0,0,255), -1)
                cv2.circle(image, shoulder_px, 6, (0,255,0), -1)
                cv2.line(image, ear_px, shoulder_px, (255,255,0), 2)
                cv2.putText(image, f"{status} ({int(neck_forward_angle)}°)", (50,50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

            else:
                print("⚠️ Shoulder or ear not visible")

            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        cv2.imshow("Side-view Neck Posture Tracker", image)

        if cv2.waitKey(1) & 0xFF == 27:
            break

cv2.destroyAllWindows()
