import cv2
import mediapipe as mp
import numpy as np
import math

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

def calculate_angle(a, b, c):
    """Calculate angle between three points (in degrees)."""
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = math.atan2(c[1]-b[1], c[0]-b[0]) - math.atan2(a[1]-b[1], a[0]-b[0])
    angle = abs(radians * 180.0 / math.pi)
    if angle > 180.0:
        angle = 360 - angle
    return angle

cap = cv2.VideoCapture(0)

with mp_pose.Pose(min_detection_confidence=0.7, min_tracking_confidence=0.7) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if results.pose_landmarks:
            h, w, _ = frame.shape
            lm = results.pose_landmarks.landmark

            # Use right side landmarks
            shoulder = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER]
            ear = lm[mp_pose.PoseLandmark.RIGHT_EAR]

            # Only proceed if visible
            if shoulder.visibility > 0.5 and ear.visibility > 0.5:
                shoulder_px = (int(shoulder.x * w), int(shoulder.y * h))
                ear_px = (int(ear.x * w), int(ear.y * h))

                # Use a vertical reference point below shoulder
                vertical_ref_px = (shoulder_px[0], shoulder_px[1] + 100)

                # Neck angle: ear → shoulder → vertical down
                neck_angle = calculate_angle(ear_px, shoulder_px, vertical_ref_px)

                # Determine posture
                if neck_angle > 160:  # Upright
                    status = "✅ Good posture"
                else:
                    status = "⚠️ Slouch detected!"

                # Draw points and lines
                cv2.circle(image, ear_px, 6, (0,0,255), -1)
                cv2.circle(image, shoulder_px, 6, (0,255,0), -1)
                cv2.line(image, ear_px, shoulder_px, (255,255,0), 2)
                cv2.line(image, shoulder_px, vertical_ref_px, (255,255,0), 2)

                # Show angle on frame
                cv2.putText(image, f"Neck angle: {int(neck_angle)}", (50,50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

                # Print in terminal
                print(f"Neck angle: {neck_angle:.2f} → {status}")

            else:
                print("⚠️ Shoulder or ear not visible")

            # Draw full skeleton
            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        cv2.imshow("Side-view Neck Posture Tracker", image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
