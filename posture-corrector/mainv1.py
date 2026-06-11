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

with mp_pose.Pose(min_detection_confidence=0.7,
                  min_tracking_confidence=0.7) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Convert BGR to RGB
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image)

        # Back to BGR for display
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if results.pose_landmarks:
            h, w, _ = frame.shape
            lm = results.pose_landmarks.landmark

            # Use right-side landmarks (assuming camera sees right profile)
            ear = (int(lm[mp_pose.PoseLandmark.RIGHT_EAR].x * w),
                   int(lm[mp_pose.PoseLandmark.RIGHT_EAR].y * h))
            shoulder = (int(lm[mp_pose.PoseLandmark.RIGHT_SHOULDER].x * w),
                        int(lm[mp_pose.PoseLandmark.RIGHT_SHOULDER].y * h))
            hip = (int(lm[mp_pose.PoseLandmark.RIGHT_HIP].x * w),
                   int(lm[mp_pose.PoseLandmark.RIGHT_HIP].y * h))

            # Neck angle (shoulder is the vertex)
            neck_angle = calculate_angle(ear, shoulder, hip)
            print(f"Neck angle (side view): {neck_angle:.2f}")

            # Draw points & lines
            cv2.circle(image, ear, 6, (0, 0, 255), -1)
            cv2.circle(image, shoulder, 6, (0, 255, 0), -1)
            cv2.circle(image, hip, 6, (255, 0, 0), -1)

            cv2.line(image, ear, shoulder, (0, 255, 255), 2)
            cv2.line(image, shoulder, hip, (0, 255, 255), 2)

            # Show angle
            cv2.putText(image, f"Neck: {int(neck_angle)} deg",
                        (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            # Draw skeleton
            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        cv2.imshow("Side-view Neck Angle Tracker", image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
