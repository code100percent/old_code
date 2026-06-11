import cv2
import mediapipe as mp
import numpy as np
import math

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

def calculate_angle(a, b, c):
    """Returns the angle between three points"""
    a = np.array(a)  # First point
    b = np.array(b)  # Middle point
    c = np.array(c)  # Last point
    
    radians = math.atan2(c[1]-b[1], c[0]-b[0]) - math.atan2(a[1]-b[1], a[0]-b[0])
    angle = abs(radians*180.0/math.pi)
    
    if angle > 180.0:
        angle = 360 - angle
    return angle

cap = cv2.VideoCapture(0)

with mp_pose.Pose(min_detection_confidence=0.7, min_tracking_confidence=0.7) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convert BGR to RGB
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = pose.process(image)

        # Back to BGR
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark

            # Extract needed points
            nose = [landmarks[mp_pose.PoseLandmark.NOSE.value].x,
                    landmarks[mp_pose.PoseLandmark.NOSE.value].y]
            left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                             landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
            right_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,
                              landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
            left_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x,
                        landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
            right_hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x,
                         landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]

            h, w, _ = image.shape
            def to_pixel(coord): return int(coord[0] * w), int(coord[1] * h)

            # Convert to pixel coordinates
            nose_px = to_pixel(nose)
            l_shoulder_px = to_pixel(left_shoulder)
            r_shoulder_px = to_pixel(right_shoulder)
            l_hip_px = to_pixel(left_hip)
            r_hip_px = to_pixel(right_hip)

            # Draw keypoints
            cv2.circle(image, nose_px, 8, (0, 0, 255), -1)
            cv2.circle(image, l_shoulder_px, 8, (0, 255, 0), -1)
            cv2.circle(image, r_shoulder_px, 8, (0, 255, 0), -1)
            cv2.circle(image, l_hip_px, 8, (255, 0, 0), -1)
            cv2.circle(image, r_hip_px, 8, (255, 0, 0), -1)

            # Draw lines
            cv2.line(image, l_shoulder_px, r_shoulder_px, (0, 255, 255), 3)
            cv2.line(image, l_hip_px, r_hip_px, (255, 255, 0), 3)

            # Calculate angles
            shoulder_angle = calculate_angle(l_hip_px, l_shoulder_px, nose_px)
            print(f"Shoulder-Nose angle (Left): {shoulder_angle:.2f}")

            # Show angle on frame
            cv2.putText(image, f"Angle: {int(shoulder_angle)} deg",
                        (l_shoulder_px[0]-50, l_shoulder_px[1]-20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Draw all landmarks for full skeleton
            mp_drawing.draw_landmarks(
                image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        cv2.imshow('Posture Tracker', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
