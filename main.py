import cv2
import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose()

cap = cv2.VideoCapture(0)

counter = 0
stage = None

# Tune this if detection feels too strict or too loose.
# Print the ratio on screen (already done below) and watch what
# value you get standing normally vs. legs fully spread.
SPREAD_THRESHOLD = 1.7

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(frame_rgb)

    if results.pose_landmarks:
        landmarks = results.pose_landmarks.landmark

        left_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value]
        right_wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value]
        left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
        right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
        left_ankle = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value]
        right_ankle = landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value]
        left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
        right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]

        # Arms up = both wrists above both shoulders
        # (y decreases going up in image coordinates)
        arms_up = (left_wrist.y < left_shoulder.y) and (right_wrist.y < right_shoulder.y)

        # Legs apart = ankle distance clearly wider than hip distance
        ankle_dist = abs(left_ankle.x - right_ankle.x)
        hip_dist = abs(left_hip.x - right_hip.x)
        spread_ratio = ankle_dist / hip_dist if hip_dist > 0 else 0
        legs_apart = spread_ratio > SPREAD_THRESHOLD

        # Rep counting logic
        if arms_up and legs_apart:
            stage = "open"
        if not arms_up and not legs_apart and stage == "open":
            stage = "closed"
            counter += 1

        # Debug readout - helps you tune SPREAD_THRESHOLD.
        # Watch this number: note its value standing normally
        # vs. fully spread, then set the threshold in between.
        h, w, _ = frame.shape
        cv2.putText(frame, f"ratio: {spread_ratio:.2f}",
                    (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2, cv2.LINE_AA)

        # Status box
        cv2.rectangle(frame, (0, 0), (225, 73), (245, 117, 16), -1)
        cv2.putText(frame, 'REPS', (15, 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(frame, str(counter), (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, 'STAGE', (65, 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(frame, stage if stage else '-', (60, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2, cv2.LINE_AA)

        # Draw skeleton
        mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    cv2.imshow('Pose', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()