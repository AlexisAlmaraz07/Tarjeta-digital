import cv2
import mediapipe as mp
import numpy as np
import csv

# CONFIGURACIï¿½N
VIDEO_SOURCE = 0
NUM_FRAMES = 500
OUTPUT_FILE = "EAR_data.csv"

# MEDIAPIPE
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# INDICES DE LOS OJOS
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# FUNCIONES
def euclidean_distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def calculate_EAR(landmarks, eye_indices):
    p = [landmarks[i] for i in eye_indices]
    return (euclidean_distance(p[1], p[5]) + euclidean_distance(p[2], p[4])) / (2.0 * euclidean_distance(p[0], p[3]))

# CAPTURA
cap = cv2.VideoCapture(VIDEO_SOURCE)
ear_data = []

print("Grabando EAR por 500 frames...")
frame_count = 0

while frame_count < NUM_FRAMES:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        h, w, _ = frame.shape
        landmarks = [(int(lm.x * w), int(lm.y * h)) for lm in results.multi_face_landmarks[0].landmark]
        ear = (calculate_EAR(landmarks, LEFT_EYE) + calculate_EAR(landmarks, RIGHT_EYE)) / 2.0
        ear_data.append([ear])

        cv2.putText(frame, f"EAR: {ear:.3f}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2)
        frame_count += 1

    cv2.imshow("EAR Capture", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

# GUARDAR CSV
with open(OUTPUT_FILE, mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Frame", "EAR"])
    writer.writerows(ear_data)

print(f"\n? Datos EAR guardados en {OUTPUT_FILE}")

cap.release()
cv2.destroyAllWindows()
