import cv2
import mediapipe as mp
import numpy as np
import csv

# CONFIGURACIï¿½N
VIDEO_SOURCE = 0
NUM_FRAMES = 500
OUTPUT_FILE = "MAR_data.csv"

# MEDIAPIPE
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ï¿½NDICES DE LA BOCA
MOUTH = [13, 14, 78, 308, 82, 312]

# FUNCIONES
def euclidean_distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def calculate_MAR(landmarks, mouth_indices):
    p = [landmarks[i] for i in mouth_indices]
    vertical = euclidean_distance(p[0], p[1])
    horizontal1 = euclidean_distance(p[2], p[3])
    horizontal2 = euclidean_distance(p[4], p[5])
    return vertical / ((horizontal1 + horizontal2) / 2.0)

# CAPTURA
cap = cv2.VideoCapture(VIDEO_SOURCE)
mar_data = []

print("Grabando MAR por 500 frames...")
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
        mar = calculate_MAR(landmarks, MOUTH)
        mar_data.append([mar])

        cv2.putText(frame, f"MAR: {mar:.3f}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2)
        frame_count += 1

    cv2.imshow("MAR Capture", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

# GUARDAR CSV
with open(OUTPUT_FILE, mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["MAR"])
    writer.writerows(mar_data)

print(f"\n? Datos MAR guardados en {OUTPUT_FILE}")

cap.release()
cv2.destroyAllWindows()
