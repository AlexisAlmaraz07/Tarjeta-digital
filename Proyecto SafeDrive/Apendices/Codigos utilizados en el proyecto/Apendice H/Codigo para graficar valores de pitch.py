import cv2
import mediapipe as mp
import numpy as np
import csv

# CONFIGURACIï¿½N
VIDEO_SOURCE = 0
NUM_FRAMES = 500
OUTPUT_FILE = "Pitch_data.csv"

# MEDIAPIPE
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# FUNCIONES
def calculate_head_pose(landmarks, size):
    model_points = np.array([
        (0.0, 0.0, 0.0),
        (0.0, -330.0, -65.0),
        (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0, -150.0, -125.0)
    ])

    image_points = np.array([
        landmarks[1],
        landmarks[152],
        landmarks[33],
        landmarks[263],
        landmarks[61],
        landmarks[291]
    ], dtype="double")

    focal_length = size[1]
    center = (size[1]/2, size[0]/2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype="double")

    dist_coeffs = np.zeros((4,1))
    success, rvec, tvec = cv2.solvePnP(model_points, image_points, camera_matrix, dist_coeffs)
    if not success:
        return 0

    rmat, _ = cv2.Rodrigues(rvec)
    proj_matrix = np.hstack((rmat, tvec))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)
    pitch, yaw, roll = euler_angles.flatten()
    return pitch

# CAPTURA
cap = cv2.VideoCapture(VIDEO_SOURCE)
pitch_data = []
frame_count = 0

print("Grabando Pitch por 500 frames...")

# Calibrar base
print("Calibrando posiciï¿½n neutra (mira al frente 3s)...")
base_vals = []
import time
start = time.time()
while time.time() - start < 3:
    ret, frame = cap.read()
    if not ret:
        continue
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)
    if results.multi_face_landmarks:
        h, w, _ = frame.shape
        landmarks = [(int(lm.x * w), int(lm.y * h)) for lm in results.multi_face_landmarks[0].landmark]
        pitch = calculate_head_pose(landmarks, (h, w, 3))
        base_vals.append(pitch)
cv2.destroyAllWindows()
pitch_base = np.mean(base_vals)
print(f"? Pitch base: {pitch_base:.2f}")

# Loop principal
while frame_count < NUM_FRAMES:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        h, w, _ = frame.shape
        landmarks = [(int(lm.x * w), int(lm.y * h)) for lm in results.multi_face_landmarks[0].landmark]
        pitch = calculate_head_pose(landmarks, (h, w, 3))
        pitch_rel = pitch - pitch_base
        pitch_data.append([pitch_rel])

        cv2.putText(frame, f"Pitch: {pitch_rel:.2f}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2)
        frame_count += 1

    cv2.imshow("Pitch Capture", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

# GUARDAR CSV
with open(OUTPUT_FILE, mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Pitch"])
    writer.writerows(pitch_data)

print(f"\n? Datos Pitch guardados en {OUTPUT_FILE}")

cap.release()
cv2.destroyAllWindows()
