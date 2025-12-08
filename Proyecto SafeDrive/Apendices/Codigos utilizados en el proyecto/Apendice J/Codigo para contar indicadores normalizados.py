# -*- coding: utf-8 -*-
"""
Detecciï¿½n unificada de Parpadeos (EAR), Bostezos (MAR) y Cabeceos (Pitch) desde VIDEO
- MISMO modelo, umbrales y parï¿½metros que tu script actual
- MediaPipe FaceMesh
- Normalizaciï¿½n p5-p95 (ventanas deslizantes) + mediana k=3
- Gating por calidad usando DIO (distancia interocular)
- Mï¿½quinas de estado con umbrales + duraciones mï¿½nimas
- Duraciï¿½n fija de mediciï¿½n: 3 minutos (180 s) O hasta que termine el video (lo que ocurra primero)
- CSV por indicador (conteo acumulado, muestreo 1 Hz)

Autor: SafeDrive (adaptaciï¿½n a video + filtros extra de pitch/yaw)
"""

import cv2
import numpy as np
import mediapipe as mp
import time, os, csv, argparse
from collections import deque
from datetime import datetime

# ------------------ CLI ------------------
parser = argparse.ArgumentParser()
parser.add_argument("--video", required=True, help="Ruta al archivo de video (mp4/avi, etc.)")
parser.add_argument("--mostrar", action="store_true", help="Mostrar ventana (HUD). Por defecto OFF.")
args = parser.parse_args()

VIDEO_SOURCE = args.video
MOSTRAR_VENTANA = bool(args.mostrar)

# ------------------ CONFIGURACIï¿½N ------------------
# Duraciones
CALIBRACION_PITCH_S = 5      # mirar al frente al inicio del video
DURACION_MEDICION_S = 183    # ~3 minutos

# Ventanas/filtrado
WIN_FRAMES = 200             # p5/p95 deslizante (~6-10 s segï¿½n FPS)
SMOOTH_K = 3                 # mediana k=3
MIN_HIST_NORM = 30           # frames mï¿½nimos para normalizar

# Calidad por DIO (distancia interocular)
DIO_BASE_MUESTRAS = 40
DIO_WARN_DROP = 0.70         # si cae < 70% de baseline -> frame de baja calidad

# ---- UMBRALES Y DURACIONES ----
# Parpadeo (EAR norm 0..1, ojo cerrado = bajo)
EAR_THR_CIERRE   = 0.17
EAR_THR_APERTURA = 0.18
BLINK_MIN_MS     = 80
BLINK_MAX_MS     = 1000
BLINK_REFR_MS    = 500

# Bostezo (MAR norm 0..1, boca abierta = alto)
MAR_THR_ABRE     = 0.87
MAR_THR_CIERRA   = 0.83
YAWN_MIN_MS      = 1500
YAWN_MAX_MS      = 8000
YAWN_REFR_MS     = 2000

# Cabeceo (Pitch norm 0..1)
PITCH_THR_ABAJO   = 0.07
PITCH_THR_RECUP   = 0.02
NOD_MIN_MS        = 300
NOD_MAX_MS        = 2000
PITCH_ABS_MIN_DEG = 8.0       # mï¿½nimo cambio real en pitch
YAW_ABS_MAX_DEG   = 10.0      # mï¿½ximo giro lateral permitido para considerar cabeceo

# Si la boca estï¿½ muy abierta (bostezo), no actualizamos pitch normalizado
FREEZE_PITCH_POR_BOSTEZO = True

# ------------------ MEDIAPIPE ------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ï¿½ndices
LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
DIO_LEFT_IDX, DIO_RIGHT_IDX = 33, 263
MOUTH = [13, 14, 78, 308, 82, 312]

# Mantenemos tus mismos puntos para pose (nariz, barbilla, ojos, boca)
KEY_IDXS = [1, 152, 33, 263, 61, 291]
MODEL_POINTS = np.array([
    (0.0,   0.0,    0.0),    # nose tip
    (0.0, -330.0,  -65.0),   # chin
    (-225.0, 170.0, -135.0), # left eye corner
    (225.0,  170.0, -135.0), # right eye corner
    (-150.0,-150.0, -125.0), # left mouth corner
    (150.0, -150.0, -125.0)  # right mouth corner
], dtype="double")

# ------------------ UTILIDADES ------------------
def l2(p1, p2):
    return float(np.linalg.norm(np.array(p1, dtype=np.float32) - np.array(p2, dtype=np.float32)))

def ear_from_indices(landmarks, eye_idx):
    p = [landmarks[i] for i in eye_idx]
    v = l2(p[1], p[5]) + l2(p[2], p[4])
    h = 2.0 * l2(p[0], p[3]) + 1e-9
    return v / h

def mar_from_landmarks(landmarks):
    p = [landmarks[i] for i in MOUTH]
    vertical = l2(p[0], p[1])
    horizontal = (l2(p[2], p[3]) + l2(p[4], p[5])) / 2.0 + 1e-9
    return vertical / horizontal

def dio_from_landmarks(lm):
    return l2(lm[DIO_LEFT_IDX], lm[DIO_RIGHT_IDX])

def median_k(vals, k=3):
    if len(vals) < k:
        return float(np.median(vals))
    return float(np.median(list(vals)[-k:]))

def percentil(a, q):
    if len(a) < 5:
        return None
    return float(np.percentile(a, q))

def normalize_minmax(x, lo, hi):
    if x is None or lo is None or hi is None or hi - lo <= 1e-9:
        return None
    y = (x - lo) / (hi - lo)
    return float(np.clip(y, 0.0, 1.0))

def mmss(seg):
    m = int(seg) // 60
    s = int(seg) % 60
    return f"{m:02d}:{s:02d}"

def pose_from_landmarks(lms_xy, img_shape):
    """
    Devuelve (pitch_deg, yaw_deg) en grados.
    Si falla, (None, None).
    """
    try:
        image_points = np.array([lms_xy[i] for i in KEY_IDXS], dtype="double")
    except Exception:
        return None, None
    
    h, w = img_shape[:2]
    focal_length = w
    center = (w/2, h/2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype="double")
    dist_coeffs = np.zeros((4, 1))

    ok, rvec, tvec = cv2.solvePnP(
        MODEL_POINTS,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        return None, None

    rmat, _ = cv2.Rodrigues(rvec)
    proj = np.hstack((rmat, tvec))
    _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(proj)
    pitch, yaw, roll = euler.flatten()
    return float(pitch), float(yaw)

def fmt0(v):
    return f"{float(v):.0f}" if (v is not None and np.isfinite(v)) else "--"

# ------------------ CSVs ------------------
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
csv_parp = f"parpadeos_{ts}.csv"
csv_bost = f"bostezos_{ts}.csv"
csv_cab  = f"cabeceos_{ts}.csv"

f_parp = open(csv_parp, "w", newline="", encoding="utf-8")
f_bost = open(csv_bost, "w", newline="", encoding="utf-8")
f_cab  = open(csv_cab,  "w", newline="", encoding="utf-8")

w_parp = csv.writer(f_parp); w_parp.writerow(["conteo"])
w_bost = csv.writer(f_bost); w_bost.writerow(["conteo"])
w_cab  = csv.writer(f_cab);  w_cab.writerow(["conteo"])

# ------------------ CAPTURA VIDEO ------------------
cap = cv2.VideoCapture(VIDEO_SOURCE)
if not cap.isOpened():
    raise RuntimeError(f"No se pudo abrir el video: {VIDEO_SOURCE}")

fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
frame_dt = (1.0 / fps) if fps > 0 else 1.0/30.0
total_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
video_dur_s = (frame_count / fps) if (fps > 0 and frame_count > 0) else None
dur_objetivo_s = min(DURACION_MEDICION_S, video_dur_s) if video_dur_s else DURACION_MEDICION_S

print(f"Video: {VIDEO_SOURCE}")
print(f"FPS estimado: {fps:.2f}  |  Duraciï¿½n objetivo: {dur_objetivo_s:.1f} s")

# ------------------ CALIBRACIï¿½N (por tiempo de video) ------------------
cal_elapsed = 0.0
pitch_base_vals = []
yaw_base_vals   = []
dio_baseline = None
dio_init = []

print("== Calibraciï¿½n de PITCH/YAW (mira al frente) ==")
while cal_elapsed < CALIBRACION_PITCH_S:
    ok, frame = cap.read()
    if not ok:
        break
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = face_mesh.process(rgb)
    if res.multi_face_landmarks:
        lm = [(int(l.x*w), int(l.y*h)) for l in res.multi_face_landmarks[0].landmark]
        p, y = pose_from_landmarks(lm, frame.shape)
        if p is not None and np.isfinite(p):
            pitch_base_vals.append(p)
        if y is not None and np.isfinite(y):
            yaw_base_vals.append(y)

        dio = dio_from_landmarks(lm)
        if dio > 1.0:
            dio_init.append(dio)

    if MOSTRAR_VENTANA:
        cv2.putText(frame, "Calibrando... mira al frente", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
        cv2.imshow("Deteccion (VIDEO)", frame)
        if (cv2.waitKey(1) & 0xFF) == 27:
            break

    cal_elapsed += frame_dt

pitch_base = float(np.median(pitch_base_vals)) if pitch_base_vals else 0.0
yaw_base   = float(np.median(yaw_base_vals))   if yaw_base_vals   else 0.0

if len(dio_init) >= 10:
    dio_baseline = float(np.median(dio_init))

print(f"Pitch base (deg): {pitch_base:.2f}")
print(f"Yaw   base (deg): {yaw_base:.2f}")
if dio_baseline:
    print(f"DIO baseline: {dio_baseline:.1f}")

# ------------------ HISTORIALES ------------------
ear_hist  = deque(maxlen=WIN_FRAMES)
mar_hist  = deque(maxlen=WIN_FRAMES)
pit_hist  = deque(maxlen=WIN_FRAMES)

ear_norm_hist = deque(maxlen=SMOOTH_K)
mar_norm_hist = deque(maxlen=SMOOTH_K)
pit_med_hist  = deque(maxlen=SMOOTH_K)

# ------------------ ESTADOS DE EVENTOS ------------------
blink_count = 0; blink_closed = False; blink_t0 = None; blink_last_time = -1e9
yawn_count  = 0; yawn_open   = False; yawn_t0  = None; yawn_last_time  = -1e9
nod_count   = 0; nod_down    = False; nod_t0   = None; nod_last_time   = -1e9

last_pitch_deg = None
last_yaw_deg   = None

# ------------------ LOOP PRINCIPAL (reloj = timestamp del video) ------------------
last_logged_sec = -1
elapsed_vid = 0.0  # acumulado si POS_MSEC no estï¿½ disponible

print("\n== Mediciï¿½n desde VIDEO iniciada ==")
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # Timestamp del video (segundos)
        pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        if pos_ms and pos_ms > 0:
            tnow = pos_ms / 1000.0
        else:
            elapsed_vid += frame_dt
            tnow = elapsed_vid

        if tnow >= dur_objetivo_s:
            break

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = face_mesh.process(rgb)

        EAR = None
        MAR = None
        PITCH_REL = None
        YAW_REL = None
        DIO = None
        quality_ok = False

        if res.multi_face_landmarks:
            face = res.multi_face_landmarks[0]
            lm = [(int(l.x*w), int(l.y*h)) for l in face.landmark]

            # EAR promedio
            ear_l = ear_from_indices(lm, LEFT_EYE)
            ear_r = ear_from_indices(lm, RIGHT_EYE)
            EAR = 0.5 * (ear_l + ear_r)

            # MAR
            MAR = mar_from_landmarks(lm)

            # DIO (baseline se puede seguir acumulando al inicio)
            DIO = dio_from_landmarks(lm)
            if dio_baseline is None and DIO and DIO > 1.0:
                dio_init.append(DIO)
                if len(dio_init) >= DIO_BASE_MUESTRAS:
                    dio_baseline = float(np.median(dio_init))

            # Pose: pitch/yaw relativos a base
            pitch_deg, yaw_deg = pose_from_landmarks(lm, frame.shape)
            if pitch_deg is not None and np.isfinite(pitch_deg):
                PITCH_REL = pitch_deg - pitch_base
                last_pitch_deg = pitch_deg
            if yaw_deg is not None and np.isfinite(yaw_deg):
                YAW_REL = yaw_deg - yaw_base
                last_yaw_deg = yaw_deg

            # Calidad
            if dio_baseline is None:
                quality_ok = True
            else:
                quality_ok = (DIO is not None) and (DIO >= DIO_WARN_DROP * dio_baseline)

            if MOSTRAR_VENTANA:
                mp.solutions.drawing_utils.draw_landmarks(
                    image=frame,
                    landmark_list=face,
                    connections=mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp.solutions.drawing_styles.get_default_face_mesh_tesselation_style()
                )

        # ------------------ NORMALIZACIï¿½N ------------------
        EARn = None
        MARn = None
        PITCHn = None

        # EAR
        if EAR is not None and EAR > 0:
            ear_hist.append(EAR)
            if len(ear_hist) >= MIN_HIST_NORM and quality_ok:
                p5_ear  = percentil(ear_hist, 5)
                p95_ear = percentil(ear_hist, 95)
                x = normalize_minmax(EAR, p5_ear, p95_ear)
                if x is not None:
                    ear_norm_hist.append(x)
                    EARn = median_k(ear_norm_hist, SMOOTH_K)

        # MAR
        if MAR is not None and MAR > 0:
            mar_hist.append(MAR)
            if len(mar_hist) >= MIN_HIST_NORM and quality_ok:
                p5_mar  = percentil(mar_hist, 5)
                p95_mar = percentil(mar_hist, 95)
                x = normalize_minmax(MAR, p5_mar, p95_mar)
                if x is not None:
                    mar_norm_hist.append(x)
                    MARn = median_k(mar_norm_hist, SMOOTH_K)

        # Flag para congelar pitch durante bostezo grande (opcional)
        freeze_pitch = False
        if FREEZE_PITCH_POR_BOSTEZO and MARn is not None and MARn > MAR_THR_ABRE:
            freeze_pitch = True

        # Pitch normalizado
        if PITCH_REL is not None:
            # filtrado mediana
            pit_med_hist.append(PITCH_REL)
            pit_med = median_k(pit_med_hist, SMOOTH_K)
            # histï¿½rico para p5/p95
            pit_hist.append(pit_med)
            if len(pit_hist) >= MIN_HIST_NORM and quality_ok and not freeze_pitch:
                p5_pit  = percentil(pit_hist, 5)
                p95_pit = percentil(pit_hist, 95)
                PITCHn = normalize_minmax(pit_med, p5_pit, p95_pit)

        # ------------------ DETECCIï¿½N DE EVENTOS (usando tnow) ------------------
        # Parpadeo
        if EARn is not None and quality_ok:
            if (not blink_closed) and (EARn < EAR_THR_CIERRE) and ((tnow - blink_last_time)*1000.0 > BLINK_REFR_MS):
                blink_closed = True
                blink_t0 = tnow
            elif blink_closed and (EARn > EAR_THR_APERTURA):
                dur_ms = (tnow - blink_t0) * 1000.0 if blink_t0 is not None else 0.0
                if BLINK_MIN_MS <= dur_ms <= BLINK_MAX_MS:
                    blink_count += 1
                    blink_last_time = tnow
                blink_closed = False
                blink_t0 = None

  
        # Bostezo
        if MARn is not None and quality_ok:
            if (not yawn_open) and (MARn > MAR_THR_ABRE) and ((tnow - yawn_last_time)*1000.0 > YAWN_REFR_MS):
                yawn_open = True
                yawn_t0 = tnow

                # ?? IMPORTANTE: al iniciar un bostezo, reseteamos cualquier cabeceo en curso
                nod_down = False
                nod_t0 = None

            elif yawn_open and (MARn < MAR_THR_CIERRA):
                dur_ms = (tnow - yawn_t0) * 1000.0 if yawn_t0 is not None else 0.0
                if YAWN_MIN_MS <= dur_ms <= YAWN_MAX_MS:
                    yawn_count += 1
                    yawn_last_time = tnow
                yawn_open = False
                yawn_t0 = None



                # ------------------ CABECEO ------------------
        # Bloqueamos detecciï¿½n de cabeceos si:
        # - hay un bostezo en curso (yawn_open)
        # - o la boca estï¿½ moderadamente abierta (MARn > 0.5)
        # - o estamos congelando el pitch por bostezo
        MOUTH_OPEN_BLOCK_THR = 0.5  # puedes subir/bajar este valor

        if (
            PITCHn is not None and
            quality_ok and
            not yawn_open and
            not freeze_pitch and
            not (MARn is not None and MARn > MOUTH_OPEN_BLOCK_THR)
        ):
            pitch_ok_abs = (
                last_pitch_deg is not None and
                PITCH_REL is not None and
                abs(PITCH_REL) >= PITCH_ABS_MIN_DEG
            )

            # Sï¿½lo contamos cabeceo si el giro lateral (yaw) no es grande
            yaw_ok = True
            if YAW_REL is not None:
                yaw_ok = (abs(YAW_REL) <= YAW_ABS_MAX_DEG)

            if (
                (not nod_down) and
                (PITCHn > PITCH_THR_ABAJO) and
                pitch_ok_abs and
                yaw_ok and
                ((tnow - nod_last_time)*1000.0 > 300)
            ):
                nod_down = True
                nod_t0 = tnow

            elif nod_down and (PITCHn < PITCH_THR_RECUP):
                dur_ms = (tnow - nod_t0) * 1000.0 if nod_t0 is not None else 0.0
                if NOD_MIN_MS <= dur_ms <= NOD_MAX_MS and yaw_ok:
                    nod_count += 1
                    nod_last_time = tnow
                nod_down = False
                nod_t0 = None


        # ------------------ LOG 1 Hz A CSV ------------------
        sec = int(tnow)
        if sec != last_logged_sec:
            w_parp.writerow([blink_count])
            w_bost.writerow([yawn_count])
            w_cab.writerow([nod_count])
            last_logged_sec = sec

        # ------------------ HUD ------------------
        if MOSTRAR_VENTANA:
            cv2.putText(frame, f"T: {mmss(tnow)} / {mmss(dur_objetivo_s)}", (18, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
            cv2.putText(frame, f"Parpadeos: {blink_count}", (18, 64),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            cv2.putText(frame, f"Bostezos: {yawn_count}", (18, 96),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            cv2.putText(frame, f"Cabeceos: {nod_count}", (18, 128),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            dio_left  = fmt0(DIO)
            dio_right = fmt0(dio_baseline)
            cv2.putText(frame, f"DIO: {dio_left}/{dio_right}", (18, 160),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 2)
            cv2.imshow("Deteccion (VIDEO)", frame)
            if (cv2.waitKey(1) & 0xFF) == 27:
                break

finally:
    cap.release()
    if MOSTRAR_VENTANA:
        cv2.destroyAllWindows()
    f_parp.close(); f_bost.close(); f_cab.close()
    print("\nCSV guardados en:")
    print(" -", os.path.abspath(csv_parp))
    print(" -", os.path.abspath(csv_bost))
    print(" -", os.path.abspath(csv_cab))
    print("\nListo.")
