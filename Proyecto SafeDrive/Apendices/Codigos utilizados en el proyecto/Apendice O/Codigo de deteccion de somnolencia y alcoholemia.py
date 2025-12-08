# -*- coding: utf-8 -*-
"""
Detecciï¿½n unificada de:
- Somnolencia (parpadeos, bostezos, cabeceos) desde VIDEO con MediaPipe FaceMesh
- PERCLOS, parpadeos prolongados, cabeceos y bostezos en ventanas deslizantes
- Cï¿½lculo de DRI (Driver Risk Index) y mensajes de "somnolencia suave/grave"
- Alertas instantï¿½neas por parpadeos >= 2s y cabeceos >= 9s (segï¿½n tus umbrales actuales)
- Detecciï¿½n de alcoholemia con MQ-3 + ADS1115 en Raspberry Pi:
    * Si %BAC >= 0.08 o mg/L >= 0.4 => ALERTA ALCOHOL
    * Mientras estï¿½ por debajo del umbral, NO imprime nada de alcohol

Autor: SafeDrive + adaptaciones
"""

import cv2
import numpy as np
import mediapipe as mp
import time, os, csv, argparse, math
from collections import deque
from datetime import datetime

# --- Imports para alcoholemia (MQ-3 + ADS1115) ---
import board
import busio
from adafruit_ads1x15.ads1115 import ADS1115
from adafruit_ads1x15.analog_in import AnalogIn
from adafruit_ads1x15 import ads1x15

# ------------------ CLI ------------------
parser = argparse.ArgumentParser()
parser.add_argument("--video", required=True, help="Ruta al archivo de video (mp4/avi, etc.)")
parser.add_argument("--mostrar", action="store_true", help="Mostrar ventana (HUD). Por defecto OFF.")
args = parser.parse_args()

VIDEO_SOURCE = args.video
MOSTRAR_VENTANA = bool(args.mostrar)

# ------------------ CONFIGURACIï¿½N SOMNOLENCIA ------------------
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
EAR_THR_CIERRE   = 0.10
EAR_THR_APERTURA = 0.11
BLINK_MIN_MS     = 80
BLINK_MAX_MS     = 1000
BLINK_REFR_MS    = 500

# Bostezo (MAR norm 0..1, boca abierta = alto)
MAR_THR_ABRE     = 0.97
MAR_THR_CIERRA   = 0.93
YAWN_MIN_MS      = 1500
YAWN_MAX_MS      = 8000
YAWN_REFR_MS     = 2000

# Cabeceo (Pitch norm 0..1)
PITCH_THR_ABAJO   = 0.10
PITCH_THR_RECUP   = 0.05
NOD_MIN_MS        = 300
NOD_MAX_MS        = 2000
PITCH_ABS_MIN_DEG = 8.0       # mï¿½nimo cambio real en pitch
YAW_ABS_MAX_DEG   = 10.0      # mï¿½ximo giro lateral permitido para considerar cabeceo

# Si la boca estï¿½ muy abierta (bostezo), no actualizamos pitch normalizado
FREEZE_PITCH_POR_BOSTEZO = True

# ---------- PARï¿½METROS PARA Mï¿½TRICAS/DRI ----------
# Ventanas deslizantes (en segundos)
PERCLOS_WIN_S        = 60.0   # ventana para PERCLOS
LONG_BLINK_WIN_S     = 60.0   # ventana para parpadeos prolongados
NOD_WIN_S            = 120.0  # ventana para cabeceos
YAWN_WIN_S           = 300.0  # ventana para bostezos (5 min)

# Umbral de ojo cerrado para PERCLOS (usamos el mismo que EAR_THR_CIERRE)
PERCLOS_EYE_CLOSED_THR = EAR_THR_CIERRE

# Parpadeo prolongado y alertas
LONG_BLINK_THR_MS        = 800.0    # parpadeo prolongado (somnolencia)
INSTANT_BLINK_ALERT_MS   = 2000.0   # alerta inmediata si parpadeo >= 2s (pruebas)

# Cabeceo prolongado para alerta instantï¿½nea
INSTANT_NOD_ALERT_MS     = 9000.0   # alerta inmediata si cabeceo >= 9s (segï¿½n tus ajustes actuales)

# Parï¿½metros del DRI
DRI_ALPHA        = 0.3   # factor de suavizado (0=sin memoria, 1=solo valor actual)
DRI_SUAVE_THR    = 0.4   # a partir de aquï¿½ consideramos somnolencia suave
DRI_GRAVE_THR    = 0.8   # a partir de aquï¿½ somnolencia grave

# Pesos del DRI (deben sumar 1.0)
W_PERCLOS        = 0.40
W_LONG_BLINKS    = 0.25
W_NODS           = 0.20
W_YAWNS          = 0.15

# ------------------ CONFIGURACIï¿½N ALCOHOLEMIA (MQ-3) ------------------
ADS_ADDR        = 0x4b          # Direcciï¿½n I2C del ADS1115
VCC_SENSOR      = 5.0           # MQ-3 alimentado a 5 V
RL              = 980.0         # ohms (resistencia de carga del MQ-3)

# Divisor de voltaje en la salida del MQ-3
USE_DIVIDER     = True
DIV_FACTOR      = 1.5 if USE_DIVIDER else 1.0

# Mï¿½ximo que has medido en el sensor (voltaje real en AOUT)
VOUT_MAX_SENSOR = 2.559   # V aprox

# Coeficientes Rs -> %BAC (modelo original)
m_bac = -0.42852062227380483
B_bac =  2.337120012808806
K_BAC = 1.69   # correcciï¿½n empï¿½rica

# Umbrales de alerta de alcohol
BAC_THR_PERCENT = 0.01   # 0.08 %BAC
BAC_THR_MG_L    = 0.1   # 0.40 mg/L en aliento (aprox)

# Frecuencia de muestreo de alcohol (para no saturar)
ALC_SAMPLE_PERIOD_S = 1.0     # lee el MQ-3 aprox cada 1 s
ALC_ALERT_REFR_S    = 30.0    # mï¿½nimo 30 s entre alertas de alcohol

# Inicializaciï¿½n I2C + ADS1115 + canal del MQ-3
i2c = busio.I2C(board.SCL, board.SDA)
ads = ADS1115(i2c, address=ADS_ADDR)
chan = AnalogIn(ads, ads1x15.Pin.A0)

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

# Puntos para pose (nariz, barbilla, ojos, boca)
KEY_IDXS = [1, 152, 33, 263, 61, 291]
MODEL_POINTS = np.array([
    (0.0,   0.0,    0.0),    # nose tip
    (0.0, -330.0,  -65.0),   # chin
    (-225.0, 170.0, -135.0), # left eye corner
    (225.0,  170.0, -135.0), # right eye corner
    (-150.0,-150.0, -125.0), # left mouth corner
    (150.0, -150.0, -125.0)  # right mouth corner
], dtype="double")

# ------------------ UTILIDADES GENERALES ------------------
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

def saturate(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))

# ------------------ UTILIDADES ALCOHOLEMIA ------------------
def read_vout():
    """
    Lee el voltaje en el ADS (nodo del divisor) y lo convierte
    al voltaje REAL del sensor (AOUT del MQ-3).
    """
    v_ads = chan.voltage          # voltaje en el nodo del divisor
    v_real = v_ads * DIV_FACTOR   # voltaje real del sensor

    if v_real < 0:
        v_real = 0.0
    if v_real > VOUT_MAX_SENSOR:
        v_real = VOUT_MAX_SENSOR
    return v_real

def rs_from_v(vout):
    """
    Calcula Rs dado el voltaje de salida del sensor (antes del divisor).
    Esquema estï¿½ndar: Rs arriba, RL abajo, alimentado a VCC_SENSOR.
      Rs = RL * (Vcc / Vout - 1)
    """
    if vout <= 0 or vout >= VCC_SENSOR:
        return float('inf')
    return RL * (VCC_SENSOR / vout - 1.0)

def bac_percent_from_vout(vout):
    """
    Devuelve %BAC calculado a partir de Rs (modelo logarï¿½tmico original).
    """
    if vout <= 0:
        return None

    rs = rs_from_v(vout)
    if not math.isfinite(rs) or rs <= 0:
        return None

    # log10(%BAC)
    logBAC = (math.log10(rs) - B_bac) / m_bac
    bac_raw = 10 ** logBAC
    return bac_raw

def corregir_bac(bac_raw):
    """
    Aplica correcciï¿½n empï¿½rica:
      - Multiplica por K_BAC (calibrado con alcoholï¿½metro)
      - Recorta ruidos muy pequeï¿½os y negativos
    """
    if bac_raw is None:
        return None

    bac = K_BAC * bac_raw

    if bac < 0.005:
        bac = 0.0
    if bac < 0:
        bac = 0.0

    return bac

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

# ---------- ESTADOS PARA Mï¿½TRICAS/DRI ----------
perclos_window = deque()      # elementos (sec, closed_flag)
eye_closed_sec_flag = False   # se pone True en cualquier frame con ojo cerrado en ese segundo

long_blink_times = deque()    # tiempos (tnow) de parpadeos prolongados
nod_times        = deque()    # tiempos (tnow) de cabeceos
yawn_times       = deque()    # tiempos (tnow) de bostezos

DRI = 0.0

# ---------- ESTADOS PARA ALCOHOL ----------
last_alcohol_check_t = -1e9
last_alcohol_alert_t = -1e9

# ------------------ LOOP PRINCIPAL ------------------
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

            # DIO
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

        # Flag para congelar pitch durante bostezo grande
        freeze_pitch = False
        if FREEZE_PITCH_POR_BOSTEZO and MARn is not None and MARn > MAR_THR_ABRE:
            freeze_pitch = True

        # Pitch normalizado
        if PITCH_REL is not None:
            pit_med_hist.append(PITCH_REL)
            pit_med = median_k(pit_med_hist, SMOOTH_K)
            pit_hist.append(pit_med)
            if len(pit_hist) >= MIN_HIST_NORM and quality_ok and not freeze_pitch:
                p5_pit  = percentil(pit_hist, 5)
                p95_pit = percentil(pit_hist, 95)
                PITCHn = normalize_minmax(pit_med, p5_pit, p95_pit)

        # ---------- PERCLOS: marcamos si en este frame el ojo estï¿½ cerrado ----------
        if EARn is not None and quality_ok and EARn < PERCLOS_EYE_CLOSED_THR:
            eye_closed_sec_flag = True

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

                    # parpadeo prolongado
                    if dur_ms > LONG_BLINK_THR_MS:
                        long_blink_times.append(tnow)

                    # alerta instantï¿½nea si dura >= 2000 ms
                    if dur_ms >= INSTANT_BLINK_ALERT_MS:
                        print(f"[{mmss(tnow)}] ALERTA INSTANTï¿½NEA: parpadeo >= {INSTANT_BLINK_ALERT_MS/1000:.1f}s (dur={dur_ms:.0f} ms)")

                blink_closed = False
                blink_t0 = None

        # Bostezo
        if MARn is not None and quality_ok:
            if (not yawn_open) and (MARn > MAR_THR_ABRE) and ((tnow - yawn_last_time)*1000.0 > YAWN_REFR_MS):
                yawn_open = True
                yawn_t0 = tnow

                # al iniciar un bostezo, reseteamos cualquier cabeceo en curso
                nod_down = False
                nod_t0 = None

            elif yawn_open and (MARn < MAR_THR_CIERRA):
                dur_ms = (tnow - yawn_t0) * 1000.0 if yawn_t0 is not None else 0.0
                if YAWN_MIN_MS <= dur_ms <= YAWN_MAX_MS:
                    yawn_count += 1
                    yawn_last_time = tnow
                    yawn_times.append(tnow)

                yawn_open = False
                yawn_t0 = None

        # ------------------ CABECEO ------------------
        MOUTH_OPEN_BLOCK_THR = 0.5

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

                # alerta instantï¿½nea si cabeceo muy prolongado (>= umbral)
                if dur_ms >= INSTANT_NOD_ALERT_MS:
                    print(f"[{mmss(tnow)}] ALERTA INSTANTï¿½NEA: cabeceo >= {INSTANT_NOD_ALERT_MS/1000:.1f}s (dur={dur_ms:.0f} ms)")

                if NOD_MIN_MS <= dur_ms <= NOD_MAX_MS and yaw_ok:
                    nod_count += 1
                    nod_last_time = tnow
                    nod_times.append(tnow)

                nod_down = False
                nod_t0 = None

        # ------------------ ALCOHOL: LECTURA PERIï¿½DICA ------------------
        if (tnow - last_alcohol_check_t) >= ALC_SAMPLE_PERIOD_S:
            last_alcohol_check_t = tnow

            vout = read_vout()
            bac_raw  = bac_percent_from_vout(vout)
            bac_corr = corregir_bac(bac_raw)

            if bac_corr is not None and bac_corr > 0.0:
                # conversiï¿½n aproximada a mg/L en aliento
                mgL = bac_corr * 4.76  # 0.08% ? ~0.38 mg/L

                if (
                    (bac_corr >= BAC_THR_PERCENT or mgL >= BAC_THR_MG_L) and
                    (tnow - last_alcohol_alert_t) >= ALC_ALERT_REFR_S
                ):
                    last_alcohol_alert_t = tnow
                    print(f"[{mmss(tnow)}] ALERTA ALCOHOL: BAC={bac_corr:.3f}% ~ {mgL:.3f} mg/L")

        # ------------------ LOG 1 Hz + Cï¿½LCULO DE Mï¿½TRICAS/DRI ------------------
        sec = int(tnow)
        if sec != last_logged_sec:
            # CSV de conteos acumulados
            w_parp.writerow([blink_count])
            w_bost.writerow([yawn_count])
            w_cab.writerow([nod_count])

            # PERCLOS por segundo
            perclos_window.append((sec, 1 if eye_closed_sec_flag else 0))
            eye_closed_sec_flag = False

            min_sec = sec - int(PERCLOS_WIN_S) + 1
            while perclos_window and perclos_window[0][0] < min_sec:
                perclos_window.popleft()

            if perclos_window:
                closed_secs = sum(flag for (_, flag) in perclos_window)
                total_secs  = len(perclos_window)
                PERCLOS = closed_secs / float(total_secs)
            else:
                PERCLOS = 0.0

            # Ventanas deslizantes
            while long_blink_times and long_blink_times[0] < (tnow - LONG_BLINK_WIN_S):
                long_blink_times.popleft()
            long_blinks_en_win = len(long_blink_times)

            while nod_times and nod_times[0] < (tnow - NOD_WIN_S):
                nod_times.popleft()
            nods_en_win = len(nod_times)

            while yawn_times and yawn_times[0] < (tnow - YAWN_WIN_S):
                yawn_times.popleft()
            yawns_en_win = len(yawn_times)

            # Scores 0..1
            score_perclos = 0.0
            if PERCLOS is not None:
                score_perclos = saturate((PERCLOS - 0.05) / (0.15 - 0.05))

            score_long_blinks = saturate(long_blinks_en_win / 3.0)
            score_nods        = saturate(nods_en_win / 2.0)
            score_yawns       = saturate(yawns_en_win / 3.0)

            # DRI
            DRI_raw = (
                W_PERCLOS     * score_perclos +
                W_LONG_BLINKS * score_long_blinks +
                W_NODS        * score_nods +
                W_YAWNS       * score_yawns
            )
            DRI = DRI_ALPHA * DRI_raw + (1.0 - DRI_ALPHA) * DRI

            if DRI >= DRI_GRAVE_THR:
                print(f"[{mmss(tnow)}] Somnolencia GRAVE (DRI={DRI:.2f})")
            elif DRI >= DRI_SUAVE_THR:
                print(f"[{mmss(tnow)}] Somnolencia SUAVE (DRI={DRI:.2f})")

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
            # opcional: mostrar DRI
            # cv2.putText(frame, f"DRI: {DRI:.2f}", (18, 192),
            #             cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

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
