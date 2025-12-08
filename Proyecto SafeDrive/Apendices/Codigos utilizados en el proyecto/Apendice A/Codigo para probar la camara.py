#!/usr/bin/env python3
import time
import cv2
from picamera2 import Picamera2
from picamera2.encoders import H264Encoder
from picamera2.outputs import FfmpegOutput

DURACION = 60  # segundos de grabaciï¿½n
ARCHIVO_SALIDA = "video_preview_720p.mp4"

picam2 = Picamera2()

# Configuraciï¿½n de vï¿½deo (1280x720)
config = picam2.create_video_configuration(
    main={"size": (1280, 720), "format": "RGB888"},
    buffer_count=4
)
picam2.configure(config)

encoder = H264Encoder(bitrate=8_000_000)
output = FfmpegOutput(ARCHIVO_SALIDA)

print("Iniciando cï¿½mara...")
picam2.start()

time.sleep(1)  # pequeï¿½o delay para autoexposiciï¿½n

print("Iniciando grabaciï¿½n en", ARCHIVO_SALIDA)
picam2.start_recording(encoder, output)

win = "Preview grabando (pulsa q para salir)"
cv2.namedWindow(win, cv2.WINDOW_NORMAL)

t0 = time.time()
try:
    while True:
        # Capturamos el frame para mostrarlo
        frame = picam2.capture_array()
        cv2.imshow(win, frame)

        # Salir con 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Salida por tecla q")
            break

        # Salir al cumplir la duraciï¿½n
        if time.time() - t0 >= DURACION:
            print("Duraciï¿½n cumplida")
            break
finally:
    print("Deteniendo grabaciï¿½n...")
    picam2.stop_recording()
    picam2.stop()
    cv2.destroyAllWindows()
    print("Vï¿½deo guardado en", ARCHIVO_SALIDA)
