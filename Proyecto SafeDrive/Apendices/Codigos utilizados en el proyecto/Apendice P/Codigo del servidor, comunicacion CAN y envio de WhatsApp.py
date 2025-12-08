import os
import json
import asyncio
import time

from fastapi import FastAPI, WebSocket, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import PlainTextResponse
import uvicorn

# ====== TWILIO ======
from twilio.rest import Client

# ====== GPIO (gpiod) ======
import gpiod


# -------------------------------------------------------------------
#  CONFIGURACIï¿½N TWILIO
# -------------------------------------------------------------------
TWILIO_ACCOUNT_SID = ""
TWILIO_AUTH_TOKEN  = ""
TWILIO_FROM        = "whatsapp:+14155238886"
TWILIO_TO          = "whatsapp:+5215522045560"

STARTUP_MESSAGE = "https://shelia-retaliative-addedly.ngrok-free.dev"

twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)


# -------------------------------------------------------------------
#  ARCHIVO DE ESTADO
# -------------------------------------------------------------------
STATE_FILE = os.path.join(os.path.dirname(__file__), "estado_dri.json")


# -------------------------------------------------------------------
#  CONFIGURACIï¿½N GPIO (gpiod)
# -------------------------------------------------------------------
GPIO_CHIP_NAME = "gpiochip0"
GPIO_ALERT_PIN = 14          # <-- GPIO14 (BCM 14)

gpio_chip = None
gpio_line = None
gpio_ok   = False


def init_gpio():
    """Inicializa la lï¿½nea GPIO para usarla como salida."""
    global gpio_chip, gpio_line, gpio_ok
    try:
        gpio_chip = gpiod.Chip(GPIO_CHIP_NAME)
        gpio_line = gpio_chip.get_line(GPIO_ALERT_PIN)
        gpio_line.request(consumer="alert_out", type=gpiod.LINE_REQ_DIR_OUT)
        gpio_line.set_value(0)
        gpio_ok = True
        print(f"[GPIO] Salida inicializada en {GPIO_CHIP_NAME} pin {GPIO_ALERT_PIN}")
    except Exception as e:
        print("[GPIO] No se pudo inicializar GPIO:", e)
        gpio_ok = False
        gpio_chip = None
        gpio_line = None


def cleanup_gpio():
    """Libera la lï¿½nea GPIO al apagar el servidor."""
    global gpio_chip, gpio_line, gpio_ok
    try:
        if gpio_line is not None:
            gpio_line.set_value(0)
            gpio_line.release()
        if gpio_chip is not None:
            gpio_chip.close()
    except Exception as e:
        print("[GPIO] Error al liberar GPIO:", e)
    gpio_ok = False
    gpio_chip = None
    gpio_line = None


async def pulse_alert_gpio(duration=0.2):
    """
    Pulso tipo "push button" en GPIO:
    pone la salida en 1 durante 'duration' segundos y luego vuelve a 0.
    """
    if not gpio_ok or gpio_line is None:
        return
    try:
        gpio_line.set_value(1)
        await asyncio.sleep(duration)
        gpio_line.set_value(0)
    except Exception as e:
        print("[GPIO] Error durante el pulso:", e)


# -------------------------------------------------------------------
#  APLICACIï¿½N FASTAPI
# -------------------------------------------------------------------
app = FastAPI()


# ==============================
#   EVENTO DE INICIO
# ==============================
@app.on_event("startup")
async def on_startup():
    """Se ejecuta cuando arranca el servidor FastAPI."""
    # 1) Inicializar GPIO
    init_gpio()

    # 2) Enviar WhatsApp de inicio
    try:
        msg = twilio_client.messages.create(
            from_=TWILIO_FROM,
            to=TWILIO_TO,
            body=STARTUP_MESSAGE,
        )
        print(f"[TWILIO] Mensaje de inicio enviado. SID={msg.sid}")
    except Exception as e:
        print("[TWILIO] Error al enviar mensaje de inicio:", e)


# ==============================
#   EVENTO DE APAGADO
# ==============================
@app.on_event("shutdown")
async def on_shutdown():
    """Se ejecuta al apagar el servidor."""
    cleanup_gpio()

# ==============================
#   ENDPOINT: /state (GET)
# ==============================
@app.get("/state")
async def get_state():
    """Devuelve el contenido de estado_dri.json como JSON."""
    try:
        if os.path.exists(STATE_FILE):
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                state = json.load(f)
        else:
            state = {}
    except Exception:
        state = {}

    if not state:
        state = {
            "t": 0,
            "t_label": "00:00",
            "dri": 0.0,
            "perclos": 0.0,
            "long_blinks_window": 0,
            "nods_window": 0,
            "yawns_window": 0,
            "somnolence_level": "ninguna",
            "blink_count": 0,
            "yawn_count": 0,
            "nod_count": 0,
            "alcohol_bac": 0.0,
            "alcohol_mgL": 0.0,
            "alcohol_alert": False,
        }

    return state


# ==============================
#   WEBSOCKET: /ws  (opcional)
# ==============================
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()

    last_mtime = 0.0

    while True:
        try:
            data = {}

            if os.path.exists(STATE_FILE):
                mtime = os.path.getmtime(STATE_FILE)
                if mtime != last_mtime:
                    last_mtime = mtime
                    try:
                        with open(STATE_FILE, "r", encoding="utf-8") as f:
                            data = json.load(f)
                    except Exception:
                        data = {}

            if not data:
                data = {
                    "t": 0,
                    "t_label": "00:00",
                    "dri": 0.0,
                    "perclos": 0.0,
                    "long_blinks_window": 0,
                    "nods_window": 0,
                    "yawns_window": 0,
                    "somnolence_level": "ninguna",
                    "blink_count": 0,
                    "yawn_count": 0,
                    "nod_count": 0,
                    "alcohol_bac": 0.0,
                    "alcohol_mgL": 0.0,
                    "alcohol_alert": False,
                }

            await ws.send_json(data)
            await asyncio.sleep(1.0)

        except Exception:
            break

# ==============================
#   ENDPOINT: /comando (GET)
# ==============================
@app.get("/comando", response_class=PlainTextResponse)
async def enviar_comando():
    """
    Devuelve:
    - "ENVIAR_COORDENADAS" si hay somnolencia grave (DRI alto)
      o alcohol por encima del umbral.
    - "SIN_ACCION" en caso contrario.

    Ademï¿½s: si devuelve ENVIAR_COORDENADAS, genera un pulso
    por GPIO14 usando gpiod.
    """
    try:
        if os.path.exists(STATE_FILE):
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                state = json.load(f)
        else:
            state = {}
    except Exception:
        state = {}

    dri = state.get("dri", 0.0)
    som_level = state.get("somnolence_level", "ninguna")
    alcohol_alert = state.get("alcohol_alert", False)
    bac = state.get("alcohol_bac", 0.0)
    mgL = state.get("alcohol_mgL", 0.0)

    print(f"/comando ? dri={dri:.3f}, som={som_level}, "
          f"alc_alert={alcohol_alert}, bac={bac:.3f}, mgL={mgL:.3f}")

    if som_level == "grave" or dri >= 0.8 or alcohol_alert:
        print(" ? /comando: ENVIAR_COORDENADAS")

        # Pulso en GPIO14 (push button)
        await pulse_alert_gpio(duration=0.2)

        return "ENVIAR_COORDENADAS"
    else:
        print(" ? /comando: SIN_ACCION")
        return "SIN_ACCION"


# ==============================
#   ENDPOINT: /coordenadas (POST)
# ==============================
@app.post("/coordenadas")
async def recibir_coordenadas(request: Request):
    """
    La app envï¿½a JSON con las coordenadas, por ejemplo:
    {
      "lat": 19.12345,
      "lon": -99.12345,
      "precision": 5.0
    }

    Aquï¿½:
    1) Se leen las coordenadas.
    2) Se lee el estado actual del sistema.
    3) Se envï¿½a un WhatsApp con coordenadas + datos.
    """
    try:
        data = await request.json()
    except Exception:
        data = {}

    print("Coordenadas recibidas desde la app:", data)

    lat = data.get("lat") or data.get("latitude")
    lon = data.get("lon") or data.get("lng") or data.get("longitude")
    precision = data.get("precision")

    # Leer estado actual
    try:
        if os.path.exists(STATE_FILE):
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                state = json.load(f)
        else:
            state = {}
    except Exception:
        state = {}

    dri   = state.get("dri", 0.0)
    t_lab = state.get("t_label", "00:00")
    som   = state.get("somnolence_level", "ninguna")
    per   = state.get("perclos", 0.0)

    lbw   = state.get("long_blinks_window", 0)
    ndw   = state.get("nods_window", 0)
    yww   = state.get("yawns_window", 0)

    blinks_tot = state.get("blink_count", 0)
    yawns_tot  = state.get("yawn_count", 0)
    nods_tot   = state.get("nod_count", 0)

    bac   = state.get("alcohol_bac", 0.0)
    mgL   = state.get("alcohol_mgL", 0.0)
    alc_alert = state.get("alcohol_alert", False)

    # Construir mensaje de WhatsApp
    body_lines = [
        "?? ALERTA DE CONDUCTOR ??",
        f"Tiempo: {t_lab}",
        f"DRI: {dri:.2f} (somnolencia: {som})",
        f"PERCLOS: {per:.2f}",
        f"Parpadeos prolongados (ventana): {lbw}",
        f"Cabeceos (ventana): {ndw}",
        f"Bostezos (ventana): {yww}",
        f"Parpadeos totales: {blinks_tot}",
        f"Bostezos totales: {yawns_tot}",
        f"Cabeceos totales: {nods_tot}",
        "",
        f"Alcohol: {bac:.3f} %  (~{mgL:.3f} mg/L)",
        f"Alerta alcohol: {'Sï¿½' if alc_alert else 'No'}",
        "",
        f"Ubicaciï¿½n: lat={lat}, lon={lon}",
    ]
    if precision is not None:
        body_lines.append(f"Precisiï¿½n GPS: ï¿½{precision} m")

    body = "\n".join(body_lines)

    # Enviar por WhatsApp
    try:
        msg = twilio_client.messages.create(
            from_=TWILIO_FROM,
            to=TWILIO_TO,
            body=body,
        )
        print(f"[TWILIO] Alerta enviada. SID={msg.sid}")
    except Exception as e:
        print("[TWILIO] Error al enviar alerta:", e)

    return "OK"


# ==============================
#   STATIC FILES: /
# ==============================
app.mount("/", StaticFiles(directory="web", html=True), name="web")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
