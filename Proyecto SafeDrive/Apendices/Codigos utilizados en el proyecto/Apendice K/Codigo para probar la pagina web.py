import asyncio
import random
from fastapi import FastAPI, WebSocket
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

app = FastAPI()

# Ruta WebSocket: se ejecuta antes del montaje de archivos estï¿½ticos
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    while True:
        # Simular datos (por ahora)
        data = {
            "parpadeos": random.randint(0, 5),
            "bostezos": random.randint(0, 2),
            "cabeceos": random.randint(0, 3),
            "perclos": round(random.uniform(0.0, 1.0), 2),
            "alcohol": round(random.uniform(0.0, 0.5), 2)
        }
        await ws.send_json(data)
        await asyncio.sleep(1)

# Montar carpeta "web" como archivos estï¿½ticos
app.mount("/", StaticFiles(directory="web", html=True), name="web")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
