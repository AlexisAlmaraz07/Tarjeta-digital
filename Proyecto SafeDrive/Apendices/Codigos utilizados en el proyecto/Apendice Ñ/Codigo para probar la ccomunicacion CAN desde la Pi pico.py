# TX REGISTROS — MCP2515 @ 8 MHz / 500 kbps
# Pico: SPI0 en GP18/19/16, CS = GP17

from machine import Pin, SPI
import time

# Pines en la Pico
SCK  = 18
MOSI = 19
MISO = 16
CS   = 17

# Comandos MCP2515
WRITE   = 0x02
READ    = 0x03
BITMOD  = 0x05
RESET   = 0xC0

# Registros MCP2515
CANCTRL   = 0x0F
CANSTAT   = 0x0E
CNF1      = 0x2A
CNF2      = 0x29
CNF3      = 0x28
TXB0CTRL  = 0x30
TXB0SIDH  = 0x31
TXB0SIDL  = 0x32
TXB0DLC   = 0x35
TXB0D0    = 0x36
EFLG      = 0x2D
TEC       = 0x1C
REC       = 0x1D

RTS_TXB0  = 0x81   # Request To Send para buffer TX0

# --- Inicializar SPI ---
spi = SPI(
    0,
    baudrate=1_000_000,
    polarity=0,
    phase=0,
    sck=Pin(SCK),
    mosi=Pin(MOSI),
    miso=Pin(MISO),
)
cs = Pin(CS, Pin.OUT, value=1)

# --- Helpers SPI ---
def rd(addr):
    cs.value(0)
    spi.write(bytearray([READ, addr & 0xFF]))
    b = bytearray(1)
    spi.readinto(b, 0x00)
    cs.value(1)
    return b[0]

def wr(addr, data):
    if isinstance(data, int):
        data = bytes([data])
    cs.value(0)
    spi.write(bytearray([WRITE, addr & 0xFF]) + bytes(data))
    cs.value(1)

def mod(addr, mask, data):
    cs.value(0)
    spi.write(bytearray([BITMOD, addr & 0xFF, mask & 0xFF, data & 0xFF]))
    cs.value(1)

# --- RESET MCP2515 ---
cs.value(0)
spi.write(bytearray([RESET]))
cs.value(1)
time.sleep_ms(5)

print("CANSTAT tras reset: 0x%02X" % rd(CANSTAT))

# === Configuración bit timing: 8 MHz / 500 kbps ===
# Estos valores son los mismos que usa tu driver mcp2515.py:
#   CNF1 = 0x00
#   CNF2 = 0x90
#   CNF3 = 0x82
wr(CNF1, 0x00)
wr(CNF2, 0x90)
wr(CNF3, 0x82)

# Asegurarnos de estar en modo NORMAL (REQOP = 000)
mod(CANCTRL, 0xE0, 0x00)

print("CANCTRL = 0x%02X (modo normal si bits[7:5] = 000)" % rd(CANCTRL))

# --- Cargar ID y datos en TXB0 ---
sid = 0x321             # ID estándar
sidh = (sid >> 3) & 0xFF
sidl = (sid & 0x07) << 5

wr(TXB0SIDH, sidh)
wr(TXB0SIDL, sidl)

data = b"\x11\x22\x33\x44"   # Datos a enviar
dlc  = len(data) & 0x0F
wr(TXB0DLC, dlc)
wr(TXB0D0, data)

print("TX listo @ 8MHz / 500kbps -> ID=0x%03X, DATA=%s"
      % (sid, " ".join("%02X" % b for b in data)))
print("Enviando 1 trama cada 100 ms...\n")

k = 0
while True:
    # Pedir envío del buffer TX0
    cs.value(0)
    spi.write(bytearray([RTS_TXB0]))
    cs.value(1)

    time.sleep_ms(100)
    k += 1

    # Cada 5 envíos, leer estado y contadores de error
    if k % 5 == 0:
        tctrl = rd(TXB0CTRL)   # ABTF(6) MLOA(5) TXERR(4) TXREQ(3)...
        eflg  = rd(EFLG)
        tec   = rd(TEC)
        rec   = rd(REC)
        print("TXB0CTRL=0x%02X  EFLG=0x%02X  TEC=%d  REC=%d"
              % (tctrl, eflg, tec, rec))
