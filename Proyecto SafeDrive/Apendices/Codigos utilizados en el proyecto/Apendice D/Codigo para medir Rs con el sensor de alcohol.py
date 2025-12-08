# mq3_pico_fit.py — MQ-3 en Raspberry Pi Pico (RP2040)
# Estima %BAC con el ajuste log-log calculado a partir de tus datos
from machine import ADC, Pin
import math, time

# ====== Hardware ======
PIN_AO = 28                 # GP26 = ADC0 en la Pico
adc = ADC(Pin(PIN_AO))

Vcc = 5.0                   # V del módulo MQ-3
Vref = 3.3                  # Rango máximo del ADC de la Pico
RL   = 980.0                # ohms (tu medición)

# ====== Coeficientes del ajuste (tus datos) ======
# Modelo directo: log10(Rs[ohm]) = m*log10(%BAC) + B
m = -0.42852062227380483
B =  2.337120012808806

# (Opcional) R0 si quieres la forma tipo datasheet
R0 = 3422.5157232704405     # ohms (estimado del punto BAC=0)
b  = B - math.log10(R0)     # = -1.1972254391802468

# ====== Conversión ======
def read_adc_u16():
    return adc.read_u16()            # 0..65535

def adc_to_vout(a16):
    return Vref * (a16 / 65535.0)

def vout_to_rs(vout):
    if vout <= 1e-9:
        return float('inf')
    return RL * (Vcc / vout - 1.0)

def bac_percent_from_vout(vout):
    """%BAC con el modelo directo (sin R0)"""
    rs = vout_to_rs(vout)
    if not math.isfinite(rs):
        return None
    logBAC = (math.log10(rs) - B) / m
    return 10 ** logBAC

def bac_percent_from_vout_with_R0(vout):
    """%BAC con la forma tipo datasheet usando R0 opcional (equivalente)"""
    rs = vout_to_rs(vout)
    if not math.isfinite(rs) or R0 <= 0:
        return None
    logBAC = (math.log10(rs / R0) - b) / m
    return 10 ** logBAC

# ====== Demo loop ======
def loop(period_ms=200):
    print("Leyendo... Ctrl+C para salir")
    while True:
        a16  = read_adc_u16()
        vout = adc_to_vout(a16)
        rs   = vout_to_rs(vout)
        bac  = bac_percent_from_vout(vout)

        msg = "ADC16={:5d}  Vout={:.3f} V  Rs=".format(a16, vout)
        msg += "{:.0f}Ω".format(rs) if math.isfinite(rs) else "inf"
        if bac is not None and bac > 0:
            msg += "  %BAC~{:.3f}".format(bac)
        print(msg)
        time.sleep_ms(period_ms)

if __name__ == "__main__":
    loop()
