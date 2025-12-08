import time, math, board, busio
from adafruit_ads1x15 import ADS1115, AnalogIn, ads1x15

# ---------------- Configuraciï¿½n de hardware ----------------
ADS_ADDR = 0x4b          # la que te detectï¿½ i2cdetect
VCC_SENSOR = 5       # MQ-3 se alimenta a 5 V (calentador)
RL = 4800.0              # tu resistencia de carga ~4.8 kO

# (Opcional) Si usas divisor para no exceder 3.3 V en el ADS:
#   Ejemplo R1=10k (arriba), R2=20k (abajo) => factor ï¿½ 1.5
USE_DIVIDER = True
DIV_FACTOR = 1.5 if USE_DIVIDER else 1.0

# I2C + ADC
i2c = board.I2C()  # equivalente a busio.I2C(board.SCL, board.SDA)
ads = ADS1115(i2c, address=ADS_ADDR)
chan = AnalogIn(ads, ads1x15.Pin.A0)  # canal A0

# ---------------- Conversiï¿½n gas (aire) ----------------
MW_ETHANOL = 46.07
PPM_PER_MG_L_AIR = 24450.0 / MW_ETHANOL
def mgL_air_to_ppm(x_mgL): return x_mgL * PPM_PER_MG_L_AIR
def ppm_to_mgL_air(x_ppm): return x_ppm / PPM_PER_MG_L_AIR

# ---------------- Curva MQ-3 (ajustable) ----------------
p1_mgL_air, r1 = 0.4, 1.00
p2_mgL_air, r2 = 2.0, 0.45
p1_ppm = mgL_air_to_ppm(p1_mgL_air)
p2_ppm = mgL_air_to_ppm(p2_mgL_air)
m = (math.log10(r1) - math.log10(r2)) / (math.log10(p1_ppm) - math.log10(p2_ppm))
b = math.log10(r1) - m * math.log10(p1_ppm)
print(f"Coeficientes MQ-3: m={m:.4f}, b={b:.4f}")
USE_DIVIDER = True
DIV_FACTOR = (10_000 + 20_000) / 20_000  # = 1.5

def read_vout():
    # chan.voltage es lo que ve el ADS; si usas divisor, reescala al valor REAL del sensor
    return chan.voltage * DIV_FACTOR

def rs_from_v(vout):
    if vout <= 0 or vout >= VCC_SENSOR:
        return float('inf')
    return RL * (VCC_SENSOR - vout) / vout

# --------- Calibraciï¿½n R0 (aire limpio) ----------
CLEAN_AIR_FACTOR = 60.0
def calibrate_R0(samples=80, delay_s=0.2, mode="clean_air"):
    s = 0.0
    for _ in range(samples):
        s += rs_from_v(read_vout())
        time.sleep(delay_s)
    rs_mean = s / samples
    return rs_mean if mode == "at_0p4_mgL" else rs_mean / CLEAN_AIR_FACTOR

def ppm_from_rs(rs, R0):
    ratio = rs / R0
    if ratio <= 0:
        return 0.0
    return 10 ** ((math.log10(ratio) - b) / m)

# ---------------- Conversiï¿½n a BAC ----------------
BLOOD_BREATH_RATIO = 2100.0
def blood_mgL_from_breath_mgL(breath_mgL): return breath_mgL * BLOOD_BREATH_RATIO
def bac_percent_from_blood_mgL(blood_mgL): return (blood_mgL / 1000.0) / 10.0

# ---------------- Demo ----------------
if __name__ == "__main__":
    print("Calibrando R0 en aire limpio...")
    R0 = calibrate_R0(mode="clean_air")
    print(f"R0 = {R0:.1f} O")
    print("Midiendo... (Ctrl+C para salir)\n")

    while True:
        v = read_vout()
        rs = rs_from_v(v)
        ppm = ppm_from_rs(rs, R0)
        mgL_air = ppm_to_mgL_air(ppm)
        blood_mgL = blood_mgL_from_breath_mgL(mgL_air)
        bac_percent = bac_percent_from_blood_mgL(blood_mgL)

        print(
            f"Vout={v:.3f} V | Rs={rs:7.0f} O | ratio={(rs/R0 if R0>0 else float('nan')):.3f} | "
            f"Aire: {ppm:6.0f} ppm ({mgL_air:.3f} mg/L) | "
            f"Sangre: {blood_mgL:.0f} mg/L ~ {bac_percent:.3f} %BAC"
        )
        time.sleep(1.0)
