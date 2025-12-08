import can
import random
import time

# Configura la interfaz CAN (usa can0)
bus = can.interface.Bus(channel='can0', bustype='socketcan')

try:
    print("Enviando tramas CAN aleatorias... Presiona Ctrl+C para detener.\n")

    while True:
        # Generar 3 valores de 2 dï¿½gitos (00ï¿½99)
        v1 = random.randint(0, 99)
        v2 = random.randint(0, 99)
        v3 = random.randint(0, 99)

        # Generar 2 valores de 3 dï¿½gitos (000ï¿½999)
        v4 = random.randint(0, 999)
        v5 = random.randint(0, 999)

        # Empaquetar los valores en bytes
        # Los de 2 dï¿½gitos caben en 1 byte, los de 3 dï¿½gitos en 2 bytes
        data = [
            v1 & 0xFF,
            v2 & 0xFF,
            v3 & 0xFF,
            (v4 >> 8) & 0xFF, v4 & 0xFF,
            (v5 >> 8) & 0xFF, v5 & 0xFF
        ]

        # Crear la trama CAN (ID arbitrario 0x123)
        msg = can.Message(arbitration_id=0x123, data=data, is_extended_id=False)

        # Enviar
        bus.send(msg)

        # Mostrar en consola
        print(f"Enviado  ID: 0x{msg.arbitration_id:X}, Datos: {data}")

        # Esperar 1 segundo
        time.sleep(0.001)

except KeyboardInterrupt:
    print("\nTransmision detenida por el usuario.")
except can.CanError as e:
    print(f"Error al enviar el mensaje CAN: {e}")
