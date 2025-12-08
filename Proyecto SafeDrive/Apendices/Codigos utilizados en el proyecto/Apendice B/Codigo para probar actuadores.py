from machine import Pin
import utime

# Configurar pines
led_fijo = Pin(16, Pin.OUT)       # LED en GPIO 16
led_parpadeo = Pin(18, Pin.OUT)   # LED en GPIO 18
boton = Pin(17, Pin.IN, Pin.PULL_DOWN)  # Botón en GPIO 17

intervalo = 500  # milisegundos entre cambios de estado
duracion = 7000  # duración total del parpadeo en ms (7s)

while True:
    # Esperar a que el botón se presione (leer un 1 en el pin 17)
    while boton.value() == 0:
        utime.sleep_ms(10)  # pequeño delay para no saturar la CPU

    # Opcional: pequeña espera para "debounce"
    utime.sleep_ms(50)
    
    # Confirmar que sigue presionado
    if boton.value() == 1:
        # Encender LED fijo
        led_fijo.value(1)

        # Tomar tiempo de inicio
        tiempo_inicio = utime.ticks_ms()

        # Mientras no hayan pasado 7 segundos, hacer parpadear el LED del pin 18
        while utime.ticks_diff(utime.ticks_ms(), tiempo_inicio) < duracion:
            led_parpadeo.toggle()
            utime.sleep_ms(intervalo)

        # Apagar ambos LEDs al final
        led_fijo.value(0)
        led_parpadeo.value(0)

        # Esperar a que se suelte el botón para no repetir inmediatamente
        while boton.value() == 1:
            utime.sleep_ms(10)
